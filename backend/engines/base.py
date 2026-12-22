"""Shared pieces of the engines: job context, third-party imports, fast weight loading."""
from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import psutil
import torch

from ..config import SHIMS, THIRD_PARTY
from ..memory import GB, MemoryManager, flush


class Cancelled(Exception):
    pass


@dataclass
class RawMesh:
    """What an engine returns. `mesh` is set when the engine already made textures."""
    vertices: np.ndarray | None = None
    faces: np.ndarray | None = None
    vertex_colors: np.ndarray | None = None     # float 0..1 per vertex: rgb, or rgb + metallic + roughness
    cell: float | None = None                   # voxel size, if these are surface points without faces
    mesh: object | None = None


class Context:
    """Reports progress to the GUI and carries the cancel flag."""

    def __init__(self, send, cancel_event, stages: list[str]):
        self._send, self._cancel = send, cancel_event
        self.stages, self.index = stages, -1

    def log(self, text: str, level: str = "info") -> None:
        self._send({"type": "log", "level": level, "text": text})

    def stage(self, title: str) -> None:
        self.check()
        self.index = self.stages.index(title)
        self.progress(0.0)
        self.log(title, "stage")

    def progress(self, fraction: float, note: str = "") -> None:
        self._send({"type": "progress", "stage": self.stages[max(self.index, 0)],
                    "index": max(self.index, 0), "count": len(self.stages),
                    "fraction": float(min(max(fraction, 0.0), 1.0)), "note": note})

    def step(self, i: int, n: int, what: str = "step") -> None:
        self.check()
        self.progress(i / max(n, 1), f"{what} {i}/{n}")

    def check(self) -> None:
        if self._cancel.is_set():
            raise Cancelled()


class Engine:
    """Keeps loaded networks in RAM between runs while there is room for them."""
    MIN_FREE_RAM_GB = 7.0

    def __init__(self):
        self.parts: dict[str, object] = {}
        self.ctx: Context | None = None
        self.mm = MemoryManager()

    def bind(self, ctx: Context) -> None:
        self.ctx, self.mm.log = ctx, ctx.log

    def part(self, name: str, loader, need_gb: float = 2.0):
        if name not in self.parts:
            self.make_room(need_gb)
            self.ctx.log(f"Loading weights into RAM: {name}")
            self.parts[name] = loader()
            flush()
        return self.parts[name]

    def drop(self, *names: str) -> None:
        for n in names or list(self.parts):
            self.parts.pop(n, None)
        flush()

    def make_room(self, need_gb: float = 0.0) -> None:
        """Drop the oldest cached networks until need_gb fits and a reserve is still free."""
        while self.parts and psutil.virtual_memory().available / GB < self.MIN_FREE_RAM_GB + need_gb:
            oldest = next(iter(self.parts))
            self.ctx.log(f"Low RAM, unloading {oldest}", "warn")
            self.drop(oldest)


def add_paths(*folders: str) -> None:
    for p in [str(SHIMS)] + [str(THIRD_PARTY / f) for f in folders]:
        if p not in sys.path:
            sys.path.insert(0, p)


def namespace(name: str, folder) -> None:
    """Register a package without running its __init__, which would import training code."""
    if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.__path__ = [str(folder)]
        sys.modules[name] = mod


def load_mapped(path) -> dict:
    """torch.load(mmap=True) without reserving memory for the whole file.

    PyTorch maps the file copy-on-write, and Windows then charges its full size
    (7.3 GB for the paint model) against the page file. A shared mapping is free;
    the tensors are only read.
    """
    original = torch.UntypedStorage.from_file
    torch.UntypedStorage.from_file = lambda name, shared, size: original(name, True, size)
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    finally:
        torch.UntypedStorage.from_file = original


@contextmanager
def fast_init(dtype=None):
    """Build modules without random initialisation (and in half precision if asked).

    All weights are overwritten by the checkpoint right after, so initialising
    them in fp32 would only cost time and several GB of RAM.
    """
    names = ["kaiming_uniform_", "kaiming_normal_", "xavier_uniform_", "xavier_normal_",
             "uniform_", "normal_", "trunc_normal_"]
    saved = {n: getattr(torch.nn.init, n) for n in names}
    old = torch.get_default_dtype()
    try:
        for n in names:
            setattr(torch.nn.init, n, lambda t, *a, **k: t)
        if dtype is not None:
            torch.set_default_dtype(dtype)
        yield
    finally:
        torch.set_default_dtype(old)
        for n, fn in saved.items():
            setattr(torch.nn.init, n, fn)


@contextmanager
def empty_linear():
    """Create Linear layers without memory: load_state_dict(assign=True) brings the tensors.

    A 1.3B network would otherwise take 5 GB in fp32 before its 2.4 GB checkpoint is read.
    """
    original = torch.nn.Linear.__init__
    torch.nn.Linear.__init__ = lambda self, *a, **k: original(self, *a, **{**k, "device": "meta"})
    try:
        yield
    finally:
        torch.nn.Linear.__init__ = original


def track_scheduler(scheduler, ctx: Context, total: int):
    """Report progress and honour cancel on every scheduler step of a diffusers pipeline."""
    original, count = scheduler.step, [0]

    def step(*args, **kwargs):
        out = original(*args, **kwargs)
        count[0] += 1
        ctx.step(count[0], total)
        return out

    # keep the signature: diffusers inspects it to decide which arguments to pass
    step.__wrapped__ = original
    scheduler.step = step
    return lambda: setattr(scheduler, "step", original)
