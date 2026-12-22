"""VRAM / RAM management.

  * weights are loaded into system RAM and visit the GPU stage by stage;
  * small cards hold one network at a time, cards with 12 GB and more keep
    networks in VRAM for as long as they fit (see profiles.py);
  * chunk sizes depend on the memory that is free right now;
  * on CUDA OOM the stage is repeated with everything else evicted and smaller chunks.
"""
from __future__ import annotations

import gc
import time
import weakref
from contextlib import contextmanager

import torch

GB = 1024 ** 3
_cap_gb: float | None = None


def set_cap(gb: float | None) -> None:
    """Limit how much VRAM PyTorch may take."""
    global _cap_gb
    total = torch.cuda.get_device_properties(0).total_memory / GB
    _cap_gb = gb if gb is not None and gb < total else None
    torch.cuda.set_per_process_memory_fraction(_cap_gb / total if _cap_gb else 1.0)


def flush() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def free_vram() -> float:
    """Free VRAM in GB, counting blocks PyTorch has cached but does not use."""
    free, _ = torch.cuda.mem_get_info()
    used = torch.cuda.memory_allocated() / GB
    left = free / GB + torch.cuda.memory_reserved() / GB - used
    return left if _cap_gb is None else min(left, _cap_gb - used)


class MemoryManager:
    WORK_GB = 2.0       # activations a stage may need on top of its weights

    def __init__(self, log=print):
        self.log, self.keep = log, False
        # name -> weak references, oldest first. Weak: a network dropped from RAM disappears here too.
        self._loaded: dict[str, list[weakref.ref]] = {}

    def configure(self, keep: bool, cap_gb: float | None) -> None:
        self.keep = keep
        set_cap(cap_gb)

    @contextmanager
    def on_gpu(self, name: str, *modules: torch.nn.Module):
        """Hold modules on the GPU for the duration of the block."""
        if not self.keep:
            self.evict()
        self._loaded.pop(name, None)
        flush()
        weights = sum(p.nbytes for m in modules for p in m.parameters() if not p.is_cuda) / GB
        self.room(weights + self.WORK_GB)
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        self._loaded[name] = [weakref.ref(m) for m in modules]
        try:
            for m in modules:
                m.to("cuda")
            self.log(f"VRAM ← {name}: {torch.cuda.memory_allocated() / GB:.2f} GB used, {free_vram():.2f} GB free")
            yield
        finally:
            peak = torch.cuda.max_memory_allocated() / GB
            if not self.keep:
                self.evict()
            flush()
            self.log(f"{name}: peak VRAM {peak:.2f} GB, {time.time() - t0:.1f} s"
                     + (", stays in VRAM" if self.keep else ""))

    def room(self, need_gb: float) -> None:
        """Move the oldest networks to RAM until need_gb of VRAM is free."""
        while self._loaded and free_vram() < need_gb:
            self._to_ram(next(iter(self._loaded)))
            flush()

    def evict(self, but: str | None = None) -> None:
        for name in [n for n in self._loaded if n != but]:
            self._to_ram(name)

    def _to_ram(self, name: str) -> None:
        for ref in self._loaded.pop(name):
            module = ref()
            if module is not None:
                module.to("cpu")

    def chunk(self, per_item_bytes: float, lo: int, hi: int, reserve_gb: float = 0.8) -> int:
        """Largest chunk in [lo, hi] that fits into the memory that is free now."""
        budget = max(0.0, free_vram() - reserve_gb) * GB
        return int(min(hi, max(lo, budget / per_item_bytes)))

    def retry_oom(self, fn, sizes, what: str):
        """Call fn(size) for each size until one fits. Runs inside on_gpu()."""
        for i, size in enumerate(sizes):
            try:
                return fn(size)
            except torch.cuda.OutOfMemoryError:
                if i == len(sizes) - 1:
                    raise
            # outside the handler: the traceback no longer holds the tensors
            self.evict(but=next(reversed(self._loaded), None))
            flush()
            self.log(f"{what}: out of VRAM, retrying with chunk size {sizes[i + 1]}", "warn")
