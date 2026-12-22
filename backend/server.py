"""FastAPI server: GUI, uploads, preprocessing, model downloads and the job queue.

No torch in this process. It listens on 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import asyncio
import fnmatch
import json
import mimetypes
import multiprocessing as mp
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import psutil
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import imaging, profiles, views
from .config import (COMPONENTS, ENGINES, FRONTEND, GB, OUTPUTS, ROOT, UPLOADS, WORK_DIR,
                     paint_components, repo_dir, required_components, views_components)

ID = re.compile(r"^[0-9a-f]{12}$")
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
# Windows takes MIME types from the registry, where .js is often text/plain; modules would not load.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("model/gltf-binary", ".glb")


# ---------------------------------------------------------------- broadcasting
class Hub:
    def __init__(self):
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.history: list[dict] = []

    def log(self, text: str, level: str = "info") -> None:
        self.push({"type": "log", "level": level, "text": text})

    def push(self, msg: dict) -> None:
        """Thread-safe."""
        if msg["type"] == "log":
            msg = {**msg, "time": time.strftime("%H:%M:%S")}
            self.history = (self.history + [msg])[-300:]
        if self.loop and not self.loop.is_closed():
            asyncio.run_coroutine_threadsafe(self._send(msg), self.loop)

    async def _send(self, msg: dict) -> None:
        for ws in list(self.clients):
            try:
                await ws.send_json(msg)
            except Exception:
                self.clients.discard(ws)


hub = Hub()


# ------------------------------------------------------------------- downloads
class Downloads:
    def __init__(self):
        self.state: dict[str, dict] = {}
        self.procs: dict[str, subprocess.Popen] = {}
        self.token: str | None = None
        self.lock = threading.Lock()

    def ready(self, key: str) -> bool:
        spec = COMPONENTS[key]
        folder = repo_dir(spec["repo"])
        own = folder / f".complete-{key}"
        files: dict[str, int] = {}
        try:
            # the files may have come with another component of the same repository
            for stamp in [own] if own.exists() else folder.glob(".complete-*"):
                info = json.loads(stamp.read_text())
                if info["revision"] == spec["revision"]:
                    files.update(info["files"])
            needed = [[n for n in files if fnmatch.fnmatch(n, pattern)] for pattern in spec["files"]]
            return all(needed) and all((folder / n).stat().st_size == files[n] for group in needed for n in group)
        except (OSError, ValueError, KeyError):
            return False

    def describe(self) -> dict:
        return {k: {"title": c["title"], "repo": c["repo"], "gb": c["gb"], "gated": c.get("gated", False),
                    "ready": self.ready(k), **self.state.get(k, {})} for k, c in COMPONENTS.items()}

    def update(self, key: str, **values) -> None:
        self.state[key] = values
        hub.push({"type": "download", "key": key, "title": COMPONENTS[key]["title"], **values})

    def run(self, key: str) -> str | None:
        """Blocking download. Returns an error message or None."""
        with self.lock:
            if self.ready(key):
                return None
            hub.log(f"Downloading: {COMPONENTS[key]['title']}", "stage")
            env = {**os.environ, "PYTHONUTF8": "1"}
            if self.token:
                env["FORGE3D_HF_TOKEN"] = self.token
            proc = subprocess.Popen(
                [sys.executable, "-m", "backend.download_worker", key], cwd=ROOT, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.procs[key] = proc
            error = None
            self.update(key, status="active", done=0, total=0, speed=0)
            for line in proc.stdout:
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg["type"] == "progress":
                    self.update(key, status="active", done=msg["done"], total=msg["total"], speed=msg["speed"])
                elif msg["type"] == "file":
                    hub.log(f"{msg['name']} ({msg['size'] / GB:.2f} GB)")
                elif msg["type"] == "error":
                    error = msg["message"]
            proc.wait()
            self.procs.pop(key, None)
            if proc.returncode == 0:
                self.update(key, status="done", ready=True)
                hub.log(f"{COMPONENTS[key]['title']}: ready", "ok")
                return None
            error = error or "Download stopped. You can resume it later."
            self.update(key, status="error", message=error)
            hub.log(error, "error")
            return error

    def cancel(self, key: str) -> None:
        proc = self.procs.get(key)
        if proc:
            proc.kill()


downloads = Downloads()


# ------------------------------------------------------------------------ jobs
class Jobs:
    def __init__(self):
        self.ctx = mp.get_context("spawn")
        self.proc = None
        self.inbox = self.outbox = self.cancel_event = None
        self.active: dict | None = None
        self.lock = threading.Lock()
        self.stopping = False
        threading.Thread(target=self._pump, daemon=True).start()

    def _ensure_worker(self) -> None:
        if self.proc is None or not self.proc.is_alive():
            from .worker import main
            self.inbox, self.outbox = self.ctx.Queue(), self.ctx.Queue()
            self.cancel_event = self.ctx.Event()
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # same numbering as NVML
            os.environ["CUDA_VISIBLE_DEVICES"] = str(settings.gpu)
            self.proc = self.ctx.Process(target=main, args=(self.inbox, self.outbox, self.cancel_event),
                                         daemon=True)
            self.proc.start()

    def snapshot(self) -> dict | None:
        return {k: self.active[k] for k in ("id", "engine", "action", "progress")} if self.active else None

    def submit(self, job: dict, components: list[str]) -> None:
        with self.lock:
            if self.active:
                raise HTTPException(409, "A generation is already running")
            self.active = {**job, "progress": None, "components": components}
            self.stopping = False
        hub.push({"type": "job", "state": "started", "job": self.snapshot()})
        threading.Thread(target=self._start, args=(job, components), daemon=True).start()

    def _start(self, job: dict, components: list[str]) -> None:
        try:
            for key in components:
                if self.stopping:
                    return self._finish("cancelled")
                error = downloads.run(key)
                if error:
                    return self._finish("cancelled" if self.stopping else "error", message=error)
            if self.stopping:
                return self._finish("cancelled")
            imaging.release()       # give the RAM of the background remover to the models
            self._ensure_worker()
            self.cancel_event.clear()
            self.inbox.put({**job, "profile": settings.worker()})
        except Exception as exc:
            self._finish("error", message=str(exc))

    def cancel(self) -> None:
        if not self.active:
            return
        self.stopping = True
        for key in self.active["components"]:
            downloads.cancel(key)
        if self.cancel_event:
            self.cancel_event.set()
        job_id = self.active["id"]
        threading.Timer(20, self._kill_if_stuck, args=(job_id,)).start()
        hub.log("Stopping after the current step", "warn")

    def _kill_if_stuck(self, job_id: str) -> None:
        if self.active and self.active["id"] == job_id and self.proc:
            hub.log("The GPU process did not respond for 20 s and was restarted", "warn")
            self.proc.kill()

    def _finish(self, state: str, **extra) -> None:
        if not settings.keep_loaded:
            self.restart_worker()       # ending the process returns every byte of RAM and VRAM
        job, self.active = self.active, None
        if job:
            if state != "done":
                shutil.rmtree(job["out"], ignore_errors=True)     # only input.png and a draft
            hub.push({"type": "job", "state": state, "job": {"id": job["id"]}, **extra})

    def _pump(self) -> None:
        while True:
            if self.outbox is None:
                time.sleep(0.1)
                continue
            try:
                msg = self.outbox.get(timeout=0.5)
            except queue.Empty:
                if self.active and self.proc and not self.proc.is_alive():
                    code, self.proc = self.proc.exitcode, None
                    if self.stopping:
                        self._finish("cancelled")
                    else:
                        hub.log(f"The GPU process crashed (code {code})", "error")
                        self._finish("error", message="The GPU process crashed, most likely out of "
                                                      "memory. Choose a lighter preset or a smaller GPU memory profile.")
                continue
            except (OSError, EOFError):
                continue
            if not self.active or msg.get("job") != self.active["id"]:
                continue
            kind = msg["type"]
            if kind == "log":
                hub.log(msg["text"], msg["level"])
            elif kind == "progress":
                self.active["progress"] = msg
                hub.push(msg)
            elif kind == "preview":
                hub.push({**msg, "url": f"/files/outputs/{msg['job']}/{msg['file']}"})
            elif kind == "done":
                self._finish("done", result=public(msg["result"]))
            elif kind == "cancelled":
                hub.log("Stopped", "warn")
                self._finish("cancelled")
            elif kind == "error":
                print(msg["trace"], file=sys.stderr)
                hub.log(msg["message"], "error")
                self._finish("error", message=msg["message"])

    def restart_worker(self) -> None:
        """End the GPU process; the next job starts a fresh one on the selected GPU."""
        proc, self.proc = self.proc, None
        if proc and proc.is_alive():
            proc.kill()
            proc.join(5)

    def shutdown(self) -> None:
        for key in list(downloads.procs):
            downloads.cancel(key)
        if self.proc and self.proc.is_alive():
            self.proc.kill()


jobs: Jobs | None = None


def public(meta: dict) -> dict:
    base = f"/files/outputs/{meta['id']}"
    size = sum(f.stat().st_size for f in (OUTPUTS / meta["id"]).glob("*") if f.is_file())
    return {**meta, "bytes": size, "urls": {k: f"{base}/{n}" for k, n in meta["files"].items()},
            "thumb": f"{base}/input.png"}


# -------------------------------------------------------------------- hardware
class Settings:
    """Selected GPU and memory profile, kept in workspace/settings.json."""
    PATH = WORK_DIR / "settings.json"

    def __init__(self):
        self.gpus = list_gpus()
        try:
            saved = json.loads(self.PATH.read_text())
        except (OSError, ValueError):
            saved = {}
        self.gpu = saved.get("gpu") if saved.get("gpu") in range(len(self.gpus)) else 0
        self.choice = saved.get("profile") if saved.get("profile") in profiles.PROFILES else 0    # 0 = auto
        self.keep_loaded = saved.get("keep_loaded") is True

    @property
    def auto(self) -> int:
        return profiles.detect(self.gpus[self.gpu]["memory"]) if self.gpus else 8

    @property
    def profile(self) -> int:
        return self.choice or self.auto

    def worker(self) -> dict:
        p = profiles.PROFILES[self.profile]
        return {"keep": p["keep"], "cap_gb": p["cap"]}

    def save(self) -> None:
        self.PATH.write_text(json.dumps({"gpu": self.gpu, "profile": self.choice,
                                         "keep_loaded": self.keep_loaded}))

    def describe(self) -> dict:
        return {"gpus": self.gpus, "gpu": self.gpu, "choice": self.choice, "auto": self.auto,
                "profile": self.profile, "keep_loaded": self.keep_loaded,
                "profiles": [{"id": k, "title": p["title"], "note": p["note"]} for k, p in profiles.PROFILES.items()]}


def nvml():
    import pynvml
    pynvml.nvmlInit()
    return pynvml


def list_gpus() -> list[dict]:
    try:
        nv = nvml()
        out = []
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            name = nv.nvmlDeviceGetName(h)
            out.append({"id": i, "name": name if isinstance(name, str) else name.decode(),
                        "memory": nv.nvmlDeviceGetMemoryInfo(h).total})
        return out
    except Exception:
        return []


settings = Settings()


# ---------------------------------------------------------------------- system
def system_stats() -> dict:
    ram = psutil.virtual_memory()
    out = {"type": "stats", "ram_used": ram.total - ram.available, "ram_total": ram.total,
           "cpu": psutil.cpu_percent()}
    try:
        pynvml = nvml()
        h = pynvml.nvmlDeviceGetHandleByIndex(settings.gpu)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        out.update(gpu=settings.gpus[settings.gpu]["name"], vram_used=mem.used,
                   vram_total=mem.total, gpu_load=pynvml.nvmlDeviceGetUtilizationRates(h).gpu,
                   gpu_temp=pynvml.nvmlDeviceGetTemperature(h, 0))
    except Exception:
        out.update(gpu=None, vram_used=0, vram_total=0, gpu_load=0, gpu_temp=0)
    return out


async def stats_loop() -> None:
    while True:
        if hub.clients:
            hub.push(await asyncio.to_thread(system_stats))
        await asyncio.sleep(1)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global jobs
    hub.loop = asyncio.get_running_loop()
    jobs = Jobs()
    task = asyncio.create_task(stats_loop())
    yield
    task.cancel()
    jobs.shutdown()


app = FastAPI(title="Forge3D", lifespan=lifespan, docs_url=None, redoc_url=None)


def same_origin(headers) -> bool:
    """Refuse requests from other web sites open in the same browser."""
    host = headers.get("host", "")
    if host.rsplit(":", 1)[0] not in LOCAL_HOSTS:
        return False
    origin = headers.get("origin")
    return origin is None or urlparse(origin).netloc == host


@app.middleware("http")
async def guard(request: Request, call_next):
    if not same_origin(request.headers):
        return JSONResponse({"detail": "forbidden origin"}, 403)
    response = await call_next(request)
    if not request.url.path.startswith("/vendor"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.exception_handler(Exception)
async def crashed(_: Request, exc: Exception):
    text = f"Internal error: {type(exc).__name__}: {exc}"
    hub.log(text, "error")
    return JSONResponse({"detail": text}, 500)


# ------------------------------------------------------------------------- API
class Prepare(BaseModel):
    image: str
    background: Literal["auto", "alpha", "black", "birefnet", "isnet", "none"] = "auto"
    threshold: int = Field(10, ge=0, le=80)
    shadow_lift: float = Field(0.0, ge=0, le=1)
    gamma: float = Field(1.0, ge=0.4, le=3)


class Params(BaseModel):
    variant: Literal["turbo", "full"] = "turbo"
    seed: int = Field(42, ge=0, le=2 ** 31 - 1)
    steps: int = Field(8, ge=1, le=100)
    guidance: float = Field(5.0, ge=0, le=20)
    octree: int = Field(320, ge=128, le=512)
    resolution: Literal[512, 1024, 1536] = 1024
    texture: bool = True
    delight: bool = True
    target_faces: int = Field(40000, ge=500, le=500000)
    texture_size: Literal[1024, 2048, 4096] = 1024
    upscale: bool = True
    taubin: int = Field(0, ge=0, le=50)
    flatten: int = Field(0, ge=0, le=100)
    smooth_angle: float = Field(45, ge=0, le=180)
    topology: Literal["triangles", "quads"] = "triangles"
    normal_map: bool = True


class Generate(BaseModel):
    engine: Literal["hunyuan3d", "hunyuan3d_mv", "trellis", "trellis2", "spar3d"]
    prepare: Prepare
    # hunyuan3d_mv only: names for the views found on an uploaded sheet, in the same order
    views: list[Literal["front", "left", "back", "right", "top", "bottom", "skip"]] | None = Field(None, max_length=8)
    params: Params


class Repaint(BaseModel):
    source: str
    prepare: Prepare | None = None
    params: Params


class Rebuild(BaseModel):
    source: str
    params: Params


class Hardware(BaseModel):
    gpu: int = 0
    profile: int = 0        # 0 = choose by the VRAM of the card


class Memory(BaseModel):
    keep_loaded: bool


class Remove(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=5000)


class Token(BaseModel):
    token: str = Field("", max_length=200)


KEPT = ("variant", "steps", "guidance", "octree", "resolution", "seed", "texture", "delight", "upscale")


def check_id(value: str) -> str:
    if not ID.match(value):
        raise HTTPException(400, "bad id")
    return value


@app.get("/api/state")
def state() -> dict:
    return {"engines": ENGINES, "presets": profiles.presets(settings.profile), "hardware": settings.describe(), "components": downloads.describe(),
            "requirements": {e: {"shape": required_components(e, {"texture": False, "resolution": 512}),
                                 "full": required_components(e, {"variant": "full", "texture": False}),
                                 "detail": ["trellis2_hd"] if e == "trellis2" else [],
                                 "paint": ["hy_paint"] if e == "hunyuan3d" else [],
                                 "delight": ["hy_delight"] if e.startswith("hunyuan3d") else [],
                                 "upscale": ["esrgan"] if e.startswith("hunyuan3d") else []} for e in ENGINES},
            "job": jobs.snapshot(), "log": hub.history, "stats": system_stats(),
            "token": bool(downloads.token)}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    data = await file.read(64 * 1024 * 1024 + 1)
    if len(data) > 64 * 1024 * 1024:
        raise HTTPException(413, "The file is larger than 64 MB")
    uid = uuid.uuid4().hex[:12]
    folder = UPLOADS / uid
    folder.mkdir(parents=True)
    raw = folder / "raw"
    raw.write_bytes(data)
    try:
        img, found = await asyncio.to_thread(store_upload, raw, folder)
    except Exception:
        raw.unlink(missing_ok=True)
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(415, "Could not read this image. PNG, JPG, WEBP, BMP and TIFF work.")
    finally:
        raw.unlink(missing_ok=True)
    return {"id": uid, "url": f"/files/uploads/{uid}/source.png", "width": img.width, "height": img.height,
            "views": [{"name": v["name"], "url": f"/files/uploads/{uid}/view-{i}.png"} for i, v in enumerate(found)]}


def store_upload(raw: Path, folder: Path):
    """Save the picture; if it is a sheet with several views, save each of them as well."""
    sheet = imaging.load_image(raw, 4096)
    found = views.split(sheet)
    for i, view in enumerate(views.cut(sheet, [v["box"] for v in found]) if found else []):
        view.save(folder / f"view-{i}.png", compress_level=1)
    if max(sheet.size) > imaging.MAX_SIDE:
        sheet.thumbnail((imaging.MAX_SIDE, imaging.MAX_SIDE))
    sheet.save(folder / "source.png")
    return sheet, found


def prepare_image(req: Prepare):
    """Cut out the object (cached per method) and lift the shadows."""
    from PIL import Image
    folder = UPLOADS / check_id(req.image)
    if not (folder / "source.png").exists():
        raise HTTPException(404, "Image not found, please upload it again")
    source = imaging.load_image(folder / "source.png")
    mode = imaging.detect_mode(source) if req.background == "auto" else req.background
    cached = folder / (f"cut-{mode}-{req.threshold}.png" if mode == "black" else f"cut-{mode}.png")
    if cached.exists():
        cut = Image.open(cached).convert("RGBA")
    else:
        try:
            if mode in imaging.NEURAL:
                imaging.ensure_model(mode, hub)
                hub.log("Removing background on the CPU")
            cut, _ = imaging.cutout(source, mode, req.threshold)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        finally:
            if mode in imaging.NEURAL and not settings.keep_loaded:
                imaging.release()       # BiRefNet alone holds about 8 GB
        cut.save(cached)
    return imaging.lift_shadows(cut, req.shadow_lift, req.gamma), mode


@app.post("/api/prepare")
def prepare(req: Prepare) -> dict:
    img, mode = prepare_image(req)
    img.save(UPLOADS / req.image / "prepared.png", compress_level=1)
    return {"url": f"/files/uploads/{req.image}/prepared.png?t={time.time_ns()}", "used": mode}


def new_output(image, source: Path | None = None) -> tuple[str, object]:
    uid = uuid.uuid4().hex[:12]
    out = OUTPUTS / uid
    out.mkdir(parents=True)
    image.save(out / "input.png")
    for view in [*source.glob("view-*.png"), *source.glob("light-*.png")] if source else ():
        shutil.copy(view, out)
    return uid, out


def generate_from_views(req: Generate) -> dict:
    from PIL import Image
    folder = UPLOADS / check_id(req.prepare.image)
    files = [folder / f"view-{i}.png" for i in range(len(req.views))]
    if not files or not all(f.exists() for f in files):
        raise HTTPException(404, "Views not found, please upload the sheet again")
    if text := views.problem(req.views):
        raise HTTPException(422, text)
    uid, out = new_output(Image.open(files[req.views.index("front")]))
    for name, file in zip(req.views, files):
        if name != "skip":
            shutil.copy(file, out / f"view-{name}.png")
    params = req.params.model_dump()
    params.update(variant="mv", steps=min(params["steps"], 20))
    jobs.submit({"id": uid, "action": "full", "engine": req.engine, "params": params,
                 "image": str(out / "input.png"), "out": str(out)}, required_components(req.engine, params))
    return {"id": uid}


@app.post("/api/generate")
def generate(req: Generate) -> dict:
    if jobs.active:
        raise HTTPException(409, "A generation is already running")
    if (req.engine == "hunyuan3d_mv") != (req.views is not None):
        raise HTTPException(422, "Several views work only with Hunyuan3D-2mv, and it works only with them")
    if req.views is not None:
        return generate_from_views(req)
    image, _ = prepare_image(req.prepare)
    uid, out = new_output(image)
    params = req.params.model_dump()
    if req.engine != "hunyuan3d":
        params["texture_size"] = min(params["texture_size"], 2048)
        params["upscale"] = False
    jobs.submit({"id": uid, "action": "full", "engine": req.engine, "params": params,
                 "image": str(out / "input.png"), "out": str(out)},
                required_components(req.engine, params))
    return {"id": uid}


@app.post("/api/repaint")
def repaint(req: Repaint) -> dict:
    """Texture an existing result: with the views it was made from, or with Hunyuan3D-2."""
    from PIL import Image
    src = OUTPUTS / check_id(req.source)
    if not (src / "geometry.npz").exists():
        raise HTTPException(404, "This model has no saved geometry")
    if jobs.active:
        raise HTTPException(409, "A generation is already running")
    image = prepare_image(req.prepare)[0] if req.prepare else Image.open(src / "input.png").convert("RGBA")
    own = any(src.glob("view-*.png"))
    uid, out = new_output(image, src)
    old = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    # the shape stays, so its normal map needs the same smoothing
    params = {**req.params.model_dump(), "flatten": old["params"].get("flatten", 0)}
    jobs.submit({"id": uid, "action": "paint", "engine": old["engine"], "params": params,
                 "source": str(src), "image": str(out / "input.png"), "out": str(out)},
                (views_components if own else paint_components)(req.params.model_dump()))
    return {"id": uid}


@app.post("/api/rebuild")
def rebuild(req: Rebuild) -> dict:
    """New topology, normal map and texture size for a finished model, without generating it again."""
    from PIL import Image
    src = OUTPUTS / check_id(req.source)
    if not (src / "geometry.npz").exists():
        raise HTTPException(404, "This model has no saved geometry")
    if jobs.active:
        raise HTTPException(409, "A generation is already running")
    uid, out = new_output(Image.open(src / "input.png"), src)
    old = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    # what the model was generated with stays, only the mesh settings are new
    params = {**req.params.model_dump(), **{k: old["params"][k] for k in KEPT if k in old["params"]}}
    views_used = params["texture"] and any(src.glob("view-*.png"))
    jobs.submit({"id": uid, "action": "rebuild", "engine": old["engine"], "params": params,
                 "source": str(src), "image": str(out / "input.png"), "out": str(out)},
                views_components(params) if views_used else [])
    return {"id": uid}


@app.post("/api/cancel")
def cancel() -> dict:
    jobs.cancel()
    return {"ok": True}


@app.post("/api/models/{key}/download")
def download(key: str) -> dict:
    if key not in COMPONENTS:
        raise HTTPException(404, "unknown component")
    if key not in downloads.procs:
        threading.Thread(target=downloads.run, args=(key,), daemon=True).start()
    return {"ok": True}


@app.post("/api/models/{key}/cancel")
def download_cancel(key: str) -> dict:
    downloads.cancel(key)
    return {"ok": True}


@app.post("/api/hardware")
def set_hardware(req: Hardware) -> dict:
    if req.gpu not in range(max(1, len(settings.gpus))) or req.profile not in (0, *profiles.PROFILES):
        raise HTTPException(400, "unknown GPU or profile")
    if jobs.active:
        raise HTTPException(409, "Wait for the running generation to finish")
    if req.gpu != settings.gpu:
        jobs.restart_worker()
    settings.gpu, settings.choice = req.gpu, req.profile
    settings.save()
    return {"presets": profiles.presets(settings.profile), "hardware": settings.describe()}


@app.post("/api/memory")
def set_memory(req: Memory) -> dict:
    """Keep models in RAM between runs (faster) or free everything after each run."""
    settings.keep_loaded = req.keep_loaded
    settings.save()
    if not req.keep_loaded and not jobs.active:
        jobs.restart_worker()
        imaging.release()
    return {"hardware": settings.describe()}


@app.post("/api/token")
def set_token(req: Token) -> dict:
    """Kept in memory only; it is gone when the app closes."""
    downloads.token = req.token.strip() or None
    return {"token": bool(downloads.token)}


@app.get("/api/gallery")
def gallery() -> list[dict]:
    items = []
    for meta in OUTPUTS.glob("*/meta.json"):
        if not ID.match(meta.parent.name):
            continue
        try:
            items.append(public(json.loads(meta.read_text(encoding="utf-8"))))
        except (OSError, ValueError, KeyError):
            continue
    return sorted(items, key=lambda m: -m["created"])


@app.post("/api/gallery/delete")
def gallery_delete(req: Remove) -> dict:
    """Delete results from disk. Uploaded source pictures are not touched."""
    active = jobs.active or {}
    busy = {active.get("id"), Path(active["source"]).name if active.get("source") else None}
    deleted, failed = [], []
    for uid in dict.fromkeys(map(check_id, req.ids)):
        folder, trash = OUTPUTS / uid, OUTPUTS / f".trash-{uid}"
        try:
            if uid in busy:
                raise OSError("in use")
            if folder.exists():
                folder.rename(trash)        # all or nothing: fails while a file is open
                shutil.rmtree(trash, ignore_errors=True)
            deleted.append(uid)
        except OSError:
            failed.append(uid)
    if deleted:
        hub.push({"type": "removed", "ids": deleted})
        hub.log(f"Deleted from history: {len(deleted)}")
    return {"deleted": deleted, "failed": failed}


@app.post("/api/open-outputs")
def open_outputs() -> dict:
    os.startfile(OUTPUTS)
    return {"ok": True}


@app.get("/api/download/{uid}/{kind}")
def get_file(uid: str, kind: Literal["glb", "obj"]):
    folder = OUTPUTS / check_id(uid)
    path = folder / ("model.glb" if kind == "glb" else "model_obj.zip")
    if not path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(path, filename=f"forge3d-{uid}.{'glb' if kind == 'glb' else 'obj.zip'}")


@app.websocket("/ws")
async def ws(sock: WebSocket):
    if not same_origin(sock.headers):
        await sock.close(1008)
        return
    await sock.accept()
    hub.clients.add(sock)
    try:
        while True:
            await sock.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        hub.clients.discard(sock)


app.mount("/files", StaticFiles(directory=WORK_DIR), name="files")
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    with socket.socket() as probe:
        busy = probe.connect_ex(("127.0.0.1", args.port)) == 0
    if busy:
        print(f"\n  Port {args.port} is already in use, most likely by Forge3D itself: {url}\n"
              f"  To run a second copy:  run.bat --port {args.port + 1}\n")
        if not args.no_browser:
            webbrowser.open(url)
        sys.exit(1)
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    print(f"\n  Forge3D: {url}\n  Close this window to stop the app.\n")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
