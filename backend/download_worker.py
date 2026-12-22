"""Download one component in its own process and print JSON progress lines.

A separate process can be killed at any moment; huggingface_hub then resumes
from the *.incomplete file on the next start.
"""
from __future__ import annotations

import fnmatch
import json
import os
import sys
import threading
import time

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"          # plain HTTP: resumable and measurable on disk
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from .config import COMPONENTS, repo_dir  # noqa: E402


def emit(**kw) -> None:
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def select(siblings, spec):
    keep, skip = spec["files"], spec.get("ignore", [])
    for s in siblings:
        if any(fnmatch.fnmatch(s.rfilename, p) for p in keep) and \
                not any(fnmatch.fnmatch(s.rfilename, p) for p in skip):
            yield s.rfilename, int(s.size or 0)


def fetch_url(key: str, spec: dict) -> int:
    """A single file from a plain URL, verified by sha256."""
    import hashlib
    import urllib.request

    name = spec["files"][0]
    path = repo_dir(spec["repo"]) / name
    part = path.with_name(name + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    digest, done, start, shown = hashlib.sha256(), 0, time.time(), 0.0
    try:
        with urllib.request.urlopen(spec["url"], timeout=60) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            emit(type="file", name=name, size=total)
            while chunk := r.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if time.time() - shown > 0.5:
                    shown = time.time()
                    emit(type="progress", done=done, total=total, speed=done / max(shown - start, 0.1))
        if digest.hexdigest() != spec["sha256"]:
            raise RuntimeError("checksum mismatch, try again")
        part.replace(path)
        (path.parent / f".complete-{key}").write_text(
            json.dumps({"revision": spec["revision"], "files": {name: done}}))
        emit(type="done", total=done)
        return 0
    except Exception as exc:
        part.unlink(missing_ok=True)
        emit(type="error", code="failed", message=f"{type(exc).__name__}: {exc}")
        return 1


def main(key: str) -> int:
    if "url" in COMPONENTS[key]:
        return fetch_url(key, COMPONENTS[key])
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    spec = COMPONENTS[key]
    local = repo_dir(spec["repo"])
    token = os.environ.get("FORGE3D_HF_TOKEN") or None
    try:
        info = HfApi(token=token).model_info(spec["repo"], revision=spec["revision"], files_metadata=True)
        files = list(select(info.siblings, spec))
        if not files:
            raise RuntimeError("no files matched")
        total = sum(size for _, size in files)
        partial_dir = local / ".cache" / "huggingface" / "download"
        stop = threading.Event()

        def measure() -> int:
            done = sum(min((local / n).stat().st_size, s) for n, s in files if (local / n).exists())
            if partial_dir.exists():
                for p in partial_dir.rglob("*.incomplete"):
                    try:
                        done += p.stat().st_size
                    except OSError:
                        pass
            return min(done, total)

        def monitor() -> None:
            last, t_last, speed = measure(), time.time(), 0.0
            while not stop.wait(0.7):
                now, t = measure(), time.time()
                inst = max(0, now - last) / max(t - t_last, 1e-3)
                speed = inst if speed == 0 else speed * 0.8 + inst * 0.2
                last, t_last = now, t
                emit(type="progress", done=now, total=total, speed=speed)

        threading.Thread(target=monitor, daemon=True).start()
        for name, size in files:
            path = local / name
            if path.exists() and path.stat().st_size == size:
                continue
            emit(type="file", name=name, size=size)
            hf_hub_download(spec["repo"], name, revision=spec["revision"], local_dir=local, token=token)
        stop.set()
        bad = [n for n, s in files if not (local / n).exists() or (local / n).stat().st_size != s]
        if bad:
            raise RuntimeError("size mismatch: " + ", ".join(bad))
        (local / f".complete-{key}").write_text(
            json.dumps({"revision": spec["revision"], "files": dict(files)}))
        emit(type="done", total=total)
        return 0
    except (GatedRepoError, RepositoryNotFoundError):
        emit(type="error", code="gated",
             message=f"No access to {spec['repo']}. Accept the license at https://huggingface.co/{spec['repo']} "
                     "and enter a HuggingFace token (Read).")
        return 2
    except Exception as exc:
        emit(type="error", code="failed", message=f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
