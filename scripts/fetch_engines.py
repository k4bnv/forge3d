"""Download pinned source snapshots of the model repositories into third_party/.

Plain zip snapshots are used, so git is not needed. Nothing from these
repositories is compiled: their native extensions are replaced by backend/shims.
"""
from __future__ import annotations

import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "third_party"

# name, repo, commit, sub-path inside the repo to keep, destination, files that must exist
SOURCES = [
    ("Hunyuan3D-2", "Tencent-Hunyuan/Hunyuan3D-2", "f8db63096c8282cb27354314d896feba5ba6ff8a",
     ["hy3dgen/", "LICENSE", "NOTICE"], "hunyuan3d", "hy3dgen/shapegen/pipelines.py"),
    ("TRELLIS", "microsoft/TRELLIS", "193e0502b5cb3eb5997ec457d5340e95d09b158e",
     ["trellis/", "LICENSE"], "trellis", "trellis/models/__init__.py"),
    ("FlexiCubes", "MaxtirError/FlexiCubes", "815e075a2a400d06c48d94c347674344ed6ae5c5",
     ["flexicubes.py", "tables.py", "LICENSE.txt"], "trellis/trellis/representations/mesh/flexicubes",
     "flexicubes.py"),
    # Microsoft's TRELLIS.2 with the decoders rewritten for 8 GB cards
    ("TRELLIS.2", "IgorAherne/TRELLIS.2-stableprojectorz", "e7252619396546b93bf1a3e1f9f0406218e195a6",
     ["trellis2/", "LICENSE"], "trellis2", "trellis2/models/__init__.py"),
    ("SPAR3D", "Stability-AI/stable-point-aware-3d", "fdc311b16809e6a8adc2f5a3407ebb3db1a95bd1",
     ["spar3d/", "load/", "LICENSE.md"], "spar3d", "spar3d/system.py"),
]


def fetch(name, repo, commit, keep, dest, probe) -> None:
    target = DEST / dest
    stamp = target / f".commit-{name}"
    if stamp.exists() and stamp.read_text() == commit and (target / probe).exists():
        print(f"  {name}: already present")
        return
    url = f"https://codeload.github.com/{repo}/zip/{commit}"
    print(f"  {name}: downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "forge3d-installer"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    archive = zipfile.ZipFile(io.BytesIO(data))
    base = target.resolve()
    for info in archive.infolist():
        if info.is_dir():
            continue
        rel = "/".join(PurePosixPath(info.filename).parts[1:])
        if not any(rel == k or (k.endswith("/") and rel.startswith(k)) for k in keep):
            continue
        out = (target / rel).resolve()
        if base not in out.parents:
            raise RuntimeError(f"unsafe path in archive: {info.filename}")
        out.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst)
    if not (target / probe).exists():
        raise RuntimeError(f"{name}: expected file {probe} is missing after extraction")
    stamp.write_text(commit)


if __name__ == "__main__":
    try:
        for source in SOURCES:
            fetch(*source)
    except Exception as exc:  # shown by install.bat
        print(f"[ERROR] {exc}")
        sys.exit(1)
