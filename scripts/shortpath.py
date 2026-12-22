"""Print a path to this project that is short enough for Windows DLLs.

cuDNN, onnxruntime and pymeshlab fail to load from long paths even with long
paths enabled in Windows. A long project gets a junction (a folder link, no
copy, no admin rights) in %LOCALAPPDATA%\\Forge3D and runs through it.
"""
import hashlib
import os
import sys
from pathlib import Path

LIMIT = 90


def short_root() -> Path:
    here = Path(os.path.abspath(__file__)).parent.parent
    if len(str(here)) <= LIMIT:
        return here
    import _winapi
    real = here.resolve()
    name = hashlib.md5(str(real).lower().encode()).hexdigest()[:8]
    link = Path(os.environ["LOCALAPPDATA"]) / "Forge3D" / name
    if link.exists() and os.path.samefile(link, real):
        return link
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(link):
        os.rmdir(link)      # a dead link; rmdir never touches a folder with files
    _winapi.CreateJunction(str(real), str(link))
    return link


if __name__ == "__main__":
    # cmd reads the output in the OEM code page
    sys.stdout.buffer.write(str(short_root()).encode("oem"))
