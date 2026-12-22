"""Run one generation without the GUI:  python -m tests.run_job <engine> <image> [key=value ...]"""
import json
import sys
import threading
import uuid

from backend import imaging
from backend import profiles
from backend.config import OUTPUTS
from backend.worker import Runner

if __name__ == "__main__":
    engine, path, extra = sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:])
    size = int(extra.pop("profile", 8))
    preset = profiles.presets(size)[extra.pop("preset", "balanced")]
    params = {"variant": "turbo", "seed": 42, "delight": True, "smooth_angle": 45.0, "topology": "triangles", "normal_map": True,
              **preset["common"], **preset[engine]}
    lift, background = float(extra.pop("lift", 0)), extra.pop("background", "auto")
    params.update({k: json.loads(v) if v[0] in "0123456789tf" and v not in ("turbo", "full") else v
                   for k, v in extra.items()})
    uid = uuid.uuid4().hex[:12]
    out = OUTPUTS / uid
    out.mkdir(parents=True)
    img, mode = imaging.cutout(imaging.load_image(path), background)
    imaging.lift_shadows(img, lift).save(out / "input.png")

    def show(m):
        if m["type"] == "log":
            print(f"[{m['level']}] {m['text']}", flush=True)

    meta = Runner(show, threading.Event()).run(
        {"id": uid, "action": "full", "engine": engine, "params": params,
         "profile": {"keep": profiles.PROFILES[size]["keep"], "cap_gb": profiles.PROFILES[size]["cap"]},
         "image": str(out / "input.png"), "out": str(out)})
    print(json.dumps({k: meta[k] for k in ("id", "faces", "vertices", "textured", "seconds")}), mode)
