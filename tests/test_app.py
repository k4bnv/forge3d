"""Fast checks that need no weights and no GPU:  .venv\\Scripts\\python -m unittest -v"""
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("FORGE3D_WORKSPACE", tempfile.mkdtemp(prefix="forge3d-test-"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from backend import imaging, profiles  # noqa: E402
from backend.config import ENGINES, ROOT, required_components  # noqa: E402


def png(image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def ball_on(background) -> Image.Image:
    y, x = np.mgrid[:200, :200]
    arr = np.full((200, 200, 3), background, np.uint8)
    arr[(x - 100) ** 2 + (y - 100) ** 2 < 60 ** 2] = (200, 90, 40)
    return Image.fromarray(arr)


class Imaging(unittest.TestCase):
    def test_mode_detection(self):
        self.assertEqual(imaging.detect_mode(ball_on(0).convert("RGBA")), "black")
        self.assertEqual(imaging.detect_mode(ball_on(180).convert("RGBA")), "birefnet")
        self.assertEqual(imaging.detect_mode(Image.new("RGBA", (50, 50), (9, 9, 9, 0))), "alpha")

    def test_black_key_keeps_the_object_and_its_holes(self):
        arr = np.array(ball_on(0))
        arr[90:110, 90:110] = 0         # a dark panel inside the object
        cut, used = imaging.cutout(Image.fromarray(arr).convert("RGBA"))
        alpha = np.asarray(cut)[..., 3]
        self.assertEqual(used, "black")
        self.assertEqual((alpha[5, 5], alpha[100, 100]), (0, 255))

    def test_empty_result_is_an_error(self):
        with self.assertRaises(ValueError):
            imaging.cutout(Image.new("RGBA", (64, 64), (0, 0, 0, 255)), "black")

    def test_shadow_lift_only_brightens(self):
        img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (40, 40, 4), np.uint8), "RGBA")
        before, after = np.asarray(img).astype(int), np.asarray(imaging.lift_shadows(img, 0.6)).astype(int)
        self.assertTrue((after[..., :3] >= before[..., :3] - 1).all())
        self.assertTrue((after[..., 3] == before[..., 3]).all())


class Mesh(unittest.TestCase):
    def test_decimate_unwrap_bake_export(self):
        import trimesh
        from backend import meshops
        ball = trimesh.creation.icosphere(4)
        v, f = meshops.process_geometry(np.asarray(ball.vertices), np.asarray(ball.faces), 1000, 0)
        self.assertLessEqual(len(f), 1000)
        v, f, uv = meshops.unwrap(v, f)
        self.assertTrue(0 <= uv.min() and uv.max() <= 1)
        colors = np.tile([[1.0, 0.0, 0.0]], (len(ball.vertices), 1))
        texture, _ = meshops.bake_from_points(v, f, uv, np.asarray(ball.vertices), colors, 128)
        self.assertEqual(np.asarray(texture).reshape(-1, 3).min(axis=0).tolist(), [255, 0, 0])
        with tempfile.TemporaryDirectory() as folder:
            files = meshops.export(meshops.smooth_normals(meshops.textured(v, f, uv, texture), 45), Path(folder))
            loaded = trimesh.load(Path(folder) / files["glb"])
            self.assertEqual(sum(len(g.faces) for g in loaded.geometry.values()), len(f))


    def test_metal_and_roughness_reach_the_file(self):
        import trimesh
        from backend import meshops
        ball = trimesh.creation.icosphere(2)
        v, f, uv = meshops.unwrap(ball.vertices, ball.faces)
        points = np.tile([[0.2, 0.4, 0.6, 1.0, 0.5]], (len(ball.vertices), 1))
        color, surface = meshops.bake_from_points(v, f, uv, np.asarray(ball.vertices), points, 64)
        self.assertEqual(np.asarray(surface)[32, 32].tolist(), [0, 128, 255])
        with tempfile.TemporaryDirectory() as folder:
            files = meshops.export(meshops.textured(v, f, uv, color, surface=surface), Path(folder))
            loaded = next(iter(trimesh.load(Path(folder) / files["glb"]).geometry.values()))
            self.assertIsNotNone(loaded.visual.material.metallicRoughnessTexture)


class Trellis2(unittest.TestCase):
    """The PyTorch replacements for the compiled extensions."""

    def test_neighbours(self):
        import torch
        from backend.engines.trellis2 import neighbour_map
        cells = np.unique(np.random.default_rng(0).integers(0, 9, (200, 3)), axis=0)
        rows = {tuple(c): i for i, c in enumerate(cells.tolist())}
        coords = torch.from_numpy(np.c_[np.zeros(len(cells), int), cells]).int()
        table = neighbour_map(coords, None, (3, 3, 3), (1, 1, 1))["neighbor_map"].numpy()
        steps = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
        expected = [[rows.get(tuple(np.add(c, s).tolist()), -1) for s in steps] for c in cells]
        self.assertEqual(table.tolist(), expected)

    def test_outer_shell(self):
        """Two nested shells with a hole become one: only the outer color survives and nothing sticks out."""
        import trimesh
        from backend import meshops, shell
        ball = trimesh.creation.icosphere(6)
        unit = np.asarray(ball.vertices)
        outer = unit[unit[:, 2] < 0.9995]                   # a gap about 4 cells wide
        points = np.concatenate([outer, unit * 0.95])
        v, f, outside = shell.outer_shell(points, 2 / 100, 3000)
        self.assertTrue(outside[:len(outer)].all())
        self.assertFalse(outside[len(outer):].any())
        v, f = meshops.process_geometry(v, f, 3000, 0)
        radius = np.linalg.norm(v, axis=1)
        self.assertGreater(radius.min(), 0.97)
        self.assertLess(radius.max(), 1.03)
        mesh = trimesh.Trimesh(v, f)
        self.assertTrue(mesh.is_watertight)
        self.assertGreater(mesh.volume, 0)                  # faces look outwards


class Profiles(unittest.TestCase):
    def test_presets_pass_validation(self):
        from backend.server import Params
        for size in profiles.PROFILES:
            for preset in profiles.presets(size).values():
                for engine in ENGINES:
                    Params(**{**preset["common"], **preset[engine]})

    def test_detection(self):
        gb = 1024 ** 3
        self.assertEqual([profiles.detect(int(x * gb)) for x in (2, 4, 6, 7.99, 11.99, 15.9, 32)],
                         [4, 4, 6, 8, 12, 16, 24])

    def test_components(self):
        self.assertEqual(required_components("hunyuan3d", {"texture": False}), ["hy_shape_turbo"])
        self.assertNotIn("trellis2_hd", required_components("trellis2", {"resolution": 512}))
        self.assertIn("trellis2_hd", required_components("trellis2", {"resolution": 1024}))
        self.assertIn("esrgan", required_components("hunyuan3d", {"upscale": True}))


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        cls.base = f"http://127.0.0.1:{port}"
        cls.proc = subprocess.Popen([sys.executable, "-m", "backend.server", "--port", str(port), "--no-browser"],
                                    cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(120):
            try:
                urllib.request.urlopen(cls.base, timeout=2).close()
                return
            except OSError:
                time.sleep(0.25)
        raise RuntimeError("the server did not start")

    @classmethod
    def tearDownClass(cls):
        if os.name == "nt":     # the venv launcher starts the real process as a child
            subprocess.run(["taskkill", "/PID", str(cls.proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL)
        else:
            cls.proc.kill()
        cls.proc.wait()

    def call(self, path, body=None, headers=None, raw=None):
        data = raw if raw is not None else None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data, {"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read() or b"{}")

    def upload(self, data):
        body = (b'--X\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n\r\n' + data + b"\r\n--X--\r\n")
        return self.call("/api/upload", raw=body, headers={"Content-Type": "multipart/form-data; boundary=X"})

    def test_upload_and_prepare(self):
        code, up = self.upload(png(ball_on(0)))
        self.assertEqual((code, up["width"]), (200, 200))
        self.assertEqual(self.call("/api/prepare", {"image": up["id"]})[1]["used"], "black")

    def test_damaged_pictures_are_refused(self):
        noise = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8))
        for data in (b"", b"text", png(noise)[:9000]):
            self.assertEqual(self.upload(data)[0], 415)

    def test_bad_requests(self):
        params = {"engine": "hunyuan3d", "prepare": {"image": "0" * 12}, "params": {}}
        self.assertEqual(self.call("/api/generate", params)[0], 404)
        self.assertEqual(self.call("/api/generate", {**params, "params": {"octree": 9999}})[0], 422)
        self.assertEqual(self.call("/api/prepare", {"image": "../../etc"})[0], 400)
        self.assertEqual(self.call("/api/gallery/delete", {"ids": ["../models"]})[0], 400)

    def test_other_sites_are_blocked(self):
        self.assertEqual(self.call("/api/cancel", {}, {"Origin": "http://example.com"})[0], 403)

    def test_history_delete(self):
        folder = Path(os.environ["FORGE3D_WORKSPACE"]) / "outputs" / "0123456789ab"
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(json.dumps({"id": folder.name, "files": {}, "created": 1}))
        self.assertEqual([g["id"] for g in self.call("/api/gallery")[1]], [folder.name])
        self.assertEqual(self.call("/api/gallery/delete", {"ids": [folder.name]})[1]["deleted"], [folder.name])
        self.assertFalse(folder.exists())


if __name__ == "__main__":
    unittest.main()
