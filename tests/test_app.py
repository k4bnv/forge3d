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

from backend import imaging, profiles, views  # noqa: E402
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


def sheet() -> Image.Image:
    """Six views of a box 2 long, 1.2 wide, 0.8 high with a nose at the front; every side has its own color."""
    img = Image.new("RGB", (1000, 700), (150, 150, 150))
    def put(x, y, w, h, color, nose=None):
        img.paste(color, (x, y, x + w, y + h))
        if nose:
            img.paste(color, nose)
    put(60, 40, 120, 200, (250, 250, 0), (100, 20, 140, 40))        # top, the nose points up
    put(360, 40, 120, 200, (250, 0, 250), (400, 20, 440, 40))       # bottom
    put(660, 100, 120, 80, (250, 0, 0))                             # front
    put(60, 400, 120, 80, (0, 250, 0))                              # back
    put(360, 400, 200, 80, (0, 0, 250), (340, 430, 360, 460))       # left side
    put(660, 400, 200, 80, (0, 250, 250), (860, 430, 880, 460))     # right side
    return img


class Views(unittest.TestCase):
    def test_sheet_is_split_and_named(self):
        found = views.split(sheet().convert("RGBA"))
        self.assertEqual([v["name"] for v in found], ["top", "bottom", "front", "back", "left", "right"])
        self.assertLessEqual(np.abs(np.array(found[2]["box"]) - (660, 100, 780, 180)).max(), 2)

    def test_one_object_is_not_a_sheet(self):
        self.assertEqual(views.split(ball_on(180).convert("RGBA")), [])
        noise = np.random.default_rng(0).integers(0, 255, (200, 200, 3), np.uint8)
        self.assertEqual(views.split(Image.fromarray(noise).convert("RGBA")), [])

    def test_names(self):
        self.assertIsNone(views.problem(["front", "left", "skip", "skip"]))
        for bad in (["left", "back"], ["front", "front", "left"], ["front", "top"]):
            self.assertTrue(views.problem(bad))

    def test_every_side_gets_its_own_color(self):
        import trimesh
        from backend import meshops
        img = sheet().convert("RGBA")
        found = views.split(img)
        pictures = {v["name"]: np.asarray(c) for v, c in zip(found, views.cut(img, [v["box"] for v in found]))}
        body = trimesh.creation.box((1.2, 0.8, 2.0)).subdivide().subdivide()
        nose = trimesh.creation.box((0.4, 0.3, 0.4), trimesh.transformations.translation_matrix((0, -0.05, 1.0)))
        mesh = trimesh.util.concatenate([body, nose])
        v, f, uv = meshops.unwrap(mesh.vertices, mesh.faces)
        tex = views.paint(v, f, uv, pictures, 512)
        points, colors = meshops.sample_surface(meshops.textured(v, f, uv, tex), 20000)
        for side, at, color in (("top", points[:, 1] > 0.399, (1, 1, 0)), ("bottom", points[:, 1] < -0.399, (1, 0, 1)),
                                ("back", points[:, 2] < -0.999, (0, 1, 0)), ("left", points[:, 0] > 0.599, (0, 0, 1)),
                                ("right", points[:, 0] < -0.599, (0, 1, 1)), ("front", points[:, 2] > 1.199, (1, 0, 0))):
            close = np.abs(colors[at] - np.array(color)).max(axis=1) < 0.25
            self.assertGreater(close.mean(), 0.85, side)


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


class PostProcess(unittest.TestCase):
    @staticmethod
    def bumpy():
        import trimesh
        ball = trimesh.creation.icosphere(6)
        v = np.asarray(ball.vertices)
        return v * (1 + 0.01 * np.sin(25 * v[:, :1])), np.asarray(ball.faces)

    def test_normal_map_restores_detail(self):
        """A coarse ball gets the bumps of the dense one, and no normal looks into the surface."""
        import trimesh
        from backend import meshops, postprocess
        dense = postprocess.Detail.of(*self.bumpy())
        ball = trimesh.creation.icosphere(3)
        v, f, uv = meshops.unwrap(ball.vertices, ball.faces)
        blank = Image.new("RGB", (512, 512), "white")
        mesh = meshops.smooth_normals(meshops.textured(v, f, uv, blank), 180)
        image = np.asarray(postprocess.bake_normals(mesh, dense, 512)).astype(float) / 127.5 - 1
        self.assertGreater(image[..., 2].min(), 0)
        self.assertGreater(np.abs(image[..., :2]).max(), 0.1)

    def test_quads(self):
        from backend import postprocess
        import trimesh
        v, f = self.bumpy()
        nv, nf, count = postprocess.quads(postprocess.Detail.of(v, f), 4000)
        self.assertGreater(2 * count, 0.9 * len(nf))
        self.assertLess(abs(len(nf) - 4000), 1000)
        a, b = nf[0:2 * count:2], nf[1:2 * count:2]
        self.assertTrue((a[:, 0] == b[:, 0]).all() and (a[:, 2] == b[:, 1]).all())
        mesh = trimesh.Trimesh(nv, nf, process=False)
        self.assertGreater(mesh.volume, 3.9)                # a ball is 4.19, so it faces outwards
        self.assertLess(np.abs(np.linalg.norm(nv, axis=1) - 1).max(), 0.03)

    def test_inside_of_an_open_surface_is_closed(self):
        """Quads must not be wasted on the inner side when the mesh has an opening."""
        import trimesh
        from backend import postprocess
        ball = trimesh.creation.icosphere(5)
        v, f = np.asarray(ball.vertices), np.asarray(ball.faces)
        f = f[v[f].mean(axis=1)[:, 2] < 0.8]
        mesh = trimesh.Trimesh(*postprocess.inflate(v, f, 0.03, 0.015))
        self.assertTrue(mesh.is_watertight)
        self.assertGreater(mesh.volume, 3.8)
        self.assertLess(mesh.area, 14.5)                    # both sides would be 25

    def test_fill_holes(self):
        import trimesh
        from backend import postprocess
        ball = trimesh.creation.icosphere(3)
        v, f = np.asarray(ball.vertices), np.asarray(ball.faces)
        nv, patch = postprocess.fill_holes(v, f[~(f == 0).any(1)])
        whole = trimesh.Trimesh(nv, np.concatenate([f[~(f == 0).any(1)], patch]))
        self.assertTrue(whole.is_watertight and whole.is_winding_consistent)

    def test_detail_survives_saving(self):
        from backend import postprocess
        detail = postprocess.Detail.of(*self.bumpy())
        with tempfile.TemporaryDirectory() as folder:
            detail.save(Path(folder) / "detail.npz")
            again = postprocess.Detail.load(Path(folder) / "detail.npz")
        self.assertLess(np.abs(again.vertices - detail.vertices).max(), 1e-3)
        self.assertGreater((again.normals * detail.normals).sum(1).min(), 0.99)

    def test_obj_keeps_quads(self):
        import zipfile
        import trimesh
        from backend import meshops
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]], float)
        f = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 2]])
        mesh = meshops.textured(v, f, v[:, :2] / 2, Image.new("RGB", (4, 4)))
        with tempfile.TemporaryDirectory() as folder:
            files = meshops.export(mesh, Path(folder), quads=1)
            with zipfile.ZipFile(Path(folder) / files["obj"]) as z:
                faces = [x.split()[1:] for x in z.read("model.obj").decode().splitlines() if x.startswith("f ")]
        self.assertEqual([len(x) for x in faces], [4, 3])
        self.assertEqual(len({c.split("/")[0] for x in faces for c in x}), 5)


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
        v, f, outside = shell.outer_shell(points, 2 / 100)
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
        self.assertEqual(required_components("hunyuan3d_mv", {"texture": False}), ["hy_shape_mv"])
        self.assertEqual(required_components("hunyuan3d_mv", {"delight": False, "upscale": True}), ["hy_shape_mv", "esrgan"])
        self.assertEqual(required_components("hunyuan3d", {"delight": True}), ["hy_shape_turbo", "hy_paint", "hy_delight"])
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

    def test_dents_go_and_edges_stay(self):
        import trimesh
        from backend.dents import flatten
        box = trimesh.creation.box((1.6, 1.0, 1.2))
        for _ in range(6):
            box = box.subdivide()
        v, f = np.array(box.vertices), np.array(box.faces)
        top = v[:, 1] > 0.499
        v[top, 1] += 0.004 * np.sin(v[top, 0] * 40) * np.sin(v[top, 2] * 40)
        out, _ = flatten(v, f, 0.5)
        inner = top & (abs(v[:, 0]) < 0.7) & (abs(v[:, 2]) < 0.5)
        self.assertLess(out[inner, 1].std(), v[inner, 1].std() / 3)
        self.assertLess(np.abs(np.ptp(out, axis=0) - (1.6, 1.0, 1.2)).max(), 0.015)
        self.assertTrue(np.array_equal(flatten(v, f, 0)[0], v))

    def test_weights_from_another_component_count(self):
        from unittest import mock
        from backend import server
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(server, "repo_dir", lambda _: Path(tmp)):
            name = "hunyuan3d-delight-v2-0/model.bin"
            (Path(tmp) / name).parent.mkdir()
            (Path(tmp) / name).write_bytes(b"1234")
            stamp = {"revision": server.COMPONENTS["hy_paint"]["revision"], "files": {name: 4}}
            (Path(tmp) / ".complete-hy_paint").write_text(json.dumps(stamp))
            self.assertTrue(server.downloads.ready("hy_delight"))
            self.assertFalse(server.downloads.ready("hy_paint"))
            (Path(tmp) / name).write_bytes(b"12")
            self.assertFalse(server.downloads.ready("hy_delight"))

    def test_upload_and_prepare(self):
        code, up = self.upload(png(ball_on(0)))
        self.assertEqual((code, up["width"]), (200, 200))
        self.assertEqual(self.call("/api/prepare", {"image": up["id"]})[1]["used"], "black")

    def test_upload_of_a_sheet(self):
        up = self.upload(png(sheet()))[1]
        self.assertEqual(len(up["views"]), 6)
        up_names = [v["name"] for v in up["views"]]
        body = {"engine": "hunyuan3d_mv", "prepare": {"image": up["id"]}, "params": {}}
        self.assertEqual(self.call("/api/generate", {**body, "views": ["skip"] * 6})[0], 422)
        self.assertEqual(self.call("/api/generate", {**body, "views": ["front", "left"] + ["skip"] * 6})[0], 404)
        # the mode belongs to one model
        self.assertEqual(self.call("/api/generate", body)[0], 422)
        for engine in set(ENGINES) - {"hunyuan3d_mv"}:
            self.assertEqual(self.call("/api/generate", {**body, "engine": engine, "views": up_names})[0], 422)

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
