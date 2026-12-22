"""Hunyuan3D-2 in two independent steps: shape generation, then texture paint."""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .. import imaging, meshops, upscale
from ..config import COMPONENTS, repo_dir
from ..memory import flush
from .base import Context, Engine, RawMesh, add_paths, fast_init, load_mapped, track_scheduler

SHAPE_STAGES = ["Analyzing image", "Generating shape", "Decoding volume"]
PAINT_STAGES = ["Removing baked light", "Normal maps", "Painting views", "Baking texture"]
SHARPEN = "Sharpening views"        # optional, after "Painting views"

AZIMUTHS = [0, 90, 180, 270, 0, 180]
ELEVATIONS = [0, 0, 0, 0, 90, -90]
WEIGHTS = [1, 0.1, 0.5, 0.1, 0.05, 0.05]
BOUND = 1.01
FEATHER = 0.03      # soft edge of a view, as a share of its width


class HunyuanEngine(Engine):
    # ---------------------------------------------------------------- loading
    def _load_shape(self, variant: str):
        add_paths("hunyuan3d")
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
        spec = COMPONENTS[f"hy_shape_{variant}"]
        config, weights = (repo_dir(spec["repo"]) / f for f in spec["files"])
        with fast_init(torch.float16):
            pipe = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
                str(weights), str(config), device="cpu", dtype=torch.float16, use_safetensors=True)
        pipe.vae.encoder = None     # only needed for training
        for m in (pipe.vae, pipe.model, pipe.conditioner):
            m.eval().requires_grad_(False)
        return pipe

    def _load_delight(self):
        from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline
        folder = repo_dir("tencent/Hunyuan3D-2") / "hunyuan3d-delight-v2-0"
        pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            folder, torch_dtype=torch.float16, safety_checker=None, local_files_only=True)
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def _load_paint(self):
        """Assemble the paint pipeline by hand.

        The stock loader keeps the 7.3 GB fp32 checkpoint in RAM and executes code
        from the model folder; here it is memory-mapped and copied straight to fp16.
        """
        add_paths("hunyuan3d")
        from diffusers import AutoencoderKL, DDIMScheduler, LCMScheduler, UNet2DConditionModel
        from hy3dgen.texgen.hunyuanpaint.pipeline import HunyuanPaintPipeline
        from hy3dgen.texgen.hunyuanpaint.unet.modules import UNet2p5DConditionModel
        folder = repo_dir("tencent/Hunyuan3D-2") / "hunyuan3d-paint-v2-0-turbo"
        cfg = json.loads((folder / "unet" / "config.json").read_text(encoding="utf-8"))
        with fast_init(torch.float16):
            unet = UNet2p5DConditionModel(UNet2DConditionModel(**cfg))
        unet.load_state_dict(load_mapped(folder / "unet" / "diffusion_pytorch_model.bin"), strict=True)
        unet = unet.to(torch.float16).eval().requires_grad_(False)
        vae = AutoencoderKL.from_pretrained(folder / "vae", torch_dtype=torch.float16,
                                            local_files_only=True, use_safetensors=False)
        pipe = HunyuanPaintPipeline(
            vae=vae.eval(), text_encoder=None, tokenizer=None, unet=unet, feature_extractor=None,
            scheduler=DDIMScheduler.from_pretrained(folder / "scheduler"))
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
        pipe.set_turbo(True)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    # ------------------------------------------------------------------ shape
    @torch.no_grad()
    def shape(self, image, p: dict, views: dict | None = None) -> RawMesh:
        """`views` maps front, left, back and right to pictures and selects the multi-view model."""
        ctx, mm = self.ctx, self.mm
        variant = "mv" if views else p.get("variant", "turbo")
        name = f"Hunyuan3D-2 Shape {variant}"
        other = [k for k in self.parts if k.startswith("Hunyuan3D-2 Shape") and k != name]
        if other:
            self.drop(*other)

        ctx.stage("Analyzing image")
        pipe = self.part(name, lambda: self._load_shape(variant), 6)
        if views:
            # The stock code stretches every view to the frame on its own. That loses their common
            # scale, and a long narrow object comes out as wide as it is long.
            views = same_scale(views)
            pipe.image_processor.recenter = lambda array, border_ratio: (array[..., :3], array[..., 3:])
        inputs = pipe.prepare_image(views or image)
        picture = inputs.pop("image")
        embedded = getattr(pipe.model, "guidance_embed", False) is True
        with mm.on_gpu("DINOv2", pipe.conditioner):
            cond = pipe.encode_cond(image=picture, additional_cond_inputs=inputs,
                                    do_classifier_free_guidance=not embedded, dual_guidance=False)

        ctx.stage("Generating shape")
        from hy3dgen.shapegen.pipelines import retrieve_timesteps
        steps, scale = int(p["steps"]), float(p["guidance"])
        with mm.on_gpu("DiT fp16", pipe.model):
            times, _ = retrieve_timesteps(pipe.scheduler, steps, "cuda", sigmas=np.linspace(0, 1, steps))
            gen = torch.Generator("cpu").manual_seed(int(p["seed"]))
            latents = torch.randn((1, *pipe.vae.latent_shape), generator=gen, dtype=torch.float32)
            latents = latents.to("cuda", torch.float16)
            guidance = torch.tensor([scale], device="cuda", dtype=torch.float16) if embedded else None
            for i, t in enumerate(times):
                x = latents if embedded else torch.cat([latents] * 2)
                ts = t.expand(x.shape[0]).to(latents.dtype) / pipe.scheduler.config.num_train_timesteps
                pred = pipe.model(x, ts, cond, guidance=guidance)
                if not embedded:
                    c, u = pred.chunk(2)
                    pred = u + scale * (c - u)
                latents = pipe.scheduler.step(pred, t, latents).prev_sample
                ctx.step(i + 1, len(times))
            if not torch.isfinite(latents).all():
                raise RuntimeError("The model returned NaN. Try another seed.")
            latents = latents.cpu()
        del cond

        ctx.stage("Decoding volume")
        octree = int(p["octree"])
        with mm.on_gpu("ShapeVAE", pipe.vae):
            z = pipe.vae(latents.to("cuda") / pipe.vae.scale_factor)
            first = mm.chunk(per_item_bytes=24_000, lo=8_000, hi=250_000)
            grid = mm.retry_oom(lambda n: decode_volume(pipe.vae.geo_decoder, z, octree, n, ctx),
                                [first, max(first // 3, 4000), 2000], "Volume decoder")
            del z
        self.make_room()

        ctx.log("Marching Cubes on the CPU")
        from skimage.measure import marching_cubes
        if not (grid.min() < 0 < grid.max()):
            raise RuntimeError("No surface found. Try another seed or more steps.")
        v, f, _, _ = marching_cubes(grid, 0.0, method="lewiner")
        # skimage winds the triangles inwards for "positive = inside"
        return RawMesh(vertices=v / octree * 2 * BOUND - BOUND, faces=f[:, ::-1])

    # ------------------------------------------------------------------ paint
    @torch.no_grad()
    def paint(self, v, f, image, p: dict):
        """Texture a mesh. Returns (vertices, faces, uv, PIL texture)."""
        add_paths("hunyuan3d")
        import trimesh
        from hy3dgen.texgen.differentiable_renderer import mesh_render
        from ..raster import vertex_inpaint
        mesh_render.meshVerticeInpaint = lambda tex, mask, vp, vuv, pi, ui: vertex_inpaint(
            tex.astype(np.float32), np.ascontiguousarray(mask), vp.astype(np.float64),
            vuv.astype(np.float64), pi.astype(np.int64), ui.astype(np.int64))
        ctx = self.ctx
        self.make_room()
        size = int(p["texture_size"])

        ctx.stage("Removing baked light")
        ref = imaging.square_crop(image, 1.4, 512)
        ref = self._delight(ref) if p.get("delight", True) else _on_white(ref)

        ctx.stage("Normal maps")
        ctx.progress(0.0, "UV unwrap (xatlas)")
        v, f, uv = meshops.unwrap(v, f)
        ctx.progress(0.5, "normals and positions")
        self.mm.room(3.0)       # the renderer allocates outside on_gpu()
        render = mesh_render.MeshRender(default_resolution=min(size, 2048), texture_size=size)
        render.load_mesh(trimesh.Trimesh(v, f, process=False, visual=trimesh.visual.TextureVisuals(uv=uv)))
        views = list(zip(ELEVATIONS, AZIMUTHS))
        normals = [render.render_normal(e, a, use_abs_coor=True, return_type="pl") for e, a in views]
        positions = [render.render_position(e, a, return_type="pl") for e, a in views]

        ctx.stage("Painting views")
        images = self._multiview(ref, normals, positions, int(p["seed"]))

        if p.get("upscale"):
            ctx.stage(SHARPEN)
            images = self._sharpen(images)

        ctx.stage("Baking texture")
        texture = self._bake(render, images, size)
        del render
        self.make_room()
        return v, f, uv, texture

    def _bake(self, render, images, size: int):
        """Project the views onto the texture and blend them by viewing angle.

        Adds the views up one by one: keeping all twelve maps, as upstream does,
        takes 1.6 GB at 4096.
        """
        res = min(size, 3072)       # 3072 px per view already exceed the texel density of a 4K texture
        merged = torch.zeros(size, size, 3, device="cuda")
        trust = torch.zeros(size, size, 1, device="cuda")
        for i, (view, e, a) in enumerate(zip(images, ELEVATIONS, AZIMUTHS)):
            pixels = torch.from_numpy(np.array(view.convert("RGB").resize((res, res), Image.LANCZOS)))
            pixels = torch.cat([pixels.cuda().float() / 255, _feather(render, res, e, a)], -1)
            tex, cos, _ = render.back_project(pixels, e, a)
            tex, soft = tex[..., :3], tex[..., 3:]
            weight = WEIGHTS[i] * cos ** 4 * soft
            new = weight > 0
            if (new & (trust == 0)).sum() > 0.01 * new.sum():      # adds something not painted yet
                merged += tex * weight
                trust += weight
            del pixels, tex, cos, soft, weight, new
            self.ctx.step(i + 1, len(images) + 1, "view")
        merged = (merged / trust.clamp(min=1e-8)).cpu()
        mask = (trust > 1e-8).squeeze(-1).cpu().numpy().astype(np.uint8) * 255
        del trust
        render.to("cpu")
        flush()
        return Image.fromarray(render.uv_inpaint(merged, mask))

    def views(self, pictures: dict, p: dict, ready: dict) -> dict:
        """Prepare pictures of the object for projection: even out the light, then enlarge.

        `ready` has a file per view that keeps the evened picture, for Rebuild mesh and Repaint.
        """
        import cv2
        add_paths("hunyuan3d")
        ctx = self.ctx
        out = {k: im.convert("RGBA") for k, im in pictures.items()}
        self.make_room()
        if p.get("delight"):
            ctx.stage(PAINT_STAGES[0])
            for i, (k, im) in enumerate(list(out.items())):
                if ready[k].exists():
                    out[k] = Image.open(ready[k]).convert("RGBA")
                else:
                    ctx.log(f"View {i + 1} of {len(out)}: {k}")
                    out[k] = self._even_light(im)
                    out[k].save(ready[k])
        if p.get("upscale"):
            ctx.stage(SHARPEN)
            scale = views_scale(p)
            # the network must not see the background, or its color creeps into the edges
            filled = []
            for im in out.values():
                arr = np.array(im)
                solid = cv2.erode((arr[..., 3] > 127).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                filled.append(Image.fromarray(meshops.dilate(arr[..., :3], solid)))
            for (k, im), large in zip(list(out.items()), self._sharpen(filled)):
                # finer than the texture would only leave jagged lines
                large = large.resize((im.width * scale, im.height * scale), Image.LANCZOS)
                large.putalpha(im.getchannel("A").resize(large.size, Image.BICUBIC))
                out[k] = large
        self.make_room()
        return out

    def _even_light(self, image):
        """Delight works at 512 px. Only its broad changes of lightness are used, the detail stays."""
        import cv2
        small = imaging.square_crop(image, 1.15, 512)
        before, after = (cv2.cvtColor(np.asarray(im.convert("RGB")).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
                         for im in (small, self._delight(small)))
        inside = (cv2.erode(np.asarray(small)[..., 3], np.ones((5, 5), np.uint8)) > 200).astype(np.float32)
        change = cv2.GaussianBlur((after - before) * inside, (0, 0), 10) / (cv2.GaussianBlur(inside, (0, 0), 10) + 1e-3)
        arr = np.array(image)
        # back to the frame of the picture: the inverse of square_crop
        ys, xs = np.nonzero(arr[..., 3] > 200)
        half = (max(np.ptp(xs), np.ptp(ys)) + 1) * 1.15 / 2
        left, top = (xs.min() + xs.max() + 1) / 2 - half, (ys.min() + ys.max() + 1) / 2 - half
        k = 2 * half / 512
        change = cv2.warpAffine(change, np.array([[k, 0, left], [0, k, top]]), (arr.shape[1], arr.shape[0]),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        lab = cv2.cvtColor(arr[..., :3].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        lab[..., 0] = np.clip(lab[..., 0] + change, 0, 100)
        arr[..., :3] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255 + 0.5, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, "RGBA")

    def _sharpen(self, images):
        """512 px views to 2048 px: plain resizing would leave 2K textures blurry."""
        net = self.part("Real-ESRGAN", upscale.load, 0.5)
        out = []
        with self.mm.on_gpu("Real-ESRGAN fp16", net):
            for i, im in enumerate(images):
                out.append(self.mm.retry_oom(lambda tile: upscale.upscale(net, im, tile, self.ctx.check),
                                             [512, 256, 128], "Real-ESRGAN"))
                self.ctx.step(i + 1, len(images), "view")
        return out

    def _delight(self, ref):
        """Remove baked lighting, keep the colors of the picture."""
        import cv2
        arr = np.array(ref)
        alpha = cv2.erode(arr[..., 3], np.ones((3, 3), np.uint8))
        arr[alpha == 0, :3] = 255
        a = alpha[..., None] / 255.0
        target = arr[..., :3] / 255.0
        pipe = self.part("Hunyuan3D-2 Delight", self._load_delight, 6)
        restore = track_scheduler(pipe.scheduler, self.ctx, 50)
        try:
            with self.mm.on_gpu("Delight fp16", pipe.text_encoder, pipe.vae, pipe.unet):
                out = pipe(prompt="", image=Image.fromarray(arr[..., :3]), height=512, width=512,
                           generator=torch.manual_seed(42), num_inference_steps=50,
                           image_guidance_scale=1.5, guidance_scale=1.0).images[0]
        finally:
            restore()
        # Upstream matches mean and deviation per RGB channel, which turns grey metal navy.
        # Here the network only decides lightness; the color itself comes from the picture.
        lab = cv2.cvtColor(target.astype(np.float32), cv2.COLOR_RGB2LAB)
        light = cv2.cvtColor(np.asarray(out).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
        inside = alpha > 127
        s, t = light[inside], lab[..., 0][inside]
        lab[..., 0] = np.clip((light - s.mean()) * min(1.0, t.std() / max(s.std(), 1e-6)) + t.mean(), 0, 100)
        fixed = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
        return Image.fromarray(((fixed * a + 1 - a) * 255).astype(np.uint8))

    def _multiview(self, ref, normals, positions, seed: int):
        pipe = self.part("Hunyuan3D-2 Paint", self._load_paint, 8)
        unet = pipe.unet
        base = {0: 12, 90: 40, -90: 36}
        camera = [(((az // 30) + 9) % 12) // (1 if el == 0 else 3) + base[el]
                  for az, el in zip(AZIMUTHS, ELEVATIONS)]
        resized = [im.resize((512, 512)) for im in normals + positions]
        n = len(normals)

        # The reference branch (unet_dual) sees the same input on every step. Run it
        # once, keep its features and move its 1.8 GB back to RAM.
        captured: dict = {}
        original = unet.forward

        def remember(module, args, kwargs):
            captured["features"] = kwargs["cross_attention_kwargs"]["condition_embed_dict"]

        def forward(*args, **kwargs):
            if "features" in captured:
                return original(*args, condition_embed_dict=captured["features"], **kwargs)
            out = original(*args, **kwargs)
            unet.unet_dual.to("cpu")
            torch.cuda.empty_cache()
            return out

        hook = unet.unet_dual.register_forward_pre_hook(remember, with_kwargs=True)
        unet.forward = forward
        restore = track_scheduler(pipe.scheduler, self.ctx, 10)
        try:
            with self.mm.on_gpu("Paint UNet fp16", pipe.vae, unet):
                pipe.vae.enable_slicing()
                torch.manual_seed(seed)
                return pipe([ref], width=512, height=512, num_in_batch=n,
                            camera_info_gen=[camera], camera_info_ref=[[0]],
                            normal_imgs=[resized[:n]], position_imgs=[resized[n:]],
                            generator=torch.Generator("cuda").manual_seed(seed)).images
        finally:
            restore()
            hook.remove()
            del unet.forward
            captured.clear()


def _feather(render, res: int, elev: float, azim: float) -> torch.Tensor:
    """Weight that fades towards the silhouette and depth steps of a view.

    Without it a view stops dead at its last visible pixel and the next one
    starts there with other colors, which shows as ragged patches.
    """
    import cv2
    from hy3dgen.texgen.differentiable_renderer.camera_utils import get_mv_matrix, transform_pos
    camera = transform_pos(get_mv_matrix(elev=elev, azim=azim, camera_distance=render.camera_distance, center=None),
                           render.vtx_pos, keepdim=True)
    rast, _ = render.raster_rasterize(transform_pos(render.camera_proj_mat, camera), render.pos_idx,
                                      resolution=(res, res))
    depth, _ = render.raster_interpolate((camera[:, 2:3] / camera[:, 3:4])[None].contiguous(), rast, render.pos_idx)
    seen = (rast[0, ..., -1] > 0).cpu().numpy()
    depth = np.where(seen, depth[0, ..., 0].cpu().numpy(), -100.0).astype(np.float32)
    box = np.ones((3, 3), np.uint8)
    step = cv2.dilate(depth, box) - cv2.erode(depth, box) > 0.02     # the model is 1.15 units long
    distance = cv2.distanceTransform((~step & seen).astype(np.uint8), cv2.DIST_L2, 5)
    t = np.clip(distance / (res * FEATHER), 0.02, 1)
    return torch.from_numpy((t * t * (3 - 2 * t)).astype(np.float32)).cuda()[..., None]


def views_scale(p: dict) -> int:
    """How many times larger than the originals the prepared pictures are."""
    return max(1, min(4, int(p["texture_size"]) // 1024)) if p.get("upscale") else 1


def same_scale(views: dict, size: int = 512, margin: float = 0.15) -> dict:
    """Center every view on a white square with one scale for all. Alpha stays as the mask."""
    boxes = {k: im.getchannel("A").point(lambda a: 255 * (a > 127)).getbbox() for k, im in views.items()}
    side = max(max(x1 - x0, y1 - y0) for x0, y0, x1, y1 in boxes.values()) / (1 - margin) / 2
    out = {}
    for k, im in views.items():
        x0, y0, x1, y1 = boxes[k]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        im = im.crop((round(cx - side), round(cy - side), round(cx + side), round(cy + side)))
        im = im.resize((size, size), Image.LANCZOS)
        white = _on_white(im)
        white.putalpha(im.getchannel("A"))
        out[k] = white
    return out


def _on_white(ref):
    bg = Image.new("RGBA", ref.size, (255, 255, 255, 255))
    bg.alpha_composite(ref)
    return bg.convert("RGB")


@torch.no_grad()
def decode_volume(geo_decoder, latents, resolution: int, chunk: int, ctx: Context) -> np.ndarray:
    """Coarse-to-fine occupancy decoding.

    Hunyuan's default decoder evaluates every grid point (135 M at 512³). Here only
    cells next to the surface are refined, which needs a few percent of the work.
    """
    levels = [resolution]
    while levels[0] % 2 == 0 and levels[0] // 2 >= 60:
        levels.insert(0, levels[0] // 2)
    dev, dtype = latents.device, latents.dtype

    def evaluate(index: torch.Tensor, res: int, level: int) -> torch.Tensor:
        out = torch.empty(len(index), dtype=torch.float32, device=dev)
        for s in range(0, len(index), chunk):
            ctx.check()
            pts = index[s:s + chunk].float() / res * (2 * BOUND) - BOUND
            out[s:s + chunk] = geo_decoder(queries=pts[None].to(dtype), latents=latents).float().view(-1)
            ctx.progress((level + min(1.0, (s + chunk) / len(index))) / len(levels), f"{res}³")
        return out

    axis = torch.arange(levels[0] + 1, device=dev)
    index = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).view(-1, 3)
    grid = evaluate(index, levels[0], 0).view([levels[0] + 1] * 3)
    del index
    for level, res in enumerate(levels[1:], 1):
        high = F.max_pool3d(grid[None, None], 3, 1, 1)[0, 0]
        low = -F.max_pool3d(-grid[None, None], 3, 1, 1)[0, 0]
        near = ((high > 0) & (low < 0)) | (grid.abs() < 0.95)
        del high, low
        # nearest-neighbour upsampling keeps the sign of cells that are not refined
        src = (torch.arange(res + 1, device=dev) + 1) // 2
        fine = grid[src][:, src][:, :, src]
        active = near[src][:, src][:, :, src]
        active = F.max_pool3d(active[None, None].half(), 3, 1, 1)[0, 0] > 0
        index = active.nonzero()
        del near, active
        fine[index[:, 0], index[:, 1], index[:, 2]] = evaluate(index, res, level)
        del index
        grid = fine
    return grid.cpu().numpy()
