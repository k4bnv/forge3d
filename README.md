# Forge3D

Turn one image into a textured 3D model (`.glb`, `.obj`) on your own PC. A local web app for Windows 10/11 and NVIDIA cards, built to work with 8 GB of VRAM.

![Forge3D with a generated spaceship](docs/screenshot.png)

- **Five models in one interface:** Hunyuan3D-2 (shape and texture as separate steps), Hunyuan3D-2mv (several views), TRELLIS, TRELLIS.2, SPAR3D
- **No compiler needed:** no Visual Studio, no CUDA Toolkit. The rasterizers and sparse convolutions that normally need building are replaced with Numba and PyTorch code
- **Several views of one object:** drop a sheet with front, side, back, top and bottom views; the shape and the colors come from all of them
- **Image preparation:** background removal, black background keying, shadow lift, gamma
- **Mesh tools:** polygon limit, triangles or quads, smoothing, dent removal, UV unwrap, texture and normal map baking
- **Rebuild mesh:** change the polygon count, topology or texture size of a finished model in under a minute, without generating it again
- **Sharp textures up to 4096:** Hunyuan3D-2 paints 512 px views; Real-ESRGAN enlarges them four times before baking
- **3D viewer:** shaded, clay, matcap, wireframe, normals
- **History:** reopen, repaint or delete earlier results

The same model at 2048 × 2048 without and with **Sharpen texture**:

![Texture without and with Real-ESRGAN](docs/texture.jpg)

## Install

You need an NVIDIA driver (560 or newer, 570 or newer for RTX 50) and Python 3.10, 3.11 or 3.12 x64 (`winget install Python.Python.3.12`). 32 GB of RAM is recommended.

1. Run `install.bat`. Everything goes into `.venv` inside the project folder, and it is safe to run again.
2. Run `run.bat`. The app opens at http://127.0.0.1:7860. Options: `run.bat --port 8000 --no-browser`.

Model weights download on first use, or ahead of time from **Model weights** in the app.

If the project path is longer than 90 characters, both scripts run it through a folder link in `%LOCALAPPDATA%\Forge3D`, because Windows cannot load some DLLs from long paths.

## Graphics cards

The app picks a memory profile by the VRAM of your card. You can change it in the top bar. A smaller profile than your card has also leaves more VRAM for other programs.

| Profile | What changes |
|---|---|
| 4 GB | Hunyuan3D-2 shape without texture; TRELLIS with color; TRELLIS.2 at 512 |
| 6 GB | Everything works, lower octree resolution by default |
| 8 GB | One network in VRAM at a time |
| 12 GB | Networks stay in VRAM while they fit, higher defaults |
| 16 GB, 24 GB | Highest resolution and polygon defaults |

What has been tested, all on one RTX 4060 8 GB:

- 8 GB profile: Hunyuan3D-2 Turbo and Full, TRELLIS, TRELLIS.2 up to 1536
- 4 GB and 6 GB profiles: with PyTorch limited to 3.4 and 5.2 GB
- 12 GB profile: the logic that keeps networks in VRAM, on the 8 GB card
- CUDA 12.8 build for RTX 50: runs, but not tried on an actual RTX 50
- **Not tested:** cards with 12 GB or more, several GPUs in one PC, SPAR3D with real weights

RTX 50 cards get PyTorch 2.7 with CUDA 12.8, all others PyTorch 2.6 with CUDA 12.6. To choose yourself, run `set FORGE3D_CUDA=cu128` (or `cu126`) before `install.bat`. AMD and Intel cards are not supported.

Times on the RTX 4060: Hunyuan3D-2 Balanced about 65 s, Maximum detail about 130 s, TRELLIS about 65 s, TRELLIS.2 at 1024 from 2 to 3 minutes depending on the object.

Models leave RAM and VRAM after each run. Turn on **Keep models in RAM** in the top bar if you generate often: the next run starts faster, but 10 to 20 GB of RAM stays busy.

## Model weights and licenses

| Weights | Size | License |
|---|---|---|
| Hunyuan3D-2 Turbo shape + texture | 4.6 + 7.2 GB, plus 4 GB for Remove light and shadows | Tencent Hunyuan Community License. **Not valid in the EU, the UK and South Korea** |
| Hunyuan3D-2 Full shape | 4.6 GB | same |
| Hunyuan3D-2mv Turbo shape (several views) | 4.6 GB | same |
| Real-ESRGAN x4 | 65 MB | BSD 3-Clause |
| TRELLIS image-large + DINOv2 | 3.6 GB | MIT, Apache 2.0 |
| TRELLIS.2 4B | 9.1 GB, plus 4.8 GB for 1024 and 1536 | MIT |
| DINOv3 (needed by TRELLIS.2) | 1.1 GB | DINOv3 License. Request access on [HuggingFace](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) and enter a token in the app |
| SPAR3D + DINOv2 | 7.9 GB | Stability AI Community License. Accept it on HuggingFace and enter a token in the app |
| BiRefNet or ISNet (background) | 0.2 GB each | see [rembg](https://github.com/danielgatis/rembg) |

The code in this repository is under the [MIT license](LICENSE); the bundled Three.js is MIT too. The repository contains neither weights nor the code of the models above. `install.bat` downloads the code at pinned commits, the app downloads the weights. `backend/upscale.py` rewrites the network definition of [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN). Their licenses apply to you and to what you generate.

TRELLIS.2 runs the code of [TRELLIS.2-stableprojectorz](https://github.com/IgorAherne/TRELLIS.2-stableprojectorz) (MIT), a version of Microsoft's [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) with decoders rewritten for 8 GB cards. Its compiled extensions are replaced with PyTorch and Numba code: the outside of the voxel grid is rebuilt as one closed surface, so hidden inner parts are not exported. The transparency it predicts is not exported yet.

Differences from the original models: TRELLIS color comes from the mesh decoder instead of rendered Gaussians, so it is slightly softer. Hunyuan3D-2 texture uses the turbo paint model. Delight keeps the colors of your picture and only evens out the lighting.

## Several views

Drop one picture that shows the object from several sides on a plain or transparent background. The app switches to **Hunyuan3D-2mv**, the only model that works with several views, cuts the sheet up and guesses the names of the views; check them under the picture and correct them if needed. **Left side** is the left side of the object itself: its front points to the left in the picture.

- Needed: the front and at least one of left, back and right. The model was tested with four of them
- Any other model takes the whole sheet as one object, and Hunyuan3D-2mv does not work with an ordinary picture
- The shape model knows only those four sides. Top and bottom views add color, not shape
- The color is projected straight from your pictures, so the texture paint weights are not needed. Places that no view shows take the color of the nearest visible spot
- **Sharpen texture** enlarges the views with Real-ESRGAN: twice for a 2048 texture, four times for 4096. This is the setting that helps most
- **Remove light and shadows** evens out broad shading in the views. Small highlights painted on glass or metal stay
- **Smooth out dents** evens out waves on large surfaces and keeps the edges. It is set to 40 for this model; change it and press **Rebuild mesh** to compare. If the hull is still uneven, try another seed
- Draw all views at the same scale, without perspective. Where the views contradict each other, details end up in the wrong place
- **Repaint** and **Rebuild mesh** of such a model use the same pictures again

## Normal map and quads

**Normal map** stores the detail that is lost when polygons are removed. It is on by default and is written to both `.glb` and `.obj`.

**Quads** (Mesh → Topology) are built with [Instant Meshes](https://github.com/wjakob/instant-meshes) (BSD 3-Clause) through PyNanoInstantMeshes. Only the `.obj` file keeps them, because glTF stores triangles. Some triangles remain: where a hole had to be closed and where a UV seam crosses a quad. Quads are weaker than triangles on sharp edges and small parts such as thin tubes and rings, so use about 100,000 faces for detailed objects, or stay with triangles if you do not plan to edit the model.

**Rebuild mesh** takes the color from the finished texture, so it cannot add color detail that is not there. Models made before this feature are rebuilt from their own faces and get no normal map.

## Tips

- **Out of video memory:** close games, choose a smaller profile, or lower Octree Resolution.
- **Dark edges of an object on black disappear:** lower Black threshold.
- **Dents or holes in shadows:** raise Shadow Lift to 0.4–0.6.
- **Texture Size:** 2048 is enough for most models. 4096 is slightly crisper up close, takes about 10 s longer and makes files several times larger.
- **Colors look wrong:** turn off Delight and press Repaint.
- **The shape misreads the picture:** try another Seed or the Full variant.

## Tests

Fast checks without weights and without a GPU:

```powershell
.venv\Scripts\python -m unittest -v
```

## Layout

```
backend/
  server.py            HTTP and WebSocket API, job queue, downloads
  worker.py            GPU process: the stages of one generation
  memory.py            VRAM manager
  profiles.py          GPU memory profiles and presets
  config.py            models and pinned weight revisions
  imaging.py           background, shadow lift, gamma
  views.py             sheets with several views, colors projected from them
  dents.py             smoothing of shallow dents that keeps the edges
  meshops.py           decimation, smoothing, UV, baking, export
  raster.py            Numba rasterizer
  postprocess.py       normal map baking, quads, data for Rebuild mesh
  shell.py             closed outer surface for TRELLIS.2
  upscale.py           Real-ESRGAN for the painted views
  engines/             hunyuan.py, trellis.py, trellis2.py, dinov3.py, spar3d.py
  shims/               replacements for extensions that need a compiler
frontend/              plain HTML, CSS and JS with Three.js, no build step
scripts/               model code download, environment check, short path link
tests/                 automatic checks, run without the GUI, render a result to PNG
```

Run without the GUI:

```powershell
.venv\Scripts\python -m tests.run_job hunyuan3d picture.png preset=balanced profile=8 lift=0.4
```
