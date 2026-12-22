@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Forge3D - install

echo.
echo  Forge3D installer
echo  -----------------
echo  Everything is installed into this folder (.venv, third_party).
echo  No Visual Studio and no CUDA Toolkit are required: only prebuilt wheels are used.
echo.

rem --- 1. NVIDIA driver -------------------------------------------------------
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo [ERROR] nvidia-smi not found. Install the NVIDIA driver: https://www.nvidia.com/drivers
  goto :fail
)

rem --- 2. Python 3.12 / 3.11 / 3.10 -------------------------------------------
set "PY="
for %%V in (3.12 3.11 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo [ERROR] Python 3.10, 3.11 or 3.12 ^(64-bit^) is required.
  echo         Install it with:  winget install Python.Python.3.12
  goto :fail
)
echo [1/6] Using %PY%

rem Windows cannot load some DLLs from long paths: switch to a short link if needed.
for /f "delims=" %%P in ('%PY% scripts\shortpath.py') do cd /d "%%P"

rem --- 3. Virtual environment --------------------------------------------------
rem Rebuild .venv if the Python it was made from is gone.
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import pip" >nul 2>nul || rmdir /s /q ".venv"
)
if not exist ".venv\Scripts\python.exe" (
  echo [2/6] Creating .venv
  %PY% -m venv .venv || goto :fail
) else (
  echo [2/6] .venv already exists
)
set "VPY=%CD%\.venv\Scripts\python.exe"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PYTHONUTF8=1"
"%VPY%" -m pip install --upgrade "pip<26" "setuptools<81" wheel || goto :fail

rem --- 4. PyTorch + xformers ---------------------------------------------------
rem RTX 50 cards (compute capability 12.x) need CUDA 12.8, everything else uses 12.6.
rem Override with:  set FORGE3D_CUDA=cu126   or   set FORGE3D_CUDA=cu128
if not defined FORGE3D_CUDA (
  set "FORGE3D_CUDA=cu126"
  for /f "delims=." %%C in ('nvidia-smi --query-gpu^=compute_cap --format^=csv^,noheader') do if "%%C"=="12" set "FORGE3D_CUDA=cu128"
)
set "TORCH=torch==2.6.0 torchvision==0.21.0 xformers==0.0.29.post3"
if /i "%FORGE3D_CUDA%"=="cu128" set "TORCH=torch==2.7.1 torchvision==0.22.1 xformers==0.0.31.post1"
echo [3/6] PyTorch + xformers, %FORGE3D_CUDA% (about 2.6 GB)
"%VPY%" -m pip install %TORCH% "numpy==1.26.4" --index-url https://download.pytorch.org/whl/%FORGE3D_CUDA% --extra-index-url https://pypi.org/simple || goto :fail

rem --- 5. Other dependencies: wheels only, never compile -----------------------
echo [4/6] Python packages
"%VPY%" -m pip install --prefer-binary --only-binary=numpy,scipy,numba,pymeshlab,xatlas,fast-simplification,PyNanoInstantMeshes,onnxruntime,opencv-python-headless -r requirements.txt || goto :fail

rem --- 6. Model source code (pinned commits) -----------------------------------
echo [5/6] Hunyuan3D-2 / TRELLIS / TRELLIS.2 / SPAR3D source code
"%VPY%" scripts\fetch_engines.py || goto :fail

echo [6/6] Checking the installation ^(the first time takes 1-3 minutes^)
"%VPY%" scripts\check_env.py || goto :fail

echo.
echo  Done. Start the app with run.bat
echo  Model weights are downloaded from inside the app on first use.
echo.
if not defined FORGE3D_NOPAUSE pause
exit /b 0

:fail
echo.
echo  [FAILED] See the message above. It is safe to run install.bat again.
echo.
if not defined FORGE3D_NOPAUSE pause
exit /b 1
