@echo off
setlocal
set "HERE=%~dp0"
cd /d "%HERE%"
where python >nul 2>nul || (echo Python 3.11-3.13 not found on PATH. & pause & exit /b 1)
if not exist venv (
    echo Creating venv...
    python -m venv venv || (echo venv creation failed. & pause & exit /b 1)
)
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
echo Installing CPU PyTorch (only used for loading checkpoints and the self-check reference)...
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu || (pause & exit /b 1)
echo Installing TensorRT 11.2 (CUDA 13), Triton, cuda-python, safetensors...
python -m pip install -r requirements.txt || (pause & exit /b 1)
echo.
echo Done. Run "run.bat" to start the converter.
pause
