@echo off
setlocal
set "HERE=%~dp0"
if exist "%HERE%venv\Scripts\python.exe" (
    set "PY=%HERE%venv\Scripts\python.exe"
) else (
    echo No venv found next to run.bat. Run "install_venv.bat" first.
    pause
    exit /b 1
)
set "PYTHONPATH=%HERE%;%PYTHONPATH%"
if "%~1"=="" (
    echo FDAT-RD4 TensorRT AOT-Triton Converter ready.
    echo Examples:
    echo   fdat-rd4-convert model.safetensors --size 720x540 --benchmark
    echo   fdat-rd4-convert model.safetensors --size 1280x720 --benchmark
    echo   fdat-rd4-convert model.safetensors --min 240x240 --opt 720x540 --max 1260x720
    echo   fdat-rd4-convert model.safetensors --size 720x540 --test frame.png
    doskey fdat-rd4-convert="%PY%" -m fdat_rd4_convert $*
    cmd /k
) else (
    "%PY%" -m fdat_rd4_convert %*
)
