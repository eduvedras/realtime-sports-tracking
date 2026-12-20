# INT8 post-training quantization with NVIDIA ModelOpt, in its own virtual environment.
# ModelOpt pins onnx/onnxruntime versions that clash with the main project, so it lives in .venv-quant.
# Calibration runs on ONNX Runtime's CPU provider (no cuDNN needed): ~2.5 s per 1280x736 frame.
# Usage: .\scripts\quantize.ps1 [-Onnx models\yolo26s_sportsmot.onnx] [-NCalib 32]
param([string]$Onnx = "models\yolo26s_sportsmot.onnx", [int]$NCalib = 32)
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..")
if (-not (Test-Path .venv-quant\Scripts\python.exe)) {
    uv venv .venv-quant --python 3.12
    uv pip install --python .venv-quant\Scripts\python.exe "nvidia-modelopt[onnx]==0.49.0" opencv-python-headless
}
$env:PYTHONPATH = "src"
# Windows PowerShell turns each stderr line of a native program into an error record when output is
# redirected; under "Stop" the first progress-bar line would kill the run. Check the exit code instead.
$ErrorActionPreference = "Continue"
.venv-quant\Scripts\python.exe -m rtt.quantize --onnx $Onnx --n-calib $NCalib
exit $LASTEXITCODE
