# NexGen Facial Engine — Training Script (Windows PowerShell)
# Runs single-GPU or multi-GPU training with torchrun.
#
# Single GPU:
#   .\scripts\train_resnet100_arcface_80m.ps1 -NumGPUs 1
#
# Multi-GPU (e.g. 4 GPUs):
#   .\scripts\train_resnet100_arcface_80m.ps1 -NumGPUs 4
#
# Resume:
#   .\scripts\train_resnet100_arcface_80m.ps1 -NumGPUs 1 -Resume "outputs\80m_training\checkpoints\latest.pt"

param(
    [int]$NumGPUs = 1,

    [string]$Config = "configs\large_scale_training_80m.yaml",

    [string]$OutputDir = "outputs\80m_training",

    [string]$TrainManifest = "",

    [string]$Resume = ""
)

# Check Python
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python is not found in PATH. Install Python 3.10+ and try again."
    exit 1
}

# Check CUDA
$cudaAvailable = python -c "import torch; print(torch.cuda.is_available())" 2>$null
if ($cudaAvailable -ne "True") {
    Write-Warning "CUDA is not available. Training will run on CPU (very slow for 80M scale)."
    Write-Warning "For real 80M-scale training, use a CUDA-capable GPU cluster."
}

Write-Host "=== NexGen Facial Engine — 80M Scale Training ===" -ForegroundColor Cyan
Write-Host "GPUs        : $NumGPUs"
Write-Host "Config      : $Config"
Write-Host "Output Dir  : $OutputDir"
Write-Host "CUDA        : $cudaAvailable"
Write-Host ""

# Build argument list
$extraArgs = @()
if ($Resume -ne "") { $extraArgs += "--resume"; $extraArgs += $Resume }
if ($TrainManifest -ne "") { $extraArgs += "--train-manifest"; $extraArgs += $TrainManifest }
$extraArgs += "--output-dir"; $extraArgs += $OutputDir

$env:NPROC_PER_NODE = "$NumGPUs"

if ($NumGPUs -gt 1) {
    Write-Host "Launching multi-GPU training with torchrun (nproc_per_node=$NumGPUs)" -ForegroundColor Yellow
    python -m torch.distributed.run `
        --nproc_per_node=$NumGPUs `
        --nnodes=1 `
        --node_rank=0 `
        -m training.large_scale_trainer_80m `
        --config $Config `
        @extraArgs
} else {
    Write-Host "Launching single-GPU training" -ForegroundColor Yellow
    python -m training.large_scale_trainer_80m `
        --config $Config `
        @extraArgs
}

if ($LASTEXITCODE -ne 0) {
    Write-Error "Training failed (exit code $LASTEXITCODE). Check logs in $OutputDir\logs\"
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "=== Training complete ===" -ForegroundColor Green
Write-Host "Checkpoints : $OutputDir\checkpoints\"
Write-Host "Metrics log : $OutputDir\logs\train_metrics.jsonl"
Write-Host "Audit log   : $OutputDir\logs\training_audit.jsonl"
