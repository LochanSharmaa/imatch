# NexGen Facial Engine — Evaluation Script (Windows PowerShell)
# Runs verification benchmark evaluation on a pairs CSV.
#
# Usage:
#   .\scripts\evaluate_80m.ps1 -ScoresCSV "artifacts\scores.csv"
#
# Or with model checkpoint:
#   .\scripts\evaluate_80m.ps1 -Checkpoint "outputs\80m_training\checkpoints\best.pt" `
#       -PairsCSV "manifests\val_pairs.csv" -OutputDir "artifacts\reports"

param(
    [string]$ScoresCSV = "",

    [string]$Checkpoint = "",

    [string]$PairsCSV = "",

    [string]$OutputDir = "artifacts\reports",

    [string]$Config = "configs\large_scale_training_80m.yaml"
)

# Check Python
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python is not found in PATH. Install Python 3.10+ and try again."
    exit 1
}

Write-Host "=== NexGen Facial Engine — Evaluation ===" -ForegroundColor Cyan
Write-Host "Output Dir  : $OutputDir"
Write-Host ""

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

if ($ScoresCSV -ne "") {
    Write-Host "Running benchmark from pre-computed scores CSV: $ScoresCSV" -ForegroundColor Yellow
    python -m evaluation.benchmark_protocol_80m `
        --scores $ScoresCSV `
        --out "$OutputDir\verification_report.json" `
        --far 0.01 0.001 0.0001 0.00001 0.000001
} elseif ($Checkpoint -ne "" -and $PairsCSV -ne "") {
    Write-Host "Running benchmark with model checkpoint: $Checkpoint" -ForegroundColor Yellow
    python -m evaluation.benchmark_protocol_80m `
        --checkpoint $Checkpoint `
        --pairs-csv $PairsCSV `
        --output-dir $OutputDir `
        --config $Config `
        --far 0.01 0.001 0.0001 0.00001 0.000001
} else {
    Write-Error "Provide either -ScoresCSV or both -Checkpoint and -PairsCSV."
    Write-Host ""
    Write-Host "Examples:"
    Write-Host "  .\scripts\evaluate_80m.ps1 -ScoresCSV artifacts\scores.csv"
    Write-Host "  .\scripts\evaluate_80m.ps1 -Checkpoint outputs\checkpoints\best.pt -PairsCSV manifests\val_pairs.csv"
    exit 1
}

if ($LASTEXITCODE -ne 0) {
    Write-Error "Evaluation failed (exit code $LASTEXITCODE)."
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "=== Evaluation complete ===" -ForegroundColor Green
Write-Host "Report: $OutputDir\verification_report.json"
Write-Host ""
Write-Host "NOTE: Results are internal benchmarks only."
Write-Host "No accuracy claims are made as NIST-equivalent unless officially evaluated."
