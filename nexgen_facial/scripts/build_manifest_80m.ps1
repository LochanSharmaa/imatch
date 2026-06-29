# NexGen Facial Engine — Build Manifest (Windows PowerShell)
# Usage: .\scripts\build_manifest_80m.ps1 -DatasetRoot "D:\faces" -MetadataCSV "D:\meta.csv"

param(
    [Parameter(Mandatory=$true)]
    [string]$DatasetRoot,

    [Parameter(Mandatory=$true)]
    [string]$MetadataCSV,

    [string]$OutputDir = "manifests",

    [int]$MinImages = 2,

    [int]$MaxImages = 5000,

    [switch]$RequireConsent = $true,

    [int]$NumWorkers = 4
)

# Check Python is available
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python is not found in PATH. Install Python 3.10+ and try again."
    exit 1
}

Write-Host "=== NexGen Facial Engine — Manifest Builder ===" -ForegroundColor Cyan
Write-Host "Dataset Root : $DatasetRoot"
Write-Host "Metadata CSV : $MetadataCSV"
Write-Host "Output Dir   : $OutputDir"
Write-Host "Min Images   : $MinImages"
Write-Host "Max Images   : $MaxImages"
Write-Host "Require Consent: $RequireConsent"
Write-Host ""

$consentFlag = ""
if ($RequireConsent) { $consentFlag = "--require-consent" }

python -m data.manifest_builder_80m `
    --dataset-root "$DatasetRoot" `
    --metadata-csv "$MetadataCSV" `
    --output-dir "$OutputDir" `
    --min-images-per-identity $MinImages `
    --max-images-per-identity $MaxImages `
    --num-workers $NumWorkers `
    $consentFlag

if ($LASTEXITCODE -ne 0) {
    Write-Error "Manifest build failed (exit code $LASTEXITCODE). Check logs above."
    exit $LASTEXITCODE
}

Write-Host "" 
Write-Host "=== Manifest build complete ===" -ForegroundColor Green
Write-Host "Check: $OutputDir\train_80m.csv"
Write-Host "Check: $OutputDir\val_80m.csv"
Write-Host "Check: $OutputDir\test_80m.csv"
Write-Host "Check: $OutputDir\rejected_80m.csv"
Write-Host "Check: $OutputDir\dataset_stats.json"
