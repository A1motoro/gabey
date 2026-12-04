# Train the merged ensemble on Windows. See docs/plan3_merged_ensemble_guide.md.
param(
    [Parameter(Mandatory = $true)][string]$WaymoTrain,
    [Parameter(Mandatory = $true)][string]$WaymoVal,
    [string]$LidarTrain = "",
    [string]$LidarVal = "",
    [string]$Out = "outputs/merged_ensemble",
    [switch]$UseGpuLauncher,
    [switch]$SkipClosedLoop
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not $LidarTrain) {
    $LidarTrain = Join-Path $Root "data\plan3_run4\run4_highd_sim_womd_train.npz"
}
if (-not $LidarVal) {
    $LidarVal = Join-Path $Root "data\plan3_run4\run4_highd_sim_womd_val.npz"
}

foreach ($path in @($WaymoTrain, $WaymoVal, $LidarTrain, $LidarVal)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Missing dataset file: $path"
    }
}

function Invoke-Py {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$PyArgs)
    if ($UseGpuLauncher) {
        & (Join-Path $Root "scripts\run_gpu_python.ps1") @PyArgs
    } else {
        & python @PyArgs
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Python exited with code $LASTEXITCODE"
    }
}

$RunDir = Join-Path $Out "run"
$Config = Join-Path $RunDir "training_config.json"
if (-not (Test-Path -LiteralPath $Config)) {
    Invoke-Py experiments\build_merged_dataset.py `
        --waymo-train $WaymoTrain `
        --waymo-val $WaymoVal `
        --lidar-train $LidarTrain `
        --lidar-val $LidarVal `
        --out (Join-Path $Out "data") `
        --seed 20261201
}

$TrainArgs = @(
    "experiments\train_deep_ensemble.py",
    "--train-npz", (Join-Path $Out "data\train.npz"),
    "--val-npz", (Join-Path $Out "data\val.npz"),
    "--members", "10",
    "--seed", "20261201",
    "--device", "cuda",
    "--out", $RunDir
)
if (Test-Path -LiteralPath $Config) {
    $TrainArgs += "--resume"
}
Invoke-Py @TrainArgs

$Weights = Join-Path $RunDir "deep_ensemble_h256.npz"
Invoke-Py experiments\eval_merged_open_loop.py `
    --weights $Weights `
    --waymo-val $WaymoVal `
    --lidar-val $LidarVal `
    --out (Join-Path $Out "open_loop.json")

if (-not $SkipClosedLoop) {
    Invoke-Py experiments\exp10_lidar_robust_nn.py `
        --ensemble-weights $Weights `
        --out-dir (Join-Path $Out "exp10")
}

Write-Host "MERGED_ENSEMBLE_DONE $Out"
