# Use the installed base Python with project-local CUDA dependencies. Some Windows
# protected-folder configurations reject writes from a newly copied venv executable.
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$PythonArguments)

$taskRoot = Split-Path -Parent $PSScriptRoot
$taskVenv = Join-Path $taskRoot '.venv'
$taskConfig = Join-Path $taskVenv 'pyvenv.cfg'
if (-not (Test-Path -LiteralPath $taskConfig)) {
    throw 'Create .venv and install compatible CUDA PyTorch before using this launcher.'
}
$taskHomeLine = Get-Content -LiteralPath $taskConfig | Where-Object { $_ -match '^home\s*=' }
$taskPythonHome = ($taskHomeLine -split '=', 2)[1].Trim()
$taskBasePython = Join-Path $taskPythonHome 'python.exe'
$taskSitePackages = Join-Path $taskVenv 'Lib\site-packages'
$taskSource = Join-Path $taskRoot 'src'
$savedTaskPythonPath = $env:PYTHONPATH
$savedTaskUnbuffered = $env:PYTHONUNBUFFERED
try {
    $env:PYTHONPATH = "$taskSitePackages;$taskSource;$savedTaskPythonPath"
    $env:PYTHONUNBUFFERED = '1'
    & $taskBasePython @PythonArguments
    $taskExitCode = $LASTEXITCODE
}
finally {
    $env:PYTHONPATH = $savedTaskPythonPath
    $env:PYTHONUNBUFFERED = $savedTaskUnbuffered
}
exit $taskExitCode
