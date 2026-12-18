param([Parameter(ValueFromRemainingArguments=$true)][string[]]$PythonArgs)
$ErrorActionPreference = 'Stop'
$localPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$workspacePython = Join-Path $PSScriptRoot '../../work/voice-env313/Scripts/python.exe'
$configuredPython = ''
$configFile = Join-Path $PSScriptRoot 'python.path'
if (Test-Path -LiteralPath $configFile) { $configuredPython = (Get-Content -LiteralPath $configFile -Encoding UTF8 -Raw).Trim() }
$pythonExe = if (Test-Path -LiteralPath $localPython) { $localPython } elseif ($configuredPython -and (Test-Path -LiteralPath $configuredPython)) { $configuredPython } elseif (Test-Path -LiteralPath $workspacePython) { $workspacePython } else { throw 'Python environment not found. Run setup.ps1 first, or set python.path to an existing project Python executable.' }
Set-Location $PSScriptRoot
if (-not $PythonArgs) { $PythonArgs = @('check_environment.py') }
& $pythonExe @PythonArgs
exit $LASTEXITCODE
