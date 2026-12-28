$ErrorActionPreference = 'Stop'
$AppDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = $null

if ($env:LAUNCHPAD_PYTHON) {
    $Python = Get-Item -LiteralPath $env:LAUNCHPAD_PYTHON
} else {
    $Command = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($Command) { $Python = Get-Item -LiteralPath $Command.Source }
}

if (-not $Python) {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show(
        'Python 3 was not found. Install Python, add it to PATH, or set LAUNCHPAD_PYTHON to python.exe.',
        'Local Model Launchpad'
    ) | Out-Null
    exit 1
}

$HasConfig = (Test-Path -LiteralPath (Join-Path $AppDirectory 'config.json')) -or (Test-Path -LiteralPath (Join-Path $AppDirectory 'data\config.json'))
if (-not $HasConfig) {
    & $Python.FullName (Join-Path $AppDirectory 'setup.py')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$Pythonw = Join-Path $Python.DirectoryName 'pythonw.exe'
$AppScript = Join-Path $AppDirectory 'app.py'
$AppArgument = '"{0}"' -f $AppScript

# Launchpad's own .exe (made by ownexe.py), so Windows shows its name and icon. It is refreshed and tried at each start.
# If it can't run, or LAUNCHPAD_PLAIN_PYTHON is set, the shared pythonw.exe is used.
if (-not $env:LAUNCHPAD_PLAIN_PYTHON) {
    $OwnExe = Join-Path $AppDirectory '.launchpad\Scripts\Local Model Launchpad.exe'
    try {
        & $Python.FullName (Join-Path $AppDirectory 'ownexe.py') | Out-Null
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $OwnExe)) { $Pythonw = $OwnExe }
    } catch { }
}

if (Test-Path -LiteralPath $Pythonw) {
    Start-Process -FilePath $Pythonw -ArgumentList $AppArgument -WorkingDirectory $AppDirectory
} else {
    Start-Process -FilePath $Python.FullName -ArgumentList $AppArgument -WorkingDirectory $AppDirectory -WindowStyle Hidden
}
