[CmdletBinding()]
param(
    [string]$ProjectRoot,
    [string]$PythonExe,
    [string]$ShortcutDirectory = [Environment]::GetFolderPath("Programs"),
    [string]$ShortcutName = "MixArc.lnk"
)

$ErrorActionPreference = "Stop"
if (-not $ProjectRoot) {
    $ProjectRoot = if ($PSScriptRoot) { Join-Path $PSScriptRoot ".." } else { (Get-Location).Path }
}
$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path

if (-not $PythonExe) {
    if ($env:VIRTUAL_ENV) {
        $PythonExe = Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"
    } elseif (Test-Path (Join-Path $ProjectRoot ".venv\Scripts\python.exe")) {
        $PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    } else {
        $mixarc = Get-Command mixarc.exe -ErrorAction SilentlyContinue
        if ($mixarc) {
            $PythonExe = Join-Path (Split-Path $mixarc.Source) "..\python.exe"
        }
    }
}
if (-not $PythonExe -or -not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw "Pass -PythonExe with the path to the Python environment where MixArc is installed."
}
$PythonExe = (Resolve-Path -LiteralPath $PythonExe).Path
& $PythonExe -c "import fastapi, uvicorn"
if ($LASTEXITCODE -ne 0) {
    throw "Install MixArc's web dependencies in $PythonExe or pass -PythonExe with the path to an existing installation."
}

$compiler = Join-Path ([Runtime.InteropServices.RuntimeEnvironment]::GetRuntimeDirectory()) "csc.exe"
if (-not (Test-Path -LiteralPath $compiler)) {
    throw "Run this script with Windows PowerShell (powershell.exe)."
}

$launcherDirectory = Join-Path $ProjectRoot "build\MixArc"
$null = New-Item -ItemType Directory -Force -Path $launcherDirectory
$iconPath = Join-Path $launcherDirectory "MixArc.ico"
$launcherPath = Join-Path $launcherDirectory "MixArc.exe"

# Build a Windows icon from the same artwork used by the web app.
Add-Type -AssemblyName System.Drawing
$image = [Drawing.Image]::FromFile((Join-Path $ProjectRoot "web\public\icon-512.png"))
try {
    $bitmap = [Drawing.Bitmap]::new($image, 48, 48)
    try {
        $icon = [Drawing.Icon]::FromHandle($bitmap.GetHicon())
        $stream = [IO.File]::Create($iconPath)
        try {
            $icon.Save($stream)
        } finally {
            $stream.Dispose()
            $icon.Dispose()
        }
    } finally {
        $bitmap.Dispose()
    }
} finally {
    $image.Dispose()
}

& $compiler /nologo /target:winexe /reference:System.Windows.Forms.dll "/win32icon:$iconPath" "/out:$launcherPath" (Join-Path $ProjectRoot "tools\windows_launcher.cs")
if ($LASTEXITCODE -ne 0) {
    throw "Could not build the MixArc launcher. Close any running MixArc launcher and try again."
}
[IO.File]::WriteAllText((Join-Path $launcherDirectory "python-path.txt"), $PythonExe)
Write-Output "Launcher created at $launcherPath"

if ($ShortcutDirectory) {
    $shortcutPath = Join-Path $ShortcutDirectory $ShortcutName
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($shortcutPath)
    $shortcut.TargetPath = $launcherPath
    $shortcut.WorkingDirectory = $ProjectRoot
    $shortcut.Description = "Start MixArc"
    $shortcut.Save()
    Write-Output "Shortcut created at $shortcutPath"
}
