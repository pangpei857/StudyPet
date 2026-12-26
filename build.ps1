param([switch]$Release, [switch]$BetaPortable)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$petPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $petPython)) { throw 'Create .venv and install requirements-dev.txt first.' }
$dist = if ($BetaPortable) { 'release/v2.0' } else { 'dist-current' }
$work = if ($BetaPortable) { 'tmp/momo-v2-pyinstaller' } else { 'build-current' }
if ($Release -and $BetaPortable) { throw 'Choose Release or BetaPortable.' }
& $petPython -m PyInstaller --noconfirm --distpath $dist --workpath $work Momo.spec
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed.' }
Write-Output "Ready: $dist/Momo/Momo.exe."
if ($BetaPortable) {
    Copy-Item -LiteralPath 'docs/公测上手与隐私说明.md' -Destination "$dist/Momo"
    # zipfile sets the UTF-8 filename flag for the Chinese quick-start guide.
    & $petPython -m zipfile -c "$dist/MomoStudyPet-v2.0-Portable-win64.zip" "$dist/Momo"
    if ($LASTEXITCODE -ne 0) { throw 'Portable ZIP creation failed.' }
}
if ($Release) {
    $compiler = @((Get-Command ISCC.exe -ErrorAction SilentlyContinue).Source,
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") |
        Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
    if (-not $compiler) { throw 'Install Inno Setup 6.5+ to compile installer.iss.' }
    New-Item -ItemType Directory -Path release -Force | Out-Null
    & $compiler installer.iss
    if ($LASTEXITCODE -ne 0) { throw 'Installer compilation failed.' }
    & tar.exe -acf release/MomoStudyPet-Portable-win64.zip -C dist-current Momo
    if ($LASTEXITCODE -ne 0) { throw 'Portable ZIP creation failed.' }
}
