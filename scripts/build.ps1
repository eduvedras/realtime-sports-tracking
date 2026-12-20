# Configure and build on Windows: .\scripts\build.ps1 [-Clean] [-Test]
# Loads the MSVC x64 environment (vcvars64) into this process, puts third_party on PATH, then runs the
# CMake preset with Ninja (bundled with Visual Studio).
param([switch]$Clean, [switch]$Test)
$ErrorActionPreference = "Stop"
$root = Resolve-Path "$PSScriptRoot\.."

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio with the C++ x64 tools not found" }
# Import the variables vcvars64.bat sets (PATH, INCLUDE, LIB, ...).
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($Matches[1])" $Matches[2] }
}
$ninja = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) { $env:PATH = "$ninja;$env:PATH" }

. "$PSScriptRoot\env.ps1"
Set-Location $root
if ($Clean -and (Test-Path out\build\windows)) { Remove-Item -Recurse -Force out\build\windows }
cmake --preset windows
if ($LASTEXITCODE) { exit $LASTEXITCODE }
cmake --build --preset windows-release
if ($LASTEXITCODE) { exit $LASTEXITCODE }
if ($Test) {
    & out\build\windows\rtt_tests.exe
    exit $LASTEXITCODE
}
