<#
.SYNOPSIS
  Build modelstore release binaries into dist\ (Windows host).
.DESCRIPTION
  Usage: .\build.ps1 [native|windows-x86_64|linux-x86_64|linux-arm64|all] [-Help]
  No argument in an interactive session shows a menu; without a console it builds native.
  native / windows-x86_64 : cargo build --release (x86_64-pc-windows-msvc, needs MSVC Build Tools)
  linux-*                 : cargo zigbuild (needs zig and cargo-zigbuild)
  macOS targets cannot be built on Windows (Apple SDK).
  Nothing is installed automatically; the install command is printed.
#>
param(
    [Parameter(Position = 0)][string]$Choice = '',
    [switch]$Help
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Dist = Join-Path $Root 'dist'
$Valid = 'native', 'windows-x86_64', 'linux-x86_64', 'linux-arm64', 'all'

function Show-Usage {
    @"
Usage: .\build.ps1 [native|windows-x86_64|linux-x86_64|linux-arm64|all]
  native           this machine (x86_64-pc-windows-msvc, cargo build --release)
  windows-x86_64   same as native on an x86_64 Windows host
  linux-x86_64     x86_64-unknown-linux-musl via cargo zigbuild
  linux-arm64      aarch64-unknown-linux-musl via cargo zigbuild
  all              every target above
macOS targets need a Mac. Output goes to dist\. Honours CARGO_TARGET_DIR.
"@
}

if ($Help) { Show-Usage; exit 0 }
if ($Choice -ne '' -and $Valid -notcontains $Choice) {
    [Console]::Error.WriteLine("error: unknown argument '$Choice'")
    Show-Usage; exit 2
}

function Test-Cmd($n) { [bool](Get-Command $n -ErrorAction SilentlyContinue) }

if ($Choice -eq '') {
    if ([Environment]::UserInteractive -and -not [Console]::IsInputRedirected) {
        Write-Host 'Build modelstore for which system?'
        Write-Host '  0) This machine (native)  [default]'
        Write-Host '  1) Windows x86_64         (x86_64-pc-windows-msvc)'
        Write-Host '  2) Linux x86_64           (x86_64-unknown-linux-musl, static)'
        Write-Host '  3) Linux ARM64            (aarch64-unknown-linux-musl, static)'
        Write-Host '  4) All of the above'
        Write-Host '  (macOS targets cannot be built on Windows)'
        $a = Read-Host 'Choice [0]'
        switch ($a) {
            ''  { $Choice = 'native' }
            '0' { $Choice = 'native' }
            '1' { $Choice = 'windows-x86_64' }
            '2' { $Choice = 'linux-x86_64' }
            '3' { $Choice = 'linux-arm64' }
            '4' { $Choice = 'all' }
            default { [Console]::Error.WriteLine("error: invalid choice '$a'"); exit 2 }
        }
    } else {
        Write-Host 'No terminal and no argument: building native'
        $Choice = 'native'
    }
}

# Prefer rustup's toolchain over any other cargo/rustc on PATH (this process only).
if (Test-Cmd 'rustup') {
    $rc = (& rustup which rustc 2>$null); $cg = (& rustup which cargo 2>$null)
    if ($rc -and $cg) { $env:RUSTC = $rc; $env:PATH = (Split-Path -Parent $cg) + ';' + $env:PATH }
}
if (-not (Test-Cmd 'cargo')) {
    [Console]::Error.WriteLine('error: cargo not found. Install Rust: https://rustup.rs (rustup-init.exe)')
    exit 1
}

$TargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $Root 'target' }

function Publish-Binary($src, $name) {
    if (-not (Test-Path $src)) { throw "build finished but $src does not exist" }
    New-Item -ItemType Directory -Force -Path $Dist | Out-Null
    $out = Join-Path $Dist $name
    Copy-Item -Force $src $out
    $mb = [math]::Round((Get-Item $out).Length / 1MB, 1)
    Write-Host "built $out ($mb MiB)"
}

function Build-Native {
    Write-Host '==> Building native release (x86_64-pc-windows-msvc)'
    if (-not (Test-Cmd 'link.exe')) {
        [Console]::Error.WriteLine('warning: link.exe (MSVC) not on PATH. If the build fails, install Visual Studio Build Tools with the "Desktop development with C++" workload: winget install Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"')
    }
    Push-Location $Root
    try { & cargo build --release; if ($LASTEXITCODE -ne 0) { throw 'cargo build failed' } } finally { Pop-Location }
    Publish-Binary (Join-Path $TargetDir 'release\modelstore.exe') 'modelstore-windows-x86_64.exe'
}

function Build-Zig($triple, $name) {
    Write-Host "==> Building $triple"
    if (-not (Test-Cmd 'zig')) { throw 'zig not found. Install: winget install zig.zig (or https://ziglang.org/download/)' }
    & cargo zigbuild --help *> $null
    if ($LASTEXITCODE -ne 0) { throw 'cargo-zigbuild not found. Install: cargo install --locked cargo-zigbuild' }
    $sysroot = (& rustc --print sysroot)
    if (-not (Test-Path (Join-Path $sysroot "lib\rustlib\$triple\lib"))) {
        throw "Rust target $triple missing. Install: rustup target add $triple"
    }
    Push-Location $Root
    try { & cargo zigbuild --release --target $triple; if ($LASTEXITCODE -ne 0) { throw "cargo zigbuild failed for $triple" } } finally { Pop-Location }
    Publish-Binary (Join-Path $TargetDir "$triple\release\modelstore") $name
}

$failed = @()
function Run-One($c) {
    try {
        switch ($c) {
            { $_ -in 'native', 'windows-x86_64' } { Build-Native }
            'linux-x86_64' { Build-Zig 'x86_64-unknown-linux-musl' 'modelstore-linux-x86_64' }
            'linux-arm64'  { Build-Zig 'aarch64-unknown-linux-musl' 'modelstore-linux-arm64' }
        }
        return $true
    } catch {
        [Console]::Error.WriteLine("error: $($_.Exception.Message)")
        return $false
    }
}

if ($Choice -eq 'all') {
    foreach ($c in 'windows-x86_64', 'linux-x86_64', 'linux-arm64') { if (-not (Run-One $c)) { $failed += $c } }
    if ($failed.Count -gt 0) { [Console]::Error.WriteLine("failed: $($failed -join ' ')"); exit 1 }
} else {
    if (-not (Run-One $Choice)) { exit 1 }
}
