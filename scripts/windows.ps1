#Requires -Version 5.1
<#
.SYNOPSIS
Build and verify a local Windows x64 VirtLab folder in a clean environment.
.DESCRIPTION
Run in an x64 Developer PowerShell with MSVC C++20, uv and x64 Python 3.12.
The default build contains the CPU optimizer and probes the active OpenGL driver.
For PyTorch updates, pass an explicit device and the corresponding PyTorch
wheel or HTTPS wheel index. No system packages or existing venv are modified.
.EXAMPLE
.\scripts\windows.ps1
.EXAMPLE
.\scripts\windows.ps1 -Device cuda:0 -TorchIndex $env:TORCH_WHEEL_INDEX
.EXAMPLE
.\scripts\windows.ps1 -Device xpu:0 -TorchWheel $env:TORCH_WHEEL -Compact
#>
[CmdletBinding()]
param(
    [ValidatePattern('^(cpu|torch:cpu|(cuda|rocm|xpu):(0|[1-9][0-9]{0,2}))$')]
    [string] $Device = 'cpu',
    [string] $TorchIndex,
    [string] $TorchWheel,
    [switch] $Compact
)

Set-StrictMode -Version 3.0
$ErrorActionPreference = 'Stop'

function Invoke-VirtLabTool {
    param([string] $FilePath, [string[]] $Arguments)
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FilePath $($Arguments[0]) failed with exit code $LASTEXITCODE."
    }
}

if ($env:OS -ne 'Windows_NT' -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
    throw 'Use a 64-bit Windows x64 Developer PowerShell.'
}
if ($env:VSCMD_ARG_TGT_ARCH -and $env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
    throw 'Select the x64 MSVC target before running this script.'
}
$Device = $Device.ToLowerInvariant()
$includeTorch = $Device -ne 'cpu'
if (($includeTorch -ne [bool]($TorchIndex -or $TorchWheel)) -or ($TorchIndex -and $TorchWheel)) {
    throw 'For a PyTorch build supply -Device and exactly one of -TorchWheel or -TorchIndex.'
}
if ($TorchIndex -and $TorchIndex -notmatch '^https://\S+$') {
    throw 'Use an HTTPS PyTorch wheel index.'
}
if ($TorchWheel) {
    $wheel = Get-Item -LiteralPath $TorchWheel
    if ($wheel.PSIsContainer -or $wheel.Name -notlike 'torch-*-win_amd64.whl') {
        throw 'Choose a Windows x64 torch wheel compatible with CPython 3.12.'
    }
    $TorchWheel = $wheel.FullName
}
# Follow PATH order even when multiple installations are visible.
$uv = (Get-Command -Name uv.exe -CommandType Application)[0].Path
$compiler = (Get-Command -Name cl.exe -CommandType Application)[0].Path
$root = Split-Path -Parent $PSScriptRoot
$id = [Guid]::NewGuid().ToString('N').Substring(0, 12)
$target = Join-Path $root "dist\VirtLab-Windows-x64-$id"
$out = Join-Path $root "artifacts\windows-$id"
$stage = Join-Path ([IO.Path]::GetTempPath()) "vl-$id"
$source = Join-Path $stage 'src'
$venv = Join-Path $stage 'env'
$python = Join-Path $venv 'Scripts\python.exe'

# Stage a fresh source tree. package.py may replace its own build and dist
# contents. It should never see an earlier release or a user's editable sample.
$variables = @{
    UV_PROJECT_ENVIRONMENT = $venv
    VIRTUAL_ENV = $null
    PYTHONHOME = $null
    PYTHONPATH = $null
    PYTHONOPTIMIZE = $null
    PYTHONIOENCODING = 'utf-8'
    PYTHONNOUSERSITE = '1'
    PYTHONUTF8 = '1'
    CXX = $compiler
    QT_QPA_PLATFORM = 'offscreen'
}
$previous = @{}
foreach ($key in $variables.Keys) {
    $previous[$key] = [Environment]::GetEnvironmentVariable($key)
}
New-Item -ItemType Directory -Path $stage | Out-Null
try {
    foreach ($key in $variables.Keys) {
        [Environment]::SetEnvironmentVariable($key, $variables[$key])
    }
    New-Item -ItemType Directory -Path $source | Out-Null
    foreach ($name in 'native', 'virtlab', 'scripts', 'tests', 'pyproject.toml', 'uv.lock') {
        Copy-Item -LiteralPath (Join-Path $root $name) -Destination $source -Recurse
    }
    Push-Location -LiteralPath $source
    try {
        Invoke-VirtLabTool $uv @(
            'sync', '--locked', '--group', 'dev', '--no-install-project',
            '--python', '3.12', '--no-python-downloads'
        )
        Invoke-VirtLabTool $python @(
            '-c', "import sysconfig; assert sysconfig.get_platform() == 'win-amd64', 'Expected x64 Python'"
        )
        Invoke-VirtLabTool $python @('scripts\build_native.py')
        # Reject newline conversions in the checked-in assets before packaging.
        Invoke-VirtLabTool $python @('-m', 'pytest', '-q', 'tests\test_windows_portability.py')
        $package = @('scripts\package.py')
        if ($includeTorch) {
            $install = @('pip', 'install', '--python', $python, '--only-binary', ':all:')
            if ($TorchWheel) {
                $install += $TorchWheel
            } else {
                $spec = if ($TorchIndex.TrimEnd('/') -eq 'https://download.pytorch.org/whl/cu132') {
                    'torch==2.15.0+cu132'
                } else {
                    'torch'
                }
                $install += @('--index', $TorchIndex, $spec)
            }
            Invoke-VirtLabTool $uv $install
            Invoke-VirtLabTool $uv @('pip', 'check', '--python', $python)
            # Fail early if this driver/wheel pair cannot run the selected kernels.
            Invoke-VirtLabTool $python @(
                '-c', 'import sys; from virtlab.compute import select; print(select(sys.argv[1]))', $Device
            )
            $package += '--torch'
        }
        Invoke-VirtLabTool $python $package
        Invoke-VirtLabTool $python @(
            '-m', 'pytest', '-q', 'tests\test_compute.py', 'tests\test_graphics.py'
        )
        $verify = @(
            (Join-Path $PSScriptRoot 'check_portable.py'),
            '--app', (Join-Path $source 'dist\VirtLab'), '--out', $out, '--require-device', $Device
        )
        if ($Compact) {
            $verify += '--compact'
        }
        Write-Output "Verifying $Device build. Logs will be written to $out"
        Invoke-VirtLabTool $python $verify
        if ($includeTorch) {
            $check = if ($Device.StartsWith('cuda:')) {
                'scripts\check_cuda.py'
            } else {
                'scripts\check_accelerator.py'
            }
            Invoke-VirtLabTool $python @(
                $check, '--device', $Device, '--out', (Join-Path $out 'accelerator')
            )
            Invoke-VirtLabTool $python @(
                'scripts\check_pytorch.py', '--device', $Device, '--out', (Join-Path $out 'autograd')
            )
        }
        # Publish only a verified directory, including both executables and _internal.
        if (Test-Path -LiteralPath $target) {
            throw "Output already exists: $target"
        }
        [IO.Directory]::CreateDirectory((Split-Path -Parent $target)) | Out-Null
        Invoke-VirtLabTool $python @(
            '-c', 'import shutil,sys; shutil.move(sys.argv[1], sys.argv[2])', 'dist\VirtLab', $target
        )
    } finally {
        Pop-Location
    }
} finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key])
    }
    Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction Continue
}
Write-Output "App:    $target\VirtLab.exe"
Write-Output "CLI:    $target\VirtLab-CLI.exe"
Write-Output "Report: $out\distribution.json"
