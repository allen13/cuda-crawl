$ErrorActionPreference = "Continue"

# Setup VS environment
$vsPath = "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat"
cmd /c "`"$vsPath`" -arch=x64 && set" | ForEach-Object {
    if ($_ -match "^([^=]+)=(.*)$") {
        [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
    }
}

# Set CUDA environment
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
$env:PATH = "$env:CUDA_PATH\bin;$env:LOCALAPPDATA\Microsoft\WinGet\Links;$env:PATH"

Write-Host "CUDA_PATH: $env:CUDA_PATH"
Write-Host "nvcc location: $(Get-Command nvcc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source)"
Write-Host "ninja location: $(Get-Command ninja -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source)"

# Run CMake with Ninja
Set-Location "C:\Users\user\projects\nvidia\cuda-crawl"
& "C:\Program Files\CMake\bin\cmake.exe" -B build -S . -G "Ninja" -DCMAKE_BUILD_TYPE=Release
