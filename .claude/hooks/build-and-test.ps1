# build-and-test.ps1 - Stop hook for building and running tests
# Runs on every Claude stop to ensure code compiles and tests pass

$ErrorActionPreference = "Continue"

# Setup VS environment (same pattern as build.ps1)
$vsPath = "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat"
if (Test-Path $vsPath) {
    cmd /c "`"$vsPath`" -arch=x64 && set" | ForEach-Object {
        if ($_ -match "^([^=]+)=(.*)$") {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}

# Set CUDA environment
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
$env:PATH = "$env:CUDA_PATH\bin;$env:LOCALAPPDATA\Microsoft\WinGet\Links;$env:PATH"

# Change to project directory
if ($env:CLAUDE_PROJECT_DIR) {
    Set-Location $env:CLAUDE_PROJECT_DIR
}

# Check if build directory exists
if (-not (Test-Path "build")) {
    # No build directory - run configure first
    $configOutput = & "C:\Program Files\CMake\bin\cmake.exe" -B build -S . -G "Ninja" -DCMAKE_BUILD_TYPE=Release 2>&1
    if ($LASTEXITCODE -ne 0) {
        $reason = "CMake configure failed. Run .\configure.ps1 first."
        $output = @{
            decision = "block"
            reason = $reason
        } | ConvertTo-Json -Compress
        Write-Output $output
        exit 0
    }
}

# Build the project
$buildOutput = & "C:\Program Files\CMake\bin\cmake.exe" --build build --config Release 2>&1
if ($LASTEXITCODE -ne 0) {
    # Extract the last few lines of build output for the error message
    $errorLines = ($buildOutput | Select-Object -Last 15) -join "`n"
    $reason = "Build failed:`n$errorLines"
    $output = @{
        decision = "block"
        reason = $reason
    } | ConvertTo-Json -Compress
    Write-Output $output
    exit 0
}

# Run tests
$testExe = ".\build\bin\cuda_crawl_tests.exe"
if (Test-Path $testExe) {
    $testOutput = & $testExe 2>&1
    if ($LASTEXITCODE -ne 0) {
        # Extract test failure information
        $errorLines = ($testOutput | Select-Object -Last 20) -join "`n"
        $reason = "Tests failed:`n$errorLines"
        $output = @{
            decision = "block"
            reason = $reason
        } | ConvertTo-Json -Compress
        Write-Output $output
        exit 0
    }
}

# Success - allow Claude to stop
exit 0
