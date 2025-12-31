# lint-cuda.ps1 - PostToolUse hook for linting CUDA/C++ files after Edit/Write
# Runs clang-format to check code formatting

$ErrorActionPreference = "Continue"

# Read JSON input from stdin
$jsonInput = $Input | Out-String

# Parse the JSON to get the file path
try {
    $hookData = $jsonInput | ConvertFrom-Json
    $filePath = $hookData.tool_input.file_path
} catch {
    # If we can't parse the input, just exit successfully
    exit 0
}

# Skip if no file path
if (-not $filePath) {
    exit 0
}

# Only lint C++/CUDA source files
if ($filePath -notmatch '\.(cu|cuh|cpp|hpp|h)$') {
    exit 0
}

# Check if file exists
if (-not (Test-Path $filePath)) {
    exit 0
}

# Run clang-format dry-run to check formatting
$formatOutput = & clang-format --dry-run --Werror $filePath 2>&1

if ($LASTEXITCODE -ne 0) {
    # Format issues detected - provide feedback to Claude
    $reason = "File '$filePath' has formatting issues. Please run: clang-format -i `"$filePath`""
    $output = @{
        decision = "block"
        reason = $reason
    } | ConvertTo-Json -Compress
    Write-Output $output
    exit 0
}

# File is properly formatted
exit 0
