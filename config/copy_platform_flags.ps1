<#
.SYNOPSIS
    Installs config/platform.local.txt into the Arduino ESP32 hardware core directory.

.DESCRIPTION
    Copies platform.local.txt (located next to this script) into the latest
    installed Arduino esp32/<version> core directory under
    $env:LOCALAPPDATA\Arduino15\packages\esp32\hardware\esp32, or into a
    caller-specified -TargetHardwareDir. Safe to re-run (idempotent) and
    supports -WhatIf / -Confirm.

.PARAMETER TargetHardwareDir
    Optional path to either:
      - The parent Arduino ESP32 hardware directory containing <version> folders
        (e.g. %LOCALAPPDATA%\Arduino15\packages\esp32\hardware\esp32), or
      - A specific esp32/<version> core directory containing platform.txt.

.EXAMPLE
    .\config\copy_platform_flags.ps1

.EXAMPLE
    .\config\copy_platform_flags.ps1 -WhatIf

.EXAMPLE
    .\config\copy_platform_flags.ps1 -TargetHardwareDir "C:\Users\me\AppData\Local\Arduino15\packages\esp32\hardware\esp32\3.3.10"
#>
[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = 'Low')]
param(
    [Parameter(Position = 0)]
    [string]$TargetHardwareDir
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function ConvertTo-VersionSortKey {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name
    )

    if ($Name -match '^(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:\.(\d+))?(?:-(.+))?$') {
        $major    = [int]$Matches[1]
        $minor    = if ($Matches.ContainsKey(2)) { [int]$Matches[2] } else { 0 }
        $patch    = if ($Matches.ContainsKey(3)) { [int]$Matches[3] } else { 0 }
        $revision = if ($Matches.ContainsKey(4)) { [int]$Matches[4] } else { 0 }
        # Rank stable releases ahead of prereleases with the same numeric version.
        $isStable = if ($Matches.ContainsKey(5)) { 0 } else { 1 }
        $preTag   = if ($Matches.ContainsKey(5)) { $Matches[5] } else { '' }

        return [pscustomobject]@{
            HasVersion = 1
            Version    = [version]::new($major, $minor, $patch, $revision)
            IsStable   = $isStable
            PreTag     = $preTag
            RawName    = $Name
        }
    }

    return [pscustomobject]@{
        HasVersion = 0
        Version    = [version]::new(0, 0, 0, 0)
        IsStable   = 0
        PreTag     = ''
        RawName    = $Name
    }
}

function Resolve-Esp32CoreDirectory {
    param(
        [string]$HardwareDir
    )

    if ([string]::IsNullOrWhiteSpace($HardwareDir)) {
        if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
            throw "LOCALAPPDATA environment variable is not set. Provide -TargetHardwareDir explicitly."
        }
        $HardwareDir = Join-Path $env:LOCALAPPDATA 'Arduino15\packages\esp32\hardware\esp32'
    }

    if (-not (Test-Path -LiteralPath $HardwareDir -PathType Container)) {
        throw "Arduino ESP32 hardware directory not found: '$HardwareDir'. Install the ESP32 board package in Arduino IDE or pass -TargetHardwareDir."
    }

    $resolvedDir = (Resolve-Path -LiteralPath $HardwareDir).ProviderPath

    # If the caller pointed directly at an esp32/<version> core folder, use it.
    $directPlatformTxt = Join-Path $resolvedDir 'platform.txt'
    if (Test-Path -LiteralPath $directPlatformTxt -PathType Leaf) {
        return $resolvedDir
    }

    # Otherwise, select the highest installed <version> subdirectory containing platform.txt.
    $versionDirs = @(
        Get-ChildItem -LiteralPath $resolvedDir -Directory |
            Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'platform.txt') -PathType Leaf }
    )

    if ($versionDirs.Count -eq 0) {
        throw "No valid Arduino esp32/<version> core directory (containing platform.txt) was found under '$resolvedDir'."
    }

    $latestCoreDir = $versionDirs |
        Sort-Object -Property @(
            @{ Expression = { (ConvertTo-VersionSortKey -Name $_.Name).HasVersion }; Descending = $true }
            @{ Expression = { (ConvertTo-VersionSortKey -Name $_.Name).Version };    Descending = $true }
            @{ Expression = { (ConvertTo-VersionSortKey -Name $_.Name).IsStable };   Descending = $true }
            @{ Expression = { (ConvertTo-VersionSortKey -Name $_.Name).PreTag };     Descending = $true }
            @{ Expression = { $_.Name };                                              Descending = $true }
        ) |
        Select-Object -First 1

    return $latestCoreDir.FullName
}

# 1. Validate source platform.local.txt relative to this script.
$sourceFile = Join-Path $PSScriptRoot 'platform.local.txt'
if (-not (Test-Path -LiteralPath $sourceFile -PathType Leaf)) {
    throw "Source file not found: '$sourceFile'. Ensure 'platform.local.txt' exists next to this script."
}
$sourceFile = (Resolve-Path -LiteralPath $sourceFile).ProviderPath

# 2. Locate the destination esp32/<version> hardware core directory.
$destinationDir = Resolve-Esp32CoreDirectory -HardwareDir $TargetHardwareDir
$destinationFile = Join-Path $destinationDir 'platform.local.txt'

if ([string]::Equals($sourceFile, $destinationFile, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Source and destination paths are identical: '$sourceFile'."
}

# 3. Copy with safe overwrite and -WhatIf support.
if ($PSCmdlet.ShouldProcess($destinationFile, "Copy '$sourceFile' (overwrite if present)")) {
    Copy-Item -LiteralPath $sourceFile -Destination $destinationFile -Force
    Write-Output "Copied platform.local.txt successfully."
    Write-Output "  Source     : $sourceFile"
    Write-Output "  Destination: $destinationFile"
}
