# Compatibility wrapper forwarding to scripts/install.ps1.
$ErrorActionPreference = "Stop"
if ($PSScriptRoot -and (Test-Path (Join-Path $PSScriptRoot "install.ps1"))) {
    & (Join-Path $PSScriptRoot "install.ps1") @args
} else {
    $Script = Invoke-RestMethod -Uri "https://raw.githubusercontent.com/kaushikharsh99/PruneQuest/main/scripts/install.ps1"
    & ([ScriptBlock]::Create($Script)) @args
}
