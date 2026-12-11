<#
Synchronize the existing local project without discarding local work.
Run this script from PowerShell, for example:
  & .\scripts\Sync_Local_Project.ps1
The saved stash is kept for review and is not automatically reapplied.
#>
[CmdletBinding()]
param(
    [string]$ProjectPath = 'C:\Users\Sam\Documents\deep_learning\BDD100K_LowLight'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Invoke-CheckedGit {
    param([string[]]$GitArguments)
    & git @GitArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Git failed: git $($GitArguments -join ' ')"
    }
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw 'Git is not available in this PowerShell session.'
}
if (-not (Test-Path -LiteralPath $ProjectPath -PathType Container)) {
    throw "Project directory not found: $ProjectPath"
}

$previousLfsSetting = [Environment]::GetEnvironmentVariable('GIT_LFS_SKIP_SMUDGE', 'Process')
$savedStash = $null
Push-Location -LiteralPath $ProjectPath
try {
    $branch = (Invoke-CheckedGit -GitArguments @('branch', '--show-current') | Out-String).Trim()
    if ($branch -ne 'main') {
        throw "The current branch is '$branch'. Switch to the intended main branch before running this script."
    }
    $remote = (Invoke-CheckedGit -GitArguments @('remote', 'get-url', 'origin') | Out-String).Trim()
    if ($remote -notmatch '(^https://github\.com/|^git@github\.com:)MehdiSamanipour/Deep_Learning(\.git)?/?$') {
        throw 'origin does not identify the expected MehdiSamanipour/Deep_Learning repository.'
    }

    # Fetch does not modify the working files. Stop if local commits have diverged.
    Invoke-CheckedGit -GitArguments @('fetch', 'origin', 'main')
    & git merge-base --is-ancestor HEAD origin/main
    if ($LASTEXITCODE -ne 0) {
        throw 'Local main has commits that cannot be fast-forwarded. No files were replaced; reconcile those commits first.'
    }

    $changes = @(Invoke-CheckedGit -GitArguments @('status', '--porcelain', '--untracked-files=normal'))
    if ($changes.Count -gt 0) {
        $backupMessage = 'Before Group31 final sync ' + (Get-Date -Format 'yyyy-MM-dd_HHmmss')
        Invoke-CheckedGit -GitArguments @('stash', 'push', '--include-untracked', '-m', $backupMessage)
        $savedStash = (Invoke-CheckedGit -GitArguments @('rev-parse', 'refs/stash') | Out-String).Trim()
        Write-Host "Local tracked and untracked changes were saved in stash $savedStash."
    }

    # Existing raw data and environments are ignored by Git. Avoid downloading large checkpoints.
    $env:GIT_LFS_SKIP_SMUDGE = '1'
    Invoke-CheckedGit -GitArguments @('merge', '--ff-only', 'origin/main')
    Invoke-CheckedGit -GitArguments @('log', '-1', '--oneline')

    $auditOutput = Join-Path ([System.IO.Path]::GetTempPath()) 'Group31_submission_audit.json'
    if (Get-Command python -ErrorAction SilentlyContinue) {
        & python src/audit_submission.py --output $auditOutput
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3 src/audit_submission.py --output $auditOutput
    } else {
        throw 'Git synchronization succeeded, but Python is unavailable for the recorded-file audit.'
    }
    if ($LASTEXITCODE -ne 0) {
        throw 'Git synchronization succeeded, but the recorded-file audit reported an error.'
    }
    Write-Host "Recorded-file audit: $auditOutput"
    Write-Host 'The updated report is report/Group31_Deep_Learning.pdf.'
} finally {
    [Environment]::SetEnvironmentVariable('GIT_LFS_SKIP_SMUDGE', $previousLfsSetting, 'Process')
    if ($savedStash) {
        Write-Host "Your original changes remain in stash $savedStash."
        Write-Host "Review them with: git stash show --stat $savedStash"
        Write-Host "When appropriate, restore them with: git stash apply $savedStash"
    }
    Pop-Location
}
