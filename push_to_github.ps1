# PowerShell script to push to GitHub
# Usage: .\push_to_github.ps1 <repository-url>
# Example: .\push_to_github.ps1 https://github.com/username/repo-name.git

param(
    [Parameter(Mandatory=$true)]
    [string]$RepositoryUrl
)

$ErrorActionPreference = 'Stop'
$git = 'C:\Program Files\Git\bin\git.exe'

Write-Host "Setting up remote repository..."
& $git remote remove origin 2>$null
& $git remote add origin $RepositoryUrl

Write-Host "Renaming branch to 'main'..."
& $git branch -M main

Write-Host "Pushing to GitHub..."
& $git push -u origin main

if ($LASTEXITCODE -eq 0) {
    Write-Host "Successfully pushed to GitHub!" -ForegroundColor Green
    Write-Host "Repository: $RepositoryUrl" -ForegroundColor Green
} else {
    Write-Host "Push failed. You may need to authenticate." -ForegroundColor Red
    Write-Host "Try: git push -u origin main" -ForegroundColor Yellow
}

