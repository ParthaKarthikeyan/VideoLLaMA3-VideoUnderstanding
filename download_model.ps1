# PowerShell script to download the VideoLLaMA3 model
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir
& "$scriptDir\.venv311\Scripts\python.exe" download_model.py

