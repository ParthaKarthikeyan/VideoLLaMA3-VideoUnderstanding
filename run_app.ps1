# PowerShell script to run the Streamlit app with the correct virtual environment
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir
& "$scriptDir\.venv311\Scripts\python.exe" -m streamlit run app.py

