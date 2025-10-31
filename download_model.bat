@echo off
REM Batch script to download the VideoLLaMA3 model
cd /d "%~dp0"
call .venv311\Scripts\activate.bat
python download_model.py
pause

