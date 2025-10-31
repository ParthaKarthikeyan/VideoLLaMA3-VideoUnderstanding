@echo off
REM Activate the virtual environment and run Streamlit
cd /d "%~dp0"
call .venv311\Scripts\activate.bat
streamlit run app.py
pause

