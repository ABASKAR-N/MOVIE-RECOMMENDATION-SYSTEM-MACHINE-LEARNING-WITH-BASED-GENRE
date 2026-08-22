@echo off
echo ===========================================
echo   Movie App Setup (Virtual Environment)
echo ===========================================

echo 1. Creating Virtual Environment...
python -m venv venv

echo 2. Activating Virtual Environment...
call venv\Scripts\activate

echo 3. Installing Dependencies...
echo    (This may take a while depending on internet speed)
pip install -r requirements.txt
pip install pyaudio

echo.
echo ===========================================
echo   Setup Complete!
echo ===========================================
echo.
echo To run the app, type:
echo    venv\Scripts\activate
echo    streamlit run app.py
echo.
pause
