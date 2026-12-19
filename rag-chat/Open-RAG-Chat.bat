@echo off
setlocal
cd /d "%~dp0"

where code >nul 2>nul
if %errorlevel%==0 (
  start "" code "%~dp0."
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv .venv
  echo Installing requirements...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

if not exist ".env" if exist ".env.example" copy ".env.example" ".env" >nul

start "RAG Chatbot Server" /min ".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
ping -n 4 127.0.0.1 >nul
start "" http://127.0.0.1:8000
endlocal
