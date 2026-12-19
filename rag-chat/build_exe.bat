@echo off
setlocal
cd /d "%~dp0"

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

%PY% -m pip install pyinstaller
if errorlevel 1 goto :error

%PY% -m PyInstaller --noconfirm --clean --onedir --name RAGChatServer ^
  --collect-all chromadb ^
  --collect-all kernels ^
  --add-data "static;static" ^
  --add-data "data;data" ^
  app.py
if errorlevel 1 goto :error

echo.
echo Build complete: dist\RAGChatServer\RAGChatServer.exe
goto :eof

:error
echo Build failed.
exit /b 1
