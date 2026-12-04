@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"

set OLLAMA_VULKAN=1
set OLLAMA_LLM_LIBRARY=vulkan
set OLLAMA_FLASH_ATTENTION=1

powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 http://127.0.0.1:11434/api/version | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
    if exist "%OLLAMA_EXE%" (
        start "" /b "%OLLAMA_EXE%" serve >nul 2>&1
        timeout /t 2 /nobreak >nul
    )
)

if exist "%VENV_PY%" (
    "%VENV_PY%" desktop_app.py %*
) else (
    python desktop_app.py %*
)
if errorlevel 1 pause
