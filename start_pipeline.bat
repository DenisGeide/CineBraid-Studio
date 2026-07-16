@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist "pipeline_config.json" (
    copy /Y "pipeline_config.example.json" "pipeline_config.json" >nul
    echo Created pipeline_config.json from the public template.
)

if not exist "config.json" (
    copy /Y "config.example.json" "config.json" >nul
    echo Created config.json from the public template.
)

if not exist ".venv\Scripts\python.exe" (
    py -m venv .venv
    if errorlevel 1 (
        echo Python 3.11 or newer is required.
        exit /b 1
    )
)

".venv\Scripts\python.exe" -c "import playwright, fastapi, uvicorn, PIL, numpy, httpx, imageio_ffmpeg, faster_whisper" >nul 2>&1
if errorlevel 1 (
    echo Installing CineBraid Studio components...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 exit /b 1
)

:serve
".venv\Scripts\python.exe" -m pipeline.cli serve
set "CINEBRAID_EXIT=%ERRORLEVEL%"

if "%CINEBRAID_EXIT%"=="0" exit /b 0

echo CineBraid Studio stopped with error %CINEBRAID_EXIT%.
echo Restarting in 5 seconds; the saved queue will resume automatically.
timeout /t 5 /nobreak >nul
goto serve
