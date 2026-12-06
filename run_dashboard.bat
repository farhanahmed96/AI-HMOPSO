@echo off
REM Starts the results dashboard WITHOUT loading dashboard\vite.config.js
REM (that file is flagged by Windows Defender as Trojan:NPM/HiddenSpawn).
REM Do NOT use "npm run dev" / "npm run build" - they load that file.

set "PATH=C:\Program Files\nodejs;%PATH%"
cd /d "%~dp0dashboard"

if not exist node_modules\vite (
  echo Dashboard packages missing. Run "npm ci" in the dashboard folder first.
  pause
  exit /b 1
)

echo Starting dashboard... your browser will open automatically.
echo Keep this window open. Press Ctrl+C to stop.
node serve.mjs
pause
