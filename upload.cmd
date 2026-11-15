@echo off
cd /d "%~dp0"
echo Uploading vision homework to GitHub...
echo If a GitHub sign-in window appears, sign in with tianjiayue079-cloud.
git -c http.proxy=http://127.0.0.1:7897 push -u origin main
if errorlevel 1 (
  echo Upload failed. Please send the error message to Codex.
) else (
  echo Upload complete: https://github.com/tianjiayue079-cloud/vision
)
pause
