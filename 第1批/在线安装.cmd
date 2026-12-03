@echo off
setlocal
cd /d "%~dp0"
py -3.12 -c "import sys; assert sys.maxsize > 2**32" >nul 2>nul
if errorlevel 1 (
  python -B install_windows.py
) else (
  py -3.12 -B install_windows.py
)
if errorlevel 1 (
  echo Installation failed. See install_logs. Keep the original logs.
  pause
  exit /b 1
)
echo Installation completed. Run the workbench launcher.
pause
