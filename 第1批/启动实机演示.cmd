@echo off
setlocal
cd /d "%~dp0"
set "flpython=%SECUREFL_PYTHON%"
if defined flpython goto ready
if exist ".venv\Scripts\python.exe" set "flpython=.venv\Scripts\python.exe"
if defined flpython goto ready
if exist "python.local.txt" set /p "flpython="<"python.local.txt"
if defined flpython goto ready
set "flpython=python"
:ready
"%flpython%" -B check_and_start.py %1
set "flcode=%errorlevel%"
if "%flcode%"=="0" exit /b 0
echo Inspect the reported checks and confirm SECUREFL_PYTHON points to the project interpreter.
if "%~1"=="" pause
exit /b %flcode%
