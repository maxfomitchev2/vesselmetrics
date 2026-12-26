@echo off
rem Measures one scanned vessel. Double-click this file to choose the scan, or drop an STL file on it.
setlocal
set "PY=python"
for %%A in ("%ProgramData%\Anaconda3" "%UserProfile%\anaconda3" "%UserProfile%\miniconda3") do if exist "%%~A\python.exe" if not defined CONDA set "CONDA=%%~A"
if defined CONDA set "PATH=%CONDA%;%CONDA%\Library\mingw-w64\bin;%CONDA%\Library\bin;%PATH%"
if defined CONDA set "PY=%CONDA%\python.exe"
rem The compiled parts are kept on this computer, so the program also starts quickly from a network drive.
if not defined NUMBA_CACHE_DIR set "NUMBA_CACHE_DIR=%LOCALAPPDATA%\vesselmetrics-cache"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
"%PY%" -c "import numpy,scipy,numba,matplotlib" 2>nul
if errorlevel 1 (
  echo Some Python packages are missing. Run this once, then start again:
  echo   "%PY%" -m pip install -r "%~dp0requirements.txt"
  pause
  exit /b 1
)
"%PY%" -m vesselmetrics %*
if errorlevel 1 pause
