@echo off
REM LoRA Data Prep launcher
REM Double-click this file to open the GUI.
REM
REM Python interpreter priority chain (first match wins):
REM   1. .venv\Scripts\python.exe next to this script (standard Python convention)
REM   2. %LORADATAPREP_PYTHON% env var (explicit override)
REM   3. %USERPROFILE%\Documents\ComfyUI\.venv\Scripts\python.exe (ComfyUI venv at default location)
REM   4. Friendly error.

setlocal
cd /d "%~dp0"

set "PY="

REM 1. local venv next to launch.bat
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

REM 2. explicit env-var override
if not defined PY if defined LORADATAPREP_PYTHON set "PY=%LORADATAPREP_PYTHON%"

REM 3. ComfyUI venv at the default Windows install location
if not defined PY if exist "%USERPROFILE%\Documents\ComfyUI\.venv\Scripts\python.exe" (
    set "PY=%USERPROFILE%\Documents\ComfyUI\.venv\Scripts\python.exe"
)

if not defined PY (
    echo ERROR: No Python with LoRADataPrep dependencies found. Tried:
    echo   .venv\Scripts\python.exe                              ^(next to launch.bat^)
    echo   %%LORADATAPREP_PYTHON%%                                ^(env var^)
    echo   %%USERPROFILE%%\Documents\ComfyUI\.venv\Scripts\python.exe
    echo.
    echo Pick one fix:
    echo   1. Create a local venv: python -m venv .venv
    echo      then activate and pip install -r requirements.txt
    echo   2. Set LORADATAPREP_PYTHON=path\to\python.exe (then re-run)
    echo   3. Install ComfyUI to its default location
    pause
    exit /b 1
)

"%PY%" lora_data_prep.py
if errorlevel 1 (
    echo.
    echo LoRA Data Prep exited with an error.
    pause
)
endlocal
