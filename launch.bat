@echo off
REM LoRA Data Prep launcher
REM Launches the Tk GUI via pythonw.exe so no console window appears.
REM Suitable as a target for a Windows shortcut (.lnk) double-click.
REM
REM Python interpreter priority chain (first match wins):
REM   1. .venv\Scripts\pythonw.exe next to this script (standard Python convention)
REM   2. %LORADATAPREP_PYTHON% env var (explicit override — must be a pythonw.exe path
REM      or python.exe path; we substitute pythonw.exe automatically)
REM   3. %USERPROFILE%\Documents\ComfyUI\.venv\Scripts\pythonw.exe (ComfyUI venv at default location)
REM   4. Friendly error popup.

setlocal
cd /d "%~dp0"

set "PYW="

REM 1. local venv next to launch.bat
if exist ".venv\Scripts\pythonw.exe" set "PYW=.venv\Scripts\pythonw.exe"

REM 2. explicit env-var override (accept python.exe or pythonw.exe; map to pythonw.exe)
if not defined PYW if defined LORADATAPREP_PYTHON (
    set "PYW=%LORADATAPREP_PYTHON:python.exe=pythonw.exe%"
)

REM 3. ComfyUI venv at the default Windows install location
if not defined PYW if exist "%USERPROFILE%\Documents\ComfyUI\.venv\Scripts\pythonw.exe" (
    set "PYW=%USERPROFILE%\Documents\ComfyUI\.venv\Scripts\pythonw.exe"
)

if not defined PYW (
    REM Last-resort: surface error via a message box since pythonw has no console.
    powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.MessageBox]::Show('No Python with LoRADataPrep dependencies found. Looked for:`n`n  .venv\Scripts\pythonw.exe (next to launch.bat)`n  %%LORADATAPREP_PYTHON%% env var`n  %%USERPROFILE%%\Documents\ComfyUI\.venv\Scripts\pythonw.exe`n`nInstall ComfyUI to its default location, or set LORADATAPREP_PYTHON.', 'LoRADataPrep launch failed', 'OK', 'Error')"
    exit /b 1
)

start "" "%PYW%" lora_data_prep.py
endlocal
