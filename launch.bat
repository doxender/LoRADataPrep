@echo off
REM LoRA Data Prep launcher
REM Double-click this file to open the GUI.

cd /d "%~dp0"
python lora_data_prep.py
if errorlevel 1 (
    echo.
    echo LoRA Data Prep exited with an error.
    pause
)
