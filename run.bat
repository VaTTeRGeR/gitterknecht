@echo off
rem Starts the GUI. Drop a scan or project folder on this file to open it.
rem pythonw has no console: to see errors, run ".venv\Scripts\python -m gitterknecht".
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe call utils\create_venv.bat
start "" .venv\Scripts\pythonw -m gitterknecht %*
