@echo off
rem Builds dist\Gitterknecht-(version)-windows-x64.zip, which runs without Python. Takes about 5 minutes.
cd /d "%~dp0.."
python utils\build.py && echo Done, the zip is in %CD%\dist
pause
