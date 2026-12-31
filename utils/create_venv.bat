@echo off
rem Creates .venv, or replaces an old one (needed after renaming the project folder).
cd /d "%~dp0.."
python -c "import sys; sys.exit(sys.version_info < (3, 14))" || (echo Python 3.14 or newer is needed on the PATH. & goto end)
python -m venv --clear .venv || goto end
.venv\Scripts\python -m pip install -r requirements.txt
:end
pause
