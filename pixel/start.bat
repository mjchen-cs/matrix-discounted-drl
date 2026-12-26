@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto check
set "PY=python"
:check
"%PY%" check_env.py
if not errorlevel 1 goto run
if exist "%~dp0.venv\Scripts\python.exe" goto install
echo.
echo A private environment will be created in this folder (.venv).
echo PyTorch with CUDA 12.8 will be downloaded, about 3 GB. Your other Python environments are not changed.
echo Press any key to continue, or close this window to cancel.
pause >nul
python -m venv .venv
if errorlevel 1 goto nopython
:install
set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" -m pip install numpy scipy
if errorlevel 1 goto failed
"%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto failed
"%PY%" check_env.py
if errorlevel 1 goto failed
:run
"%PY%" pixel_maze.py --check
if errorlevel 1 goto failed
"%PY%" pixel_maze.py
if errorlevel 1 goto failed
echo.
echo Finished. The results are in results.jsonl and summary.txt.
pause
exit /b 0
:nopython
echo.
echo Python was not found. Install Python 3.12 (64-bit) from python.org, tick "Add python.exe to PATH", then start this file again.
pause
exit /b 1
:failed
echo.
echo Stopped with an error. Finished runs are kept. Start this file again to continue.
pause
exit /b 1
