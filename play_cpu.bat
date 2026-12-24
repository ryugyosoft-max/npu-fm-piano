@echo off
cd /d "%~dp0"
if not exist cpu\core\target\release\pianocore.dll (
  pushd cpu\core
  cargo build --release --offline || (popd & pause & exit /b 1)
  popd
)
venv\Scripts\python.exe cpu\piano.py %*
