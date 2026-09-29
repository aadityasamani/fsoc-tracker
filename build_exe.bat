@echo off
REM Builds a standalone Windows executable using PyInstaller.
call venv\Scripts\activate
pyinstaller --noconfirm FSOC_Tracker.spec
echo.
echo Build complete. Executable at dist\FSOC_Tracker.exe
