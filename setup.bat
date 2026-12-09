@echo off
REM Double-click me (or run .\setup.bat in a terminal) to set everything up.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
echo.
pause
