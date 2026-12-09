@echo off
REM Usage: run.bat test ^| try ^| tune ^| python ^<script^>
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
