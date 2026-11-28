@echo off
title Paradigm Sprite Forge - setup
echo Setting up Paradigm Sprite Forge. This downloads about 3 GB and can take 10-20 minutes.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows\install.ps1" -AppDir "%~dp0."
echo.
pause
