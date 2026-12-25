@echo off
setlocal
title RohitAI VectorEngine
cd /d "%~dp0"
call "%~dp0run.bat"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" (
    echo.
    echo Startup failed. Read the message above or check README.md.
)
echo.
pause
exit /b %RESULT%
