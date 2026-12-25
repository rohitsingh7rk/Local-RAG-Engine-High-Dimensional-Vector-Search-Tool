@echo off
setlocal
cd /d "%~dp0"
if exist "C:\msys64\ucrt64\bin\g++.exe" set "PATH=C:\msys64\ucrt64\bin;%PATH%"
if not exist index.html (
    echo index.html is missing. Extract the complete ZIP before running.
    exit /b 1
)
if not exist db.exe (
    call "%~dp0build.bat"
    if errorlevel 1 exit /b 1
)
echo Starting RohitAI VectorEngine...
echo Open the localhost address printed below in your browser.
echo Keep this window open. Press Ctrl+C to stop the server.
echo.
"%~dp0db.exe"
exit /b %errorlevel%
