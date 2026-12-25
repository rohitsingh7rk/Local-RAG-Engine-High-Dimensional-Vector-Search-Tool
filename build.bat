@echo off
setlocal
cd /d "%~dp0"
if exist "C:\msys64\ucrt64\bin\g++.exe" set "PATH=C:\msys64\ucrt64\bin;%PATH%"
where g++ >nul 2>&1
if errorlevel 1 (
    echo C++ compiler not found. Install MSYS2 UCRT64 and its GCC package first.
    echo See the Windows steps in README.md or use the GitHub Actions build.
    exit /b 1
)
if not exist main.cpp (
    echo Source file main.cpp is missing. Extract the complete source ZIP first.
    exit /b 1
)
echo Building RohitAI VectorEngine. Please wait...
g++ -std=c++17 -O2 -Wall -Wextra -D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00 -static -pthread main.cpp -o db.build.exe -lws2_32 -lcrypt32
if errorlevel 1 (
    if exist db.build.exe del /q db.build.exe
    echo Build failed. Review the compiler output above.
    exit /b 1
)
move /Y db.build.exe db.exe >nul
if errorlevel 1 (
    echo Could not replace db.exe. Stop any running server and build again.
    exit /b 1
)
echo Build succeeded. Run START_ROHITAI.bat to start the application.
