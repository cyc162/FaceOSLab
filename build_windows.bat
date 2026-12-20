@echo off
setlocal
cd /d "%~dp0"
where java >nul 2>nul
if errorlevel 1 (
  echo ERROR: Java not found. Install JDK 17 or 21 and set JAVA_HOME.
  pause
  exit /b 1
)
if "%ANDROID_HOME%"=="" if exist "%LOCALAPPDATA%\Android\Sdk" set ANDROID_HOME=%LOCALAPPDATA%\Android\Sdk
if "%ANDROID_SDK_ROOT%"=="" if not "%ANDROID_HOME%"=="" set ANDROID_SDK_ROOT=%ANDROID_HOME%
if "%ANDROID_HOME%"=="" (
  echo ERROR: Android SDK not found. Open Android Studio SDK Manager and install Android SDK Platform 35.
  pause
  exit /b 1
)
echo Building FaceOSLab Apple Edition...
call "%~dp0gradlew.bat" --no-daemon assembleDebug
if errorlevel 1 (
  echo BUILD FAILED. Check the error above and the Android Studio Build window.
  pause
  exit /b 1
)
echo.
echo BUILD SUCCESSFUL
echo APK: %CD%\app\build\outputs\apk\debug\app-debug.apk
pause
