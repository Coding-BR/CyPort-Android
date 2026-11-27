@echo off
rem CyPort-Android build for Windows.
rem
rem Everything the build needs is checked first and downloaded when it is missing:
rem   Python 3.9+      (embeddable Python into .deps\python when none is installed)
rem   JDK 17+          (Eclipse Temurin 21 into .deps\ when none is found)
rem   Kotlin compiler  (kotlin-compiler into .deps\ when Android Studio's copy is not there)
rem   Android SDK      (platform-tools, build-tools 36.0.0, platform android-36, NDK r26d via Google's sdkmanager,
rem                     which asks you to accept the Android SDK licence)
rem See tools\toolchain.py for where each tool is looked for (JAVA_HOME, ANDROID_HOME, KOTLIN_HOME, ...).
rem
rem   build.bat                 build work\CyPort-Android.apk
rem   build.bat install         build, install it on the phone connected over USB (USB debugging on) and start it
rem   build.bat deps            only check / download the toolchain
rem   build.bat clean           rebuild every native object
rem   build.bat ludashi         also build work\CyPort-Android-ludashi.apk (same app under the package name of the
rem                             Ludashi benchmark, label "CyPort LD": some vendor firmwares lift performance limits
rem                             for known benchmark packages), install both and start that one
rem Further arguments go to tools\build_apk.py (e.g. --accept-licenses, --no-download); "nopause" skips the pause.
setlocal EnableExtensions
cd /d "%~dp0"

set "MODE=%~1"
if "%MODE%"=="" set "MODE=build"
set "PAUSE_AT_END=1"
set "EXTRA="
:collect_args
shift
if "%~1"=="" goto args_done
if /i "%~1"=="nopause" (set "PAUSE_AT_END=") else (set "EXTRA=%EXTRA% %1")
goto collect_args
:args_done

set "PY_VER=3.13.9"
set "PY_URL=https://www.python.org/ftp/python/%PY_VER%/python-%PY_VER%-embed-amd64.zip"
set "PY_SHA256=91D828C2DA3A029B41699E918674A0CB379C02CF20DAB9C501306885F837402A"

call :find_python
if not defined PY call :get_python
if not defined PY (
    echo Python 3.9 or newer is required and could not be downloaded. Install it from https://www.python.org/
    set "RC=1"
    goto finished
)

if /i "%MODE%"=="build"   set "ARGS="
if /i "%MODE%"=="install" set "ARGS=--install --launch main"
if /i "%MODE%"=="deps"    set "ARGS=--deps-only"
if /i "%MODE%"=="clean"   set "ARGS=--clean"
if /i "%MODE%"=="ludashi" set "ARGS=--ludashi --install --launch ludashi"
if not defined ARGS if /i not "%MODE%"=="build" (
    echo Unknown mode "%MODE%". Use: build, install, deps, clean or ludashi.
    set "RC=2"
    goto finished
)

%PY% tools\build_apk.py %ARGS% %EXTRA%
set "RC=%ERRORLEVEL%"

:finished
echo.
if "%RC%"=="0" (
    if /i "%MODE%"=="deps" (echo Toolchain ready.) else (echo Done: APK files are in work\)
) else (
    echo BUILD FAILED, exit code %RC%
)
if defined PAUSE_AT_END pause
exit /b %RC%

rem ---------------------------------------------------------------------------------------------------------------
:find_python
set "PY="
if exist ".deps\python\python.exe" (
    ".deps\python\python.exe" -c "import sys" >nul 2>nul && set "PY=.deps\python\python.exe" && goto :eof
)
where py >nul 2>nul && py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul && set "PY=py -3" && goto :eof
rem "python" may be the Microsoft Store alias that only opens the Store: it fails this check.
where python >nul 2>nul && python -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul && set "PY=python" && goto :eof
goto :eof

:get_python
echo Python 3.9+ was not found: downloading the embeddable Python %PY_VER% from python.org into .deps\python ...
powershell -NoProfile -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12;" ^
  "New-Item -ItemType Directory -Force '.deps' | Out-Null;" ^
  "$zip = '.deps\python-embed.zip';" ^
  "Invoke-WebRequest -UseBasicParsing -Uri '%PY_URL%' -OutFile $zip;" ^
  "$h = (Get-FileHash -Algorithm SHA256 $zip).Hash;" ^
  "if ($h -ne '%PY_SHA256%') { Remove-Item $zip; throw ('checksum mismatch: ' + $h) };" ^
  "if (Test-Path '.deps\python') { Remove-Item -Recurse -Force '.deps\python' };" ^
  "Expand-Archive -Force $zip '.deps\python';" ^
  "Remove-Item $zip"
if errorlevel 1 (
    echo Downloading Python failed.
    goto :eof
)
call :find_python
goto :eof
