@echo off
setlocal EnableExtensions DisableDelayedExpansion
if /i "%~1"=="--check" goto check
if /i "%~1"=="--login" goto login
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -File "%~dp0Upload-to-GitHub.ps1"
set "result=%ERRORLEVEL%"
pause
exit /b %result%

:check
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -File "%~dp0Upload-to-GitHub.ps1" -Check
exit /b %ERRORLEVEL%

:login
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -File "%~dp0Upload-to-GitHub.ps1" -Login
set "result=%ERRORLEVEL%"
pause
exit /b %result%
