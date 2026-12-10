@echo off
cd /d "%~dp0"
schtasks /create /f /tn "pioneer_iv_close" /tr "\"%~dp0run_collect_close.bat\"" /sc weekly /d TUE,WED,THU,FRI,SAT /st 05:45
schtasks /create /f /tn "pioneer_iv_open" /tr "\"%~dp0run_collect_open.bat\"" /sc weekly /d MON,TUE,WED,THU,FRI /st 23:45
echo Registered (US winter time).
pause
