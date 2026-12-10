@echo off
cd /d "%~dp0"
rem v6 자동 실행은 끄고(삭제 아님, 되돌리려면 schtasks /change /tn pioneer_paper_v6 /enable), v7(v2: ZN 강제 롤오버)을 월~금 08:10 KST에 등록
schtasks /change /tn "pioneer_paper_v6" /disable
schtasks /create /f /tn "pioneer_paper_v7" /tr "\"%~dp0run_paper_daily_v7_v3.bat\"" /sc weekly /d MON,TUE,WED,THU,FRI /st 08:10
powershell -NoProfile -Command "$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries; Set-ScheduledTask -TaskName 'pioneer_paper_v7' -Settings $s | Out-Null; Get-ScheduledTask -TaskName 'pioneer_paper_v6','pioneer_paper_v7' | Select-Object TaskName, State | Format-Table -AutoSize | Out-String | Out-File -Encoding utf8 register_v7_result.txt; (Get-ScheduledTask -TaskName 'pioneer_paper_v7').Settings | Select-Object StartWhenAvailable, WakeToRun | Format-List | Out-String | Out-File -Append -Encoding utf8 register_v7_result.txt"
echo.
echo 결과: register_v7_result.txt
