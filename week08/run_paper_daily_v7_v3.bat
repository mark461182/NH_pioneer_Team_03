@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ===== %date% %time% ===== >> paper_log_v7.txt
python paper_trader_v7_v3.py --execute >> paper_log_v7.txt 2>&1
