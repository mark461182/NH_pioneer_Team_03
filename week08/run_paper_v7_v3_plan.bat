@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
python paper_trader_v7_v3.py > paper_v7_v3_plan.txt 2>&1
