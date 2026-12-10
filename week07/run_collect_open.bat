@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
python collect_0dte_iv_v4.py --mode open --env paper >> iv_log.txt 2>&1
