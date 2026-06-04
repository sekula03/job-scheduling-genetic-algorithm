@echo off
cd /d "%~dp0"
gcc -O2 -Wall -Wextra -std=c99 -o genalg.exe genalg.c && genalg.exe %* | python plot_results.py
