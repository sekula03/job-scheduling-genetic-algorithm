#!/bin/sh
cd "$(dirname "$0")"
cc -O2 -Wall -Wextra -std=c99 -o genalg genalg.c && ./genalg "$@" | python3 plot_results.py
