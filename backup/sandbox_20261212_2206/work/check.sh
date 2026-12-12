#!/bin/bash
cd /marimo/RL-AmazingHand/src
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python /marimo/work/regress.py > /marimo/work/logs/regress.log 2>&1
python evaluate_sim2real.py cpg ars_gentle --out sim2real_check.json > /marimo/work/logs/check.log 2>&1
echo END >> /marimo/work/logs/check.log
