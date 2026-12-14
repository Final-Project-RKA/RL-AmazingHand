#!/bin/bash
# Stepwise sim-to-real ablation (A1..C2 with ARS, D1 with PPO), all launched in parallel on one GPU,
# then scored with evaluate_sim2real.py. Logs in /marimo/work/logs.
cd /marimo/RL-AmazingHand/src
export XLA_PYTHON_CLIENT_PREALLOCATE=false
L=/marimo/work/logs
ARS="python ars.py --steps 15e6 --evals 15 --progress-cap 1.0"
A2="--action-scale 0.9 --w-action-rate 0.1 --w-torque 0.05 --w-clearance 0.5 --w-drag 0.5"
B1="$A2 --clock 2.0"
C1="$B1 --slew 0.15 0.23 --delay 1 3"
C2="$C1 --backlash 0.07 0.20 --mass 0.31 0.42 --kp 2.0 6.0 --jpos-noise 0.04 --imu-noise 0.02"
$ARS --action-scale 0.9 --w-action-rate 0.5 --w-torque 0.15 --name abl_A1 > $L/abl_A1.log 2>&1 &
$ARS $A2 --name abl_A2 > $L/abl_A2.log 2>&1 &
$ARS $B1 --name abl_B1 > $L/abl_B1.log 2>&1 &
$ARS $C1 --name abl_C1 > $L/abl_C1.log 2>&1 &
$ARS $C2 --name abl_C2 > $L/abl_C2.log 2>&1 &
python ppo.py --steps 30e6 --evals 20 --progress-cap 1.0 $C2 --name abl_D1 > $L/abl_D1.log 2>&1 &
wait
python evaluate_sim2real.py cpg ars_gentle abl_A1 abl_A2 abl_B1 abl_C1 abl_C2 abl_D1 > $L/eval.log 2>&1
echo done > $L/ALL_DONE
