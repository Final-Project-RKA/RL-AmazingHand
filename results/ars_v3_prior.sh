#!/bin/bash
# ARS on HandEnv v3 (Ryu's strict-env flags) on top of the CPG gait Ryu's round 2 uses.
set -e
P=/home/irzam/dev/college/ml/fp/.venv/bin/python
F=(--steps 15e6 --evals 15 --progress-cap 1.0 --w-action-rate 0.1 --w-drag 0.5
   --delay 1 3 --slew 0.15 0.23 --backlash 0.14 0.31 --mass 0.31 0.42 --kp 2.0 6.0
   --jpos-noise 0.04 --imu-noise 0.03 --settle-steps 10 --friction 0.5 1.2 --com-shift 0.004
   --w-pitch 2.0 --force 0.6 1.0 --sensor-shaft --w-posture 0.8 --clock 2.0 --action-scale 0.55
   --cpg-prior '{"pattern": "pairs", "freq": 2.0, "stroke": 0.2, "duty": 0.75, "side": [0.0, 0.0], "bias": -0.1}')
for s in 0 1; do $P ars.py "${F[@]}" --seed $s --name ars_v3_prior_s$s; done
