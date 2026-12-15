# Real-hand test plan: PPO v3 (2026-12-15)

What to run on the real hand after the `HandEnv v3` training, in which order, what to expect, and how to
read a failure. Every number comes from the simulator (`notebook/ppo_sim2real.ipynb`): 32 episodes of 20 s
per candidate, the same 32 episodes for every candidate. Two conditions matter for the real hand:

- **`proxy_v3`** is the real hand as measured and as `deploy_rl.py` sees it: 0.343 kg, 8–15° slack per
  servo, 40 ms delay, 0.18 rad per step servo speed, kp 3.0, friction 0.7, a 10-step hold at `HOME_CTRL`
  before the policy starts, the joint angle read at the servo shaft, and joint speed taken from the change
  in that reading (EMA, α = 0.4).
- **`proxy_hard`** is the worst measured end of every factor: 15–18° slack, 60 ms delay, the slowest
  servo (5.3 rad/s = 0.11 rad per step), kp 2.5, 70% torque, friction 0.5.

## Summary

- **No policy reaches 4 m in 20 s** in any simulated condition close to the real hand. Section 7 explains
  why: at the 2 Hz rhythm every v3 policy uses, 4 m needs 100 mm per step cycle. The best policy makes
  about 41 mm per cycle, and the longest step in any test is about 50 mm.
- **Best candidate: `results/ppo_v3/v3_speed_robust_best`.** It walks 1.61 m in `proxy_v3` and 1.06 m in
  `proxy_hard`, with no falls in either. In the same conditions, `ppo_v2_best` moves 0.06 m and 0.00 m.
- **Each v3 policy walks only inside a slack window about 6° wide** (section 5). With too little slack the
  fingers swing too far and the hand tips over. Don't tighten the linkage before testing.
- **`action_scale` moves that window** (section 6). With the right scale, `v3_speed_robust_best` walks
  1.7–1.8 m at any slack from 6° to 18° in simulation. A scale that is too large makes the hand fall; one that
  is too small only makes it slow. **Start at 0.45 and step up.** Ready-made files are in section 1.
- **Open-loop tables** (section 2) replay a policy's gait without sensors or a network. They separate an
  observation problem from a mechanical one.

## 1. Candidates, in test order

Ranking by worst-case score = min over proxy_v3 and proxy_hard of (distance − fall fraction), 32 episodes each.

| # | Candidate | File | Score [m] | proxy_v3 [m] | proxy_hard [m] | Falls % (v3/hard) | Start `action_scale` |
|---|---|---|---|---|---|---|---|
| 1 | open-loop table of robust s2 | `results/ppo_v3/v3_robust_s2_best_ol_table.npy` (see note) | 1.327 | 1.358 | 1.350 | 3/0 | 0.45 |
| 2 | `v3_speed_robust_best` (closed loop) | `results/ppo_v3/v3_speed_robust_best_params.pkl` | 1.058 | 1.613 | 1.058 | 0/0 | 0.45 (variants `_as045`, `_as050`) |
| 3 | `v3_robust_s2_best` (closed loop) | `results/ppo_v3/v3_robust_s2_best_params.pkl` | 0.803 | 1.149 | 0.803 | 3/0 | 0.50 (`_as050`: 1.57 m in proxy_v3) |
| 4 | `v3_robust_s1_last` | `results/ppo_v3/v3_robust_s1_last_params.pkl` | 0.800 | 1.049 | 0.800 | 3/0 | 0.50 |
| 5 | `v3_robust_s0_best` | `results/ppo_v3/v3_robust_s0_best_params.pkl` | 0.772 | 0.985 | 0.772 | 3/0 | 0.50 (1.52 m in proxy_v3) |

Open-loop tables of robust s0 (1.203) and speed_robust (1.187) also beat every closed-loop policy on this score.

**Note on the open-loop tables.** They were generated on the GPU machine
(`ppo_analysis.save_gait_table`, 128 episodes in proxy_v3), but that session ended before they were copied
here. Regenerate them with `pa.save_gait_table("ppo_v3/v3_robust_s2_best", es.CONDITIONS["proxy_v3"], 128)`
(a few minutes on a GPU), which writes `v3_robust_s2_best_ol_table.npy` and `v3_robust_s2_best_ol.json`. Until
then, start with candidate 2.

## 2. Running a candidate with `deploy_rl.py`

**PPO candidates** (`*_params.pkl` + `*.json`) load exactly like `ppo_v2_best`: same network (4 × 128,
36 observations), same file format (`brax.io.model`), same deterministic action (the mean, after
tanh). The json's `settings` hold `clock` (2.0 Hz) and `action_scale`
(0.55). The v3 policies were trained on exactly what `deploy_rl.py:build_obs()` sends:

| Obs | What the policy expects | Where it came from in training |
|---|---|---|
| 0–2 | gravity in the IMU frame | `-site_xmat[imu][2]`, + 0.03 noise |
| 3–5 | gyro, rad/s | + 0.03 noise |
| 6–8 | accelerometer / 9.81 (g) | ≈ (−0.25, +0.20, +0.87) at rest after the hold |
| 9–16 | **servo-reported angle − `HOME_CTRL`**, rad | `sensor_shaft`: the angle at the servo shaft, before the linkage slack, + 0.04 noise |
| 17–24 | **EMA(α 0.4) of (angle change / 0.02 s) × 0.1** | `vel_from_angle`: the same filter on the same reading (round 5 on) |
| 25–32 | last action, clipped to [−1, 1] | starts at 0 |
| 33 | command / 0.05 = 1.0 | constant |
| 34–35 | `[sin 2πft, cos 2πft]`, t = 0 at the first policy step after the 10-step hold | `settle_steps 10` |

Action to servo: `target = clip(HOME_CTRL + action_scale × clip(a, −1, 1), −π/2, π/2)`, one command
every 20 ms (50 Hz). Hold `HOME_CTRL` for 10 steps first, as `deploy_rl.py` already does.

**Changing `action_scale` without retraining.** `deploy_rl.py` reads it from the json, so a copy of
the json with a larger value multiplies every command. Section 6 shows what that does in the
simulator; try it only after the trained value has been run once.

**Open-loop tables** (`*_ol_table.npy`, period × 8 actions in [−1, 1], 25 rows at 2 Hz): no
sensors, no network. At policy step k (k = 0 after the hold) send
`HOME_CTRL + action_scale × table[k mod 25]`, with `action_scale` from the matching `*_ol.json`.
`deploy_rl.py` has no loader for them; the policy is five lines:

```python
table = np.load("results/ppo_v3/v3_speed_robust_best_ol_table.npy")  # (25, 8)
scale = json.load(open("results/ppo_v3/v3_speed_robust_best_ol.json"))["settings"]["action_scale"]
def act(k):  # k = policy step after the 10-step hold
    return np.clip(HOME_CTRL + scale * table[k % len(table)], -np.pi / 2, np.pi / 2)
```

If a closed-loop policy misbehaves, run its table next: if the table walks and the policy does not,
the problem is in the observations, not the mechanics.

## 3. Protocol

- Same table, same surface, same battery charge level for every candidate. Tape a start line and
  measure the palm's forward displacement after 20 s (1000 policy steps).
- Three runs per candidate. Record the distance, any fall (palm on the table, hand tipped), and any
  servo that stalls, buzzes or gets hot.
- Log every step: the 8 commands, the 8 reported angles, the IMU, and the 36 observations. Compare
  the first second of observations with Appendix A: a value many spreads away from its mean, or
  with the wrong sign, is a wiring, axis or unit error (section 4 shows what each one does).
- Let the servos cool between candidates; stop a run if a servo stalls for more than 2 s.
- Order: the ranking in section 1, then the open-loop tables, then the `action_scale` variants.

## 4. What can go wrong, and what it means

**Before the first run: check the observations.** Each row is one deploy mistake injected into the
observations in simulation (`proxy_v3`, 32 paired episodes, notebook [14]); the physics is unchanged. Several of
them look alike on the hand (it just walks less), so check them in the log of the first second, against Appendix A:

| Deploy mistake | Effect on `v3_speed_robust_best` (1.61 m) | Effect on `v3_robust_s2_best` (1.15 m) | Check |
|---|---|---|---|
| accelerometer in m/s² instead of g | **−1.24 m** | −1.06 m, 25% falls | `obs[6:9]` at rest ≈ (−0.25, +0.20, +0.87), not ±9 |
| joint speed without the EMA, or ×3 | −0.42 m, 9% falls | −0.96 m | `obs[17:25]` = EMA(α 0.4) of (angle change / 0.02 s) × 0.1, spread ±0.2 |
| IMU mounted rotated 180° (x, y flipped) | −0.53 m | −0.18 m (not significant) | `obs[0:3]` at rest ≈ (+0.26, −0.20, −0.88) |
| +5° calibration offset on every servo | −0.07 m (not significant) | +0.18 m (not significant) | harmless |
| clock phase shifted 90° | −0.12 m (not significant) | +0.15 m (not significant) | harmless, but start t = 0 after the hold |

**During the runs:**

| What you see | Most likely cause | What to change |
|---|---|---|
| Hand tips or falls within a few seconds | `action_scale` too large for this hand's slack, or less slack than measured | one scale step down (section 6); don't tighten the linkage |
| Fingers swing, hand rocks in place without progress | at the edge of the slack window | try one step down *and* one step up; keep the one that walks |
| Walks steadily but much less than in simulation | slack above 15°, a weak supply, or a sticky surface | one scale step up (0.65, 0.75); fresh battery or bench supply; in simulation more friction means less distance (0.97 m at 0.45, 0.64 m at 1.1) |
| Stumbles at the start | no 10-step hold at `HOME_CTRL`, or the hand still moving when the policy starts | hold `HOME_CTRL` for 10 steps with the hand at rest; clock t = 0 after the hold |
| Stops after a few seconds, servos warm | supply sag or overheating | fresh battery; let the servos cool; log the current |

If a closed-loop policy misbehaves in a way these tables don't explain, run its open-loop table (section 2). It
reads no sensors, so it rules out every observation fault at once.

## 5. Slack: a tighter hand is not safer for the v3 policies

The same slack on all 8 servos, swept from 0° to 21°; everything else is drawn as `proxy_v3` draws it (32
episodes per value, `action_scale` 0.55; `results/ppo_v3/analysis/slack_sweep_proxy_v3.csv`):

| Slack per servo | `v3_speed_robust_best` | `v3_robust_s2_best` | `v3_speed_s0_best` |
|---|---|---|---|
| 0° | 0.01 m, 100% falls | −0.03 m, 100% falls | 0.06 m, 84% falls |
| 3° | 0.03 m, 100% falls | 0.07 m, 69% falls | 0.08 m, 81% falls |
| 6° | 0.17 m, 97% falls | 0.09 m, 100% falls | 0.61 m, 31% falls |
| 9° | −0.06 m | 0.24 m, 12% falls | **1.57 m** |
| 12° | **1.70 m** | **1.92 m** | 1.09 m |
| 15° | 1.32 m | 1.41 m | 0.80 m |
| 18° | 0.86 m | 0.68 m | 0.35 m |
| 21° | 0.30 m | 0.32 m | 0.04 m |

- **Each policy walks in a window about 6° wide.** Below it the fingers swing too far and the hand tips
  over, or, right at the edge, rocks without moving forward (9° for the round 5 policies). Above it the steps
  get shorter.
- **Slack decides almost everything.** With the same slack on every servo, the distance hardly varies between
  episodes (±0.01–0.05 m). The ±0.4–0.8 m spread in `proxy_v3` comes from its slack draw (8–15° per servo).
- **The policies do not adapt their swing to the slack.** Their command range stays at about 28° (speed→robust),
  30° (robust s2) and 25° (speed s0) whatever the slack. The `action_scale` knob does it for them (section 6).
- **Uneven slack between servos is not the problem.** In the robustness map (notebook [15]), slack drawn
  0–20° per servo gave 0.82 m with 4% falls: servos with little slack are balanced by the others. The average
  level is what matters.
- So don't tighten the linkage before the test. If the hand was rebuilt since it was measured, measure the
  slack again (section 6 says how). `v3_speed_s0_best` (round 4) has its window lower (best at 9°): it is the
  closed-loop candidate for a hand with less than about 10° of slack.

## 6. `action_scale`: what a larger command does

`deploy_rl.py` reads `action_scale` from the json, so the same parameters can run with every command scaled.
Distance over a grid of scale × slack (same slack on all servos, `proxy_v3` otherwise, 32 episodes per cell;
`results/ppo_v3/analysis/scale_slack_proxy_v3.csv`):

`v3_speed_robust_best`:

| `action_scale` | 6° slack | 9° slack | 12° slack | 15° slack | 18° slack |
|---|---|---|---|---|---|
| 0.40 | 1.46 m | 1.00 m | 0.62 m | 0.12 m | 0.00 m |
| 0.45 | 1.82 m | 1.41 m | 1.00 m | 0.51 m | 0.06 m |
| 0.50 | 0.06 m, 34% falls | 1.82 m | 1.36 m | 0.84 m | 0.39 m |
| 0.55 | 0.18 m, 97% falls | −0.11 m | 1.70 m | 1.32 m | 0.86 m |
| 0.65 | 0.01 m, 100% falls | 0.18 m, 94% falls | −0.05 m, 3% falls | 1.74 m | 1.39 m |
| 0.75 | −0.01 m, 100% falls | −0.03 m, 100% falls | 0.19 m, 100% falls | 1.34 m, 41% falls | 1.70 m, 3% falls |

`v3_robust_s2_best`:

| `action_scale` | 6° slack | 9° slack | 12° slack | 15° slack | 18° slack |
|---|---|---|---|---|---|
| 0.40 | 1.63 m | 1.09 m | 0.63 m | 0.19 m | 0.01 m |
| 0.45 | −0.17 m | 1.62 m | 1.00 m | 0.50 m | 0.13 m |
| 0.50 | 0.19 m, 72% falls | 1.09 m | 1.54 m | 0.92 m | 0.40 m |
| 0.55 | 0.11 m, 100% falls | 0.23 m, 12% falls | 1.92 m | 1.41 m | 0.69 m |
| 0.65 | 0.02 m, 91% falls | 0.02 m, 100% falls | 1.20 m, 16% falls | 1.96 m | 1.79 m |
| 0.75 | −0.03 m, 100% falls | −0.01 m, 100% falls | 0.10 m, 100% falls | 0.23 m, 6% falls | 2.02 m |

- **With the right scale, the distance is about the same at every slack:** 1.82 m (6°, scale 0.45), 1.82 m
  (9°, 0.50), 1.70 m (12°, 0.55), 1.74 m (15°, 0.65) and 1.70 m (18°, 0.75) for `v3_speed_robust_best`.
  `v3_robust_s2_best` reaches 2.02 m at 18° with 0.75, the farthest of any test. The best scale is roughly
  **0.35 + slack/60°**.
- **The two errors are not equally bad.** A scale too large for the slack makes the hand fall (0.75 at
  6–12°: every episode falls). A scale too small only makes it slow: at 0.40 and 0.45, `v3_speed_robust_best`
  did not fall once at any slack from 6° to 18°.
- In the randomized conditions (`results/ppo_v3/analysis/deploy_gain.csv`), 0.50 is as good as or better than
  0.55 for the round 5 policies in `proxy_v3` (`v3_robust_s2_best` 1.57 m vs 1.16 m, `v3_speed_robust_best` 1.36 m
  vs 1.62 m), and 0.65–0.75 is best in `proxy_hard` (1.45–1.69 m).

**Procedure on the hand** (each step is one 20 s run; files are in section 1):

1. Run `v3_speed_robust_best_as045` (scale 0.45). In simulation it never falls at 6–18° of slack.
2. Run `v3_speed_robust_best` (0.55), then `_as065`, then `_as075`, as long as each one walks farther than the
   one before.
3. Stop at the first scale that walks less far, tips, or falls. Go back to the previous scale, or try the value
   halfway (`_as050`, or edit `action_scale` in a copy of the json).
4. In simulation this ends at 1.4–1.8 m for every slack from 6° to 18°. Repeat the best scale three times
   for the record, then do the same with `v3_robust_s2_best` if time allows.

**Measuring the slack instead** (optional): lift the hand so the fingers hang free. Command one servo slowly
up to +20°, then reverse, and note how far the command has to come back before the fingertip starts to move.
That distance is the joint's slack: the full dead band, which is what `backlash` means in `HandEnv`. Average it
over the 8 servos and use the rule above.

## 7. What the simulation says about 4 m in 20 s

For a periodic gait, speed = step per cycle × cycles per second. Notebook [11] splits each policy's distance
that way:

| Policy, condition | Distance | Rhythm | Step per cycle | Needed for 4 m | Joint swing (servo swing) | Time at servo speed limit |
|---|---|---|---|---|---|---|
| `v3_speed_robust_best`, `proxy_v3` | 1.63 m | 2.0 Hz | 41 mm | 100 mm | 21.7° (28.1°) | 0.5% |
| `v3_speed_robust_best`, `proxy_hard` | 1.07 m | 2.0 Hz | 27 mm | 100 mm | 14.8° (27.6°) | 9.3% |
| `v3_robust_s2_best`, `proxy_v3` | 1.44 m | 2.0 Hz | 36 mm | 100 mm | 23.5° (30.0°) | 1.6% |
| `ppo_v2_best`, ideal simulator | 3.26 m | 4.55 Hz | 36 mm | 44 mm | 20.2° (18.3°) | 0% |

- **The step, not the rhythm or the servos, is the limit.** 4 m at 2 Hz needs 100 mm per cycle; the best
  policy makes 41 mm, and the longest step in any test is about 50 mm (`v3_robust_s2_best` at scale 0.75 with
  18° of slack, 2.02 m). Even `ppo_v2_best` with perfect servos falls short at its own rhythm.
- **Servo speed is not the bottleneck at 2 Hz**: the servos sit at their speed limit 0.5% of the time in
  `proxy_v3`. **Slack** eats 23% of the swing in `proxy_v3` and 47% in `proxy_hard`, but with the right
  `action_scale` the distance is 1.7–1.8 m at any slack (section 6), so slack sets the scale, not the top speed.
- **A faster clock makes it slower.** Replaying the same policies at 2.5–4 Hz shortened the step faster than it
  added cycles (`v3_speed_robust_best`: 1.57 m at 2 Hz, 0.71 m at 2.5 Hz, 0.35 m at 4 Hz, with 12–44% falls), and a
  policy trained at 2.5 Hz (round 6) fell in 78% of `proxy_v3` episodes.
- **A longer step needs a bigger swing, and a bigger swing tips the hand** (scale 0.65 in `proxy_v3`: 53% falls).
  Reaching 4 m in 20 s would take a different kind of gait (for example one with a flight phase, or a standing
  posture with more room to swing) or different hardware, not more training of this one.

## Appendix A: observation mean and spread per PPO candidate

| Obs | Signal | `v3_speed_robust_best` mean | spread (std) | `v3_robust_s2_best` mean | spread (std) |
|---|---|---|---|---|---|
| 0–2 | gravity (x, y, z) | (+0.26, -0.20, -0.88) | (0.27, 0.20, 0.11) | (+0.26, -0.20, -0.88) | (0.26, 0.20, 0.11) |
| 3–5 | gyro (x, y, z), rad/s | (+0.02, -0.03, +0.02) | (0.55, 0.84, 0.62) | (+0.03, -0.04, +0.00) | (0.57, 0.88, 0.65) |
| 6–8 | accelerometer (x, y, z), g | (-0.25, +0.21, +0.87) | (0.40, 0.35, 0.28) | (-0.25, +0.20, +0.87) | (0.39, 0.35, 0.28) |
| 9–16 | servo angle − `HOME_CTRL`, rad | (+0.00, +0.00, -0.02, +0.03, +0.01, -0.01, -0.03, +0.03) | (0.14, 0.13, 0.15, 0.15, 0.11, 0.13, 0.11, 0.12) | (+0.01, -0.00, -0.01, +0.02, +0.01, -0.01, -0.04, +0.04) | (0.13, 0.14, 0.16, 0.15, 0.11, 0.13, 0.12, 0.12) |
| 17–24 | joint speed × 0.1 | (+0.00, +0.00, -0.00, +0.00, -0.00, -0.00, +0.00, -0.00) | (0.21, 0.20, 0.23, 0.23, 0.17, 0.19, 0.17, 0.18) | (+0.00, -0.00, -0.00, +0.00, -0.00, -0.00, +0.00, -0.00) | (0.21, 0.21, 0.23, 0.24, 0.17, 0.20, 0.17, 0.20) |
| 25–32 | last action | (+0.00, +0.01, -0.02, +0.06, +0.02, -0.01, +0.01, +0.04) | (0.26, 0.24, 0.29, 0.28, 0.23, 0.26, 0.24, 0.23) | (+0.01, -0.00, -0.03, +0.04, +0.01, -0.01, -0.01, +0.06) | (0.25, 0.26, 0.29, 0.29, 0.22, 0.26, 0.24, 0.25) |
| 33 | command | (+1.00) | (0.00) | (+1.00) | (0.00) |
| 34–35 | clock (sin, cos) | (+0.00, +0.00) | (0.71, 0.71) | (+0.00, +0.00) | (0.71, 0.71) |

Counts: 14.9M and 18.2M observations.

## Appendix B: open-loop tables (target − `HOME_CTRL`, degrees)

The open-loop tables are not in this folder yet (see the note in section 1). After regenerating them, print
`np.degrees(table * action_scale)` to get the 25 × 8 servo offsets in degrees.
