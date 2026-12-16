# Hand walking: setup and first results

Working notes on what is built so far, why it is built that way, and what the first results show.
Numbers are from runs on an RTX 4060 Laptop (8 GB), except the Q-learning explanation (section 7)
and the sim-to-real ablation (section 10), which a teammate ran on an RTX PRO 6000. Last updated
2026-12-16.

**Headline (2026-12-14):** in simulation ARS walks 2.2× as far as the hand-tuned gait and PPO v2's
best checkpoint 3.9× (3.27 m, section 9). On the real hand no learned policy walked (ARS, including
the ablation's C2, and PPO), mainly because of slack in the cheap finger ball joints; only the CPG
walks, far slower than in sim (a few steps now and then). A simulated copy of the real hand
(section 10) reproduced the failures of gentle ARS, but it rated C2 as walking (0.39 m), so it is
still too optimistic. In `HandEnv v3` (`docs/HAND_ENV_V3.md`), which models the slack, nothing
learned from a standing start; started from the CPG gait, ARS walks about 1.65 m under 15–18° of
slack (`proxy_hard`), twice PPO v3 (section 10, round 2). Not yet tried on the real hand.

## 1. The problem

The AmazingHand (4 fingers, 2 MG90S servos each, modified by Hilal to report
their angle; the model weighs 0.40 kg, the real hand 0.343 kg) stands on its fingertips and
should walk forward. We train in simulation (MuJoCo, on the GPU through MJX) and compare:

| Method | Role | Learns? |
|---|---|---|
| Hand-tuned gait (CPG) | Floor to beat | No: fixed rhythm, settings picked by grid search |
| Tabular Q-learning | Classic baseline (lecturer's request) | Yes: a table of values for gait adjustments |
| ARS | Main method | Yes: random search on a linear policy |
| PPO | Stretch | Yes: policy gradient |

Every method is scored by the same code (`src/evaluate.py`) on the same fixed metrics (section 4),
never on its own training reward.

## 2. The simulation

The hand model comes straight from `RL-Assets-2026` (Hilal's repo); `src/scene.py` points at it.
The `home` keyframe stands the hand on its four fingertips, tilted about 21° from level, with the
palm about 10.4 cm above the floor.

### Making it run on the GPU (MJX)

MJX runs many copies of the simulation in parallel on the GPU, in 32-bit floats. With the original
model, the simulation broke (NaN) after 85 steps.

- **Cause:** the 24 passive joints of the finger linkages have tiny inertias (about 1e-9) and no
  armature. In 32-bit floats the solver can't handle that; in 64-bit floats it stays stable, but
  64-bit is slow on consumer GPUs.
- **Fix:** `armature="0.0001"` on the 24 passive joints, in a copy of the model
  (`amazing_hand_mjx.xml`, `world_mjx.xml`). The original files are unchanged. 1e-5 also works.
- **Side effect:** in the level-hold test (hand pinned, sliding vertically), the busiest servo's
  load went from 28% to 73–79% of its torque limit. With the hand free, it barely changed. Worth
  checking once the real servos are measured.

Other findings:

- The Newton solver with 4 iterations is as accurate as 50 here and about 20% faster. The CG
  solver gives NaN.
- Throughput is about 3,000–6,000 policy steps per second (50 Hz control, 10 physics steps each),
  flat above 256 parallel copies. A 20 s episode is 1,000 policy steps.

## 3. The environment (`src/hand_env.py`)

**Action:** 8 numbers in [-1, 1], one per servo, as an offset from the `home` pose (1 = 0.5 rad).
Servo targets stay within ±1.57 rad, the joint limits, so a joint-limit penalty is not needed.

**Observation (34 numbers):** only what the real hand can sense.

| Part | Size | Note |
|---|---|---|
| Gravity direction in the IMU's frame | 3 | What an IMU orientation filter gives. The world-frame "up" axis would leak the hand's heading, which a real IMU can't know |
| Gyro | 3 | |
| Accelerometer / 9.81 | 3 | |
| Servo angles minus `home` | 8 | Hilal modified the MG90S servos to report their angle in radians |
| Servo speeds × 0.1 | 8 | On the real hand, from the change in reported angle between readings |
| Last action | 8 | |
| Speed command / 0.05 m/s | 1 | Fixed at 0.05 m/s for now |

**Reward (per step):**

| Term | Weight | What |
|---|---|---|
| Forward progress | +2.0 × clip(v, ±2·cmd) / cmd | v = palm movement along +x this step / 0.02 s; sums to distance walked |
| Alive | +0.5 | while not fallen |
| Upright | +0.5 × up_z | |
| Action rate | −0.05 × Σ(Δaction)² | discourages jerky moves |
| Torque | −0.05 × Σ(load)² | load = servo force / force limit |
| Palm contact | −1.0 | palm touching the floor |

**Reward change (2026-12-08).** The first version scored the palm's instantaneous speed against
the command, +2.0 × exp(−((v − cmd) / 0.05)²). The palm surges and stalls within each step, so it
was rarely near 0.05 m/s even in a good gait, and standing still scored almost the same:

| Gait (one 20 s episode) | Distance | Old reward / step | New reward / step |
|---|---|---|---|
| Stand still | 0.000 m | 1.694 | 0.956 |
| Best CPG gait | 0.56–0.58 m | 1.722 | 1.913 |
| Best gait, stroke 0.10 | −0.17 m | 1.651 | 0.617 |

Under the old reward, tabular Q-learning learned to shorten the stroke and shuffle backward
(−0.105 m in 20 s, against 0.584 m for the plain gait on the same episodes). The progress term
replaces it for walking forward; speed tracking on an averaged speed can return for the
command-following stretch goal.

**Episode end:** the palm drops below 4 cm, the hand tips past 60°, the sim diverges, or 20 s pass.

**Sanity check (`src/test_env.py`, 256 copies):** with zero action, no copy falls, the palm never
touches the floor and servo load is 4%. With small random actions, 73 of 256 copies fall within 2 s.

## 4. How methods are compared

The reward will keep changing during development, so it can't be the yardstick. Each step, the env
also records fixed metrics, and `src/evaluate.py` turns them into per-episode scores:

| Score | Meaning |
|---|---|
| distance | metres walked along +x before the episode ended |
| speed | distance / time alive |
| fell | share of episodes that ended in a fall |
| palm contact | share of steps with the palm on the floor |
| load | mean servo load, as a share of the torque limit |

## 5. What the fingers can do

Before designing a gait, we measured how each servo moves its fingertip, with the hand pinned in
the air at `home` (`world_mjx.xml`, floor collisions off, 1 s to settle per setting).

- Index, middle and ring point toward +x; the thumb points toward −x. The hand is closer to a
  tripod plus one opposing leg than to a four-legged animal.
- Each finger has two motions, made by combining its two servos:
  - **Curl** (servos turn opposite ways): the tip moves along x.
  - **Side** (servos turn the same way): the tip moves along y.

Fingertip movement (mm) from `home`, for a combined offset of ±0.5 rad:

| Finger | Curl −0.5: x, z | Curl +0.5: x, z | Side ±0.5: y |
|---|---|---|---|
| Index | +38, +8 | −27, +7 | ±9 |
| Middle | +40, +18 | −33, +5 | ±14 |
| Ring | +34, +8 | −24, +8 | ±10–13 |
| Thumb | −35, +28 | +49, −4 | ±17–19 |

**Main finding:** within the ±0.5 rad action range every method uses, a fingertip moves 3–5 cm
along x but lifts only about 0.5–2 cm, because at `home` the tip sits near the bottom of its arc
(like a pendulum: little height change near the bottom, which is why curling either way lifts it).
So within that range a gait can't lift a foot and swing it forward the way a legged animal does.
It has to rely on finger order (which fingers carry the weight), an uneven stroke (slow push,
quick return) and the hand rocking.

### Beyond the action range (checked 2026-12-11)

The servos can turn ±1.57 rad; the ±0.5 rad limit is our choice (`ACTION_SCALE`). Same setup,
larger curls (mm from `home`; "up" is z, forward/back is x):

| Finger | −0.5 rad | −0.75 rad | −1.0 rad |
|---|---|---|---|
| Index | 8 up, 38 forward | 21 up, 57 forward | 40 up, 72 forward |
| Middle | 18 up, 40 forward | 38 up, 55 forward | 63 up, 64 forward |
| Ring | 8 up, 34 forward | 22 up, 51 forward | 42 up, 65 forward |
| Thumb | 28 up, 35 back | 37 up, 40 back | 39 up, 41 back |

Then, with the hand standing, each finger lifted alone (slow curl up and back down, 3 s):

| Finger | 0.25 rad | 0.5 rad | 0.75 rad | 1.0 rad |
|---|---|---|---|---|
| Index, middle, thumb | stands | stands | stands | stands (no extra tilt) |
| Ring | stands | **falls** | **falls** | tips to 58° (just under the 60° fall limit) |

- **The hand can lift its fingers 4–6 cm**, just not within the action range we train with.
- **The ring finger can't be spared.** Lifting it even about 1 cm tips the hand over; the other
  three tips likely don't surround the centre of mass. Index, middle and thumb each lift freely.
- So a stepping gait is physically possible, but it needs a wider action range and has to keep
  the ring finger planted (or shift weight first). The ±0.5 rad limit was kept because large
  motions knocked the hand over in early tests. The shuffle every method found is partly a
  result of that choice, not proof that the hand can't step.
- Videos: `results/finger_lift_air.mp4` (pinned in the air, each finger to ±1.0 rad) and
  `results/finger_lift_floor.mp4` (standing, each finger lifted to −1.0 rad in turn; the hand
  tips over at the ring finger, so the thumb segment shows a fallen hand), made by
  `src/finger_lift_video.py`.

## 6. The hand-tuned gait (`src/cpg.py`)

Each finger follows the same stroke along x, offset in time from the others:

- **Stroke:** a sawtooth. During "stance" the tip moves back (pushing the hand forward); then it
  returns. `duty` sets the share of the cycle spent pushing.
- **Pattern:** the phase offset of each finger, for example one finger at a time (`wave`), in
  pairs (`pairs`), or all together.
- **Side motion:** optional, with a phase lag, so the tip path becomes an ellipse.
- **Bias:** shifts every finger's stroke forward or back.

A grid search tries every combination, and a gait only counts if it never falls and keeps the palm
off the floor (under 5% of steps).

### First search (5 s screening)

2,160 gaits screened on 5 s episodes (about 3 minutes), then the top 10 re-run on 32 full 20 s
episodes each.

| Gait | Distance in 20 s | Fell | Palm on floor | Load |
|---|---|---|---|---|
| Stand still | 0.000 m | 0% | 0% | 0.04 |
| `wave_back`, 1 Hz, stroke 0.2, duty 0.5, side 0.2 (lag −¼), bias −0.2 | **0.212 ± 0.002 m** | **0%** | **0%** | 0.18 |
| `pairs`, 1 Hz, stroke 0.2, duty 0.75, side 0.2 (lag −¼) | 0.252 ± 0.018 m | 3% | 0% | 0.20 |

**What it shows:**

- A fixed rhythm does walk: about 1 cm/s, a fifth of the 0.05 m/s target, very repeatably.
- The best gaits are slow (1 Hz), with small strokes (0.2 rad, the smallest tried) and some side
  motion. Larger strokes and faster rhythms knocked the hand over or dragged the palm.
- **The 5 s screening was misleading:** 6 of the top 10 gaits from screening fell in full
  episodes, some every time. Gaits that topple slowly look good for 5 s.

### Second search (full 20 s screening)

Narrowed grid (2,880 gaits): frequency 0.75–2 Hz, stroke 0.1–0.25 rad, bias −0.2 to 0, every gait
screened on a full 20 s episode, then the top 10 re-run on 32 episodes each.

| Gait | Distance in 20 s | Fell | Palm on floor | Load |
|---|---|---|---|---|
| `pairs`, 2.0 Hz, stroke 0.15, duty 0.5, side 0.2 (lag +¼), bias −0.1 | **0.585 m** | **0%** | **0%** | 0.35 |
| `pairs`, 1.5 Hz, stroke 0.15, duty 0.75, side 0.2 (lag 0), bias −0.1 | 0.368 m | 0% | 0% | 0.27 |
| `wave_back`, 2.0 Hz, stroke 0.1, duty 0.5, side 0.2 (lag −¼), bias −0.2 | 0.341 m | 0% | 0% | 0.29 |

**What it shows:**

- **Nearly 2.8× faster than the first search:** `0.585 m` in 20 s (`0.029 m/s`), nearly 60% of the
  `0.05 m/s` target, with zero falls and zero palm contact.
- **Smaller strokes + higher frequencies worked best:** all 6 zero-fall gaits in the top 10 used
  1.5–2.0 Hz and 0.10–0.15 rad stroke.
- **20 s screening was much more reliable:** 6 of the top 10 stayed at 0% falls over 32 perturbed
  episodes (up from 4 of 10 in the 5 s search); the other 4 still fell on some perturbed runs
  because screening ran only 1 episode per gait.
- **Trade-off:** mean servo load rose from `0.18` to `0.35`.

### Third search (0.25 Hz frequency steps)

A fixed 2.25 Hz gait beat the second search's best (section 7), so the frequency grid was
refined to 1.5–2.75 Hz in 0.25 Hz steps, other settings unchanged (4,320 gaits, 22 min).

| Gait | Distance in 20 s | Fell | Palm on floor | Load |
|---|---|---|---|---|
| `pairs`, **2.25 Hz**, stroke 0.15, duty 0.5, side 0.2 (lag +¼), bias −0.1 | **0.828 m** | **0%** | **0%** | 0.39 |
| `wave_back`, 2.75 Hz, stroke 0.15, duty 0.5, side 0.2 (lag 0), bias −0.1 | 0.751 m | 0% | 0% | 0.43 |
| `pairs`, 2.0 Hz (second search's best) | 0.581 m | 0% | 0% | 0.35 |
| `pairs`, 2.5 Hz | 0.626 m | 9% | 0.1% | 0.46 |

- **New baseline: 0.828 m in 20 s (0.041 m/s),** 83% of the 0.05 m/s target, no falls.
- Same gait as before except the rhythm: 2.25 Hz sits on a narrow peak between 2.0 Hz
  (slower) and 2.5 Hz (starts falling).

## 7. The Q-learning baseline (`src/q_learning.py`)

Tabular Q-learning keeps a value for every (state, action) pair, so it needs a short list of
actions. Eight continuous servo angles don't fit: even 5 levels per servo is 5⁸ ≈ 390,000
actions. So Q-learning steers the hand-tuned gait instead:

- **Actions:** every 0.5 s, one of 7: keep, faster or slower (1.5 / 2.0 / 2.5 Hz), longer or
  shorter stroke (0.10 / 0.15 / 0.20 rad), more or less forward lean (bias −0.2 / −0.1 / 0).
  The gait's phase runs continuously, so changing frequency doesn't make the fingers jump.
- **State:** 3 bins each for gravity x and y in the IMU frame (tilt), gyro norm (rotation
  speed), and the three gait settings: 729 states. IMU bin edges are the 33rd/67th percentiles
  seen while the gait is tweaked at random.
- **Learning:** Q-learning, α 0.1, γ 0.9 per decision (about 5 s ahead), ε 0.5 → 0.05.
  256 copies share one table; a fall ends the return, a timeout doesn't. 1,000 decisions per
  copy (6.4M control steps, 31 min).
- **Scoring:** the greedy policy and an "always keep" policy (the plain gait) on the same 32
  episodes.

### Results

| Policy (same 32 episodes) | Distance (20 s) | Fell | Load |
|---|---|---|---|
| Plain gait, 2.0 Hz ("always keep") | 0.575 ± 0.020 m | 0% | 0.35 |
| Q-learning, old speed-tracking reward | −0.105 ± 0.006 m | 0% | 0.29 |
| **Q-learning, progress reward** | **0.719 ± 0.109 m** | **0%** | 0.45 |

With the progress reward (section 3), Q-learning keeps the gait 77% of the time, speeds up
17% and slows down 6%; it never changes stroke or lean. Training reward was still rising at
the end.

**But the grid was too coarse.** Q-learning's main move is up to 2.5 Hz, beyond the CPG
search's 2.0 Hz limit, so fixed gaits at higher frequency were checked on the same episodes:

| Fixed gait (no feedback) | Distance (20 s) | Fell | Load |
|---|---|---|---|
| 2.0 Hz, stroke 0.15, bias −0.1 | 0.585 ± 0.015 m | 0% | 0.35 |
| **2.25 Hz**, stroke 0.15, bias −0.1 | **0.830 ± 0.010 m** | **0%** | 0.39 |
| 2.5 Hz, stroke 0.15, bias −0.1 | 0.624 ± 0.147 m | 9% | 0.46 |
| 2.5 Hz, other strokes/biases (8 gaits) | −0.13 to 0.19 m | 0–100% | 0.39–0.56 |

- Feedback does help within Q-learning's own choices: switching between 2.0 and 2.5 Hz walks
  farther than either fixed setting, with no falls (fixed 2.5 Hz falls 9% of the time).
- A fixed 2.25 Hz gait, which Q-learning can't pick, beats it. So the hand-tuned baseline
  must be searched again on a finer frequency grid, and Q-learning re-centred on the new best,
  before comparing.

### Rerun on the new baseline (7 frequency levels)

Base gait now the 2.25 Hz one. Frequency levels 1.5–3.0 Hz in 0.25 Hz steps; stroke and bias
one step (0.05 rad, 0.1 rad) either side of the base gait. 1,701 states, otherwise the same
settings (31 min).

| Policy (same 32 episodes) | Distance (20 s) | Fell | Load |
|---|---|---|---|
| Plain gait, 2.25 Hz ("always keep") | **0.828 ± 0.012 m** | 0% | 0.39 |
| Q-learning, 7 frequency levels | 0.772 ± 0.024 m | 0% | 0.37 |

- **On a well-tuned gait, Q-learning is 7% worse than not adjusting at all.** It changes the
  rhythm often (faster 23%, slower 24%, keep 42%) and the changes cost more than they gain.
- **It is probably under-trained.** Training reward rose steadily from 26 to 51 per decision
  with no plateau, and 1,152 of 1,701 states were visited; the bigger table needs more data
  than 1,000 decisions per copy gave.
- Earlier, on the 2.0 Hz base, Q-learning's gain (0.575 → 0.719 m) came from moving toward a
  better rhythm the hand-tuned search had missed, not from reacting to the IMU.

### Longer training (3,000 decisions per copy, 92 min)

| Policy (same 32 episodes) | Distance (20 s) | Fell | Load |
|---|---|---|---|
| Plain gait, 2.25 Hz ("always keep") | 0.830 ± 0.010 m | 0% | 0.39 |
| Q-learning, 1,000 decisions | 0.772 ± 0.024 m | 0% | 0.37 |
| **Q-learning, 3,000 decisions** | **0.835 ± 0.050 m** | **0%** | 0.40 |

- **Three times the training turns a 7% loss into a tie.** 0.835 m against 0.830 m is within
  the noise; episodes vary 5× more than with the plain gait.
- It still changes rhythm about half the time (faster 24%, slower 22%) and never touches
  stroke or lean.
- The training curve's steady rise is mostly the exploration schedule: ε falls linearly from
  0.5 to 0.05, so fewer random actions means more reward. Both runs show the same shape, so
  the curve alone doesn't show whether learning has finished.

**Conclusion for the baseline:** tabular Q-learning steering a well-tuned gait matches it but
doesn't beat it. Gains came from fixing a poorly tuned rhythm, not from IMU feedback. The
next step is learning the servo motion itself (ARS, PPO).

### Explaining the policy (3 seeds; `notebook/q_learning_xai.ipynb`, `src/q_analysis.py`)

The 3,000-decision run, retrained with three seeds, plus explainable-AI checks (Shapley values,
permutation importance, a surrogate decision tree, and whether the Q-values match what actually
happens). Results in `results/q_learning_xai/`.

| Variant (same 32 episodes) | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Plain gait, 2.25 Hz ("always keep") | 0.830 m | | |
| Q-learning with IMU | 0.830 m | 0.839 m | 0.795 m |
| Q-learning without IMU | 0.831 m | 0.830 m | 0.830 m |

- **Q-learning doesn't reliably beat the plain gait.** Averaged over seeds it is 0.85 cm worse
  (95% CI −1.3 to −0.4 cm). The spread between seeds (2.3 cm) is twice the spread between
  episodes, so one run's "win" (0.835 m earlier in this section) doesn't repeat.
- **The agent starts at the top.** Of the 63 fixed gaits it can reach, the starting one is a
  narrow peak: every neighbour is at least 25% worse or falls. Q-learning can at best match it.
- **The rising reward curve is mostly the exploration rate falling,** not a better policy. The
  variant without IMU equals the plain gait from its first snapshot, yet its training reward
  still rises from about 32 to 56 per decision.
- **What it learns is a rhythm regulator.** Frequency dominates its choices (Shapley about 59
  vs about 12 per IMU feature); lean is never changed and stroke only briefly.
- **The IMU acts as a clock, not a balance sensor.** At 2.25 Hz the gait phase explains 93–99%
  of the IMU features, and with no pushes or slopes there is nothing to correct. Without the
  IMU, all three seeds learn "always keep".
- **Many decisions are coin flips.** In 62–83% of the states actually visited, the gap between
  the best and next action is smaller than the noise between seeds, and the three seeds agree
  on only about 50% of decisions.
- Next step if Q-learning is revisited: add disturbances (pushes, slopes, friction and mass
  changes) so feedback has something to correct, and put the gait phase in the state.

SAC was considered and dropped: it is deep RL (neural networks for the policy and Q-function), so
it doesn't fit as the classic baseline, and PPO already covers the deep side. Brax ships it, so it
is the fallback if PPO won't train.

## 8. ARS (`src/ars.py`)

Brax's ARS with a linear policy: the 34 observations (normalized with running statistics)
times an 8 × 34 matrix give the 8 servo targets every 0.02 s. No gait, no CPG. Each update
tries 128 random perturbations of the matrix, plus and minus (256 envs, which MJX needs to
fill the GPU), on 10 s episodes, and steps toward the 64 best. Step size 0.02, noise 0.03,
6M control steps (34 min). Scored on the same 32 episodes of 20 s as the other methods.

A linear policy has no sense of time, so a second run added sin/cos of a 2.25 Hz clock to
the observation (36 inputs).

| Policy (same 32 episodes) | Distance (20 s) | Speed | Fell | Load |
|---|---|---|---|---|
| CPG gait, 2.25 Hz | 0.830 m | 0.041 m/s | 0% | 0.39 |
| Q-learning on the CPG | 0.835 m | 0.042 m/s | 0% | 0.40 |
| **ARS, no clock** | **2.087 ± 0.069 m** | **0.104 m/s** | **0%** | 0.87 |
| ARS, 2.25 Hz clock | 1.443 ± 0.108 m | 0.072 m/s | 0% | 0.90 |

- **ARS walks 2.5× as far as the hand-tuned gait,** with no falls and no palm contact, in
  34 minutes of training. Training reward rose steadily and was still creeping up at 6M steps.
- **It found its own rhythm, much faster than the CPG:** its servo commands oscillate at about
  6.3 Hz (the CPG's at 2.25 Hz), and change 3× as much per step (mean |Δa| 0.24 vs 0.08).
  The video (`results/ars_noclock.mp4`) shows the hand upright on its fingertips, moving with
  quick, short steps.
- **The clock didn't help.** With it, ARS still settled on about 6.3 Hz and walked less far.
  Feedback through the joint angles and speeds is enough to make the rhythm.
- **It walks at twice the 0.05 m/s target** because the progress reward counts speed up to
  2× the command. That cap is a reward choice and can be lowered to 1×.
- **Real-hand concern:** mean servo load is 87% of the force limit (CPG 39%), and a 6 Hz
  shuffle may be beyond what MG90S servos can follow. Worth limiting before any transfer:
  a lower speed cap, a larger action-rate penalty, or a servo speed limit in the sim.

### Across training seeds (6M steps each, about 35 min per seed)

The first ARS result came from one training run (seed 0). Four more seeds with the same
settings (`--seed 1..4`), scored on the same 32 episodes:

| Seed | Distance (20 s) | Speed | Fell | Load | Training eval (10 s) |
|---|---|---|---|---|---|
| 0 (`ars_noclock`) | 2.087 m | 0.104 m/s | 0% | 0.87 | 1.118 m |
| 1 | 1.463 m | 0.073 m/s | 0% | 0.89 | 1.063 m |
| 2 | 1.936 m | 0.097 m/s | 0% | 0.89 | 1.114 m |
| 3 | 1.984 m | 0.099 m/s | 0% | 0.90 | 1.185 m |
| 4 | 1.783 m | 0.089 m/s | 0% | 0.90 | 1.099 m |
| **Mean ± std** | **1.85 ± 0.22 m** | **0.093 m/s** | **0%** | **0.89** | |

- **ARS walks 2.2× as far as the hand-tuned gait on average** (1.85 m vs 0.83 m), and every
  seed beats it by at least 1.7×. No seed fell.
- **Seed 0 was the luckiest run;** report the mean, not 2.09 m.
- **All seeds learn equally fast in training** (curves overlap, about 0.11 m/s in the 10 s
  training evals), but seed 1 keeps only 0.073 m/s over the 20 s scoring episodes. Training
  episodes are 10 s, so nothing teaches the policy to hold its pace after that: seed 1 slows or
  drifts off the +x line in the second half.
- **Every seed has the same high servo load (0.87–0.90)**, so the strain is a property of the
  ARS solution, not of one run.
- Figures: `results/figures/distance.png` and `results/figures/training.png` (`src/figures.py`).

### Gentler reward for the real hand (15M steps, 80 min)

Same ARS, no clock, with three reward changes (`--progress-cap 1 --w-action-rate 0.5
--w-torque 0.15`): speed counts only up to 1× the command (was 2×), the penalty on changing
servo commands is 10× (0.5) and the servo load penalty 3× (0.15).

| Policy (same 32 episodes) | Distance (20 s) | Speed | Fell | Load | Mean \|Δa\| | Rhythm |
|---|---|---|---|---|---|---|
| CPG gait, 2.25 Hz | 0.830 m | 0.041 m/s | 0% | 0.39 | 0.08 | 2.25 Hz |
| ARS, no clock | 2.087 ± 0.069 m | 0.104 m/s | 0% | 0.87 | 0.24 | ~6.3 Hz |
| **ARS, gentle reward** | **2.194 ± 0.035 m** | **0.110 m/s** | **0%** | **0.85** | **0.15** | ~6.3 Hz |

- **Smoother commands, same gait.** Command changes per step dropped by 39% (0.24 → 0.15),
  but servo load barely moved (0.87 → 0.85) and the rhythm is still about 6.3 Hz.
- **It still walks at twice the target.** Capping per-step speed at 1× removes the reward
  for going faster but nothing makes it slow down, so ARS kept the fast gait it found.
  It even walks a little further and more consistently (± 0.035 m).
- **Training plateaued at about 5M steps** (10 s eval distance about 1.1 m from 5M to 15M),
  so a longer run would not change this.
- **The load is the gait's posture, not its jerkiness.** Penalties on the reward alone don't
  pull ARS off this gait. To get a real-hand-friendly gait, the limits probably need to be in
  the sim itself: a servo speed limit, a lower force limit, or penalizing speed above the
  command instead of only clipping it.
- Files: `results/ars_gentle.json`, `results/ars_gentle_params.npz`, `results/ars_gentle.mp4`.
- **On the real hand it didn't move** (section 10): its small commands are lost in the servo
  slack. The sim limits suggested above were then added to `HandEnv` and tested there.

## 9. PPO (`src/ppo.py`)

Brax's PPO: policy MLP 4 × 128 (swish), value MLP 5 × 256, tanh-squashed Gaussian actions.
512 envs, unroll 20, batch 256 × 16 minibatches, 4 updates per batch, lr 3e-4, entropy 0.01,
γ 0.97, observation normalization, gradient clip 1.0. Settings follow Brax's quadruped
(Barkour) example, with far fewer envs (MJX on this GPU peaks near 3,400 steps/s).

**Correction (2026-12-14): the `--noise` setting never did anything.** `ppo.py` and `ppo_v2.py`
pass it to Brax as `init_noise_std`, but Brax 0.14.2's default policy (`tanh_normal`) is a plain
MLP that outputs its own noise level (softplus of a network output, plus 0.001), and
`init_noise_std` is only used by the `normal` distribution. Found by Ryu's run analysis and
checked in `brax/training/networks.py`. Every PPO run here, `ppo_v2`, the ablation's D1 and the v3
runs explored with the noise the network produced, about 0.7 at the start whatever the flag said.
So the only real difference between runs 1 and 2 below is the entropy bonus (0.01 → 0.001); the
text and table labels below are corrected accordingly.

### First run (20M steps, 110 min): failed

| Steps | Eval reward (20 s) | Distance | Fell |
|---|---|---|---|
| 0 (standing) | 956 | 0.000 m | 0% |
| 2.3M | 606 | 0.047 m | 22% |
| 6.9M | 158 | −0.222 m | 9% |
| 11.5M | 534 | 0.005 m | 0% |
| 18.4M | 733 | 0.158 m | 0% |
| 20.6M | 253 | −0.307 m | 0% |

Scored on the 32 episodes: **−0.327 ± 0.229 m**, no falls, servo load 0.89. The eval reward
never got back above standing still and swung up and down; the final deterministic policy
shuffles backward.

Likely cause: exploration noise. The policy starts with action noise of about 0.7 (written at
the time as std 1.0, the `--noise` default, which turned out to be ignored), most of the ±0.5 rad
servo range, and the entropy bonus keeps it high. Random jitter that large shakes the hand
and costs a lot of action-rate penalty, so the small progress signal is buried, and the mean
policy learned under it doesn't walk. ARS explores in parameter space with small
perturbations and never faces this. Next try: initial noise std 0.3 (no effect, see the
correction above) and entropy 0.001.

### Second run: lower entropy bonus (20M steps, 111 min): also failed

Entropy 0.001 (was 0.01), otherwise the same. The run also set `--noise 0.3`, which had no
effect.

| Steps | Eval reward (20 s) | Distance | Fell |
|---|---|---|---|
| 0 (standing) | 956 | 0.000 m | 0% |
| 2.3M | 742 | 0.097 m | 3% |
| 9.2M | 622 | 0.049 m | 12% |
| 20.6M | 615 | 0.038 m | 3% |

Scored on the 32 episodes: **0.044 ± 0.069 m**, 6% falls, servo load 0.92. Steadier than the
first run but flat from 2M steps on, and still below standing still on reward.

What both PPO policies do (deterministic, one episode):

| Policy | Reward / step | Rhythm | Mean \|action\| | Mean \|Δaction\| per step |
|---|---|---|---|---|
| ARS (for comparison) | — | 6.3 Hz | 0.27 | 0.24 |
| PPO run 1 (entropy 0.01) | 0.17 | 3.75 Hz | 0.40 | 0.19 |
| PPO run 2 (entropy 0.001) | 0.80 | 4.7 Hz | 0.37 | 0.21 |

Both learned to oscillate the fingers, but around a shifted posture (constant offsets up to
0.47 of the action range on some servos), and the oscillation doesn't push the hand forward.
The lower entropy bonus helped stability, not progress (one run each, so this may also be
training randomness). Not yet known whether the cause is the small
batch (512 envs, where Brax's examples use 2,048–8,192), the short horizon (γ 0.97 is about
0.7 s), or the reward balance.

**The 512 envs were not a hardware limit.** Measured afterwards (zero actions, 20 steps):
512 envs 6,638 steps/s and 0.20 GB, 2,048 envs 6,399 steps/s and 0.62 GB, 4,096 envs 5,809
steps/s and 1.06 GB of the GPU's 7.67 GB. Throughput is flat, so more envs don't train
faster, but they give PPO the bigger batches Brax's examples use, at no cost.

### Third run: 2,048 envs, bigger batches, γ 0.99 (20M steps, 111 min): also failed

512 × 32 samples per update round (4× run 2), discount 0.99, entropy 0.001 (`--noise 0.3`, no effect).

| Steps | Eval reward (20 s) | Distance | Fell |
|---|---|---|---|
| 0 (standing) | 956 | 0.000 m | 0% |
| **2.3M** | **1,524** | **0.427 m** | 0% |
| 4.6M | 624 | 0.030 m | 0% |
| 11.5M | 632 | 0.049 m | 6% |
| 20.6M | 652 | 0.078 m | 0% |

Scored on the 32 episodes: **0.067 ± 0.058 m**, no falls, servo load 0.93.

- For the first time PPO beat standing still: at 2.3M steps it walked 0.43 m (still about half
  the CPG). Then it collapsed and never recovered.
- **All three runs end in the same place:** eval reward about 600–650 and servo load about
  0.9. That matches a policy that holds the servos near stall: standing still scores 0.956 per
  step, and a load of 0.93 on all 8 servos costs 0.05 × 8 × 0.93² ≈ 0.35 per step in the
  torque penalty, leaving about 0.6. So PPO keeps converging to a braced, high-load posture
  with a small wobble, which is worse than standing still on the deterministic policy.
- A guess, not tested: under exploration noise a braced posture may be steadier, so it scores
  better for the noisy policy PPO optimizes than for the noise-free policy we score. The
  collapse after 2.3M also suggests the updates are too large (learning rate 3e-4, no
  KL-adaptive schedule).

### Fourth run: lr 1e-4 with adaptive KL (cut off at 19.7M steps): also failed

Learning rate 1e-4, Brax's adaptive-KL schedule (target KL 0.01), otherwise as run 3; 20 evals.
The run hit the 2-hour limit of the background job at 19.7M steps (the extra evals made it
slower than runs 1–3), before final scoring, so there are no 32-episode scores or saved
params. Brax's own eval (32 episodes, 20 s):

| Steps | Eval reward | Distance | Fell |
|---|---|---|---|
| 0 (standing) | 956 | 0.000 m | 0% |
| 2.6M | 903 | 0.030 m | 0% |
| **3.9M** | **2,228** | **0.814 m** | 6% |
| 5.2M | 494 | 0.124 m | 97% |
| 6.6M | 313 | 0.021 m | 84% |
| 9.2M–19.7M | 631–820 | 0.015–0.113 m | 0–3% |

Same story as run 3, with a higher peak: at 3.9M steps PPO walked 0.81 m (about the CPG's
distance, though with 6% falls), then collapsed into falling and settled back into the braced,
high-load posture. The adaptive learning rate did not prevent the collapse.

### PPO summary

(Written before `ppo_v2`, which walks; see the next subsection.) Four runs, about 7.5 hours of GPU time: none ended walking. Two of them briefly found a gait
(0.43 m and 0.81 m) and lost it within the next ~2M steps. ARS reached 2.09 m with default
settings in 34 minutes on the same env, reward and observations.

A fifth run in the sim-to-real ablation (`D1`, section 10: 2,048 envs, 30M steps, realistic
servos and randomization) collapsed the same way, to standing almost still (0.02–0.03 m).

### `ppo_v2`: smaller action range and posture penalty (130M steps, 11.9 h): walks

`src/ppo_v2.py`: run 4's settings (2,048 envs, lr 1e-4 with adaptive KL, γ 0.99,
entropy 0.001; its `--noise 0.3` had no effect) with two changes aimed at the braced posture runs 1–4 fell into: an action of 1
moves a servo 0.25 rad (was 0.5), and a penalty of 1.0 × the squared joint offset from `home`
(`w_posture`). Brax rounded 100M steps up to 130M; eval every 1.3M steps.

| Steps | Eval reward (20 s) | Distance | Fell |
|---|---|---|---|
| 0–2.6M (standing) | 939–957 | 0.000–0.014 m | 0% |
| 3.9M | 2,331 | 1.285 m | 50% |
| 5.2M | 388 | 0.124 m | 94% |
| 9.2M | 4,280 | 2.667 m | 0% |
| **30.2M (best)** | **4,563** | **3.264 m** | **0%** |
| 52.4M | 4,674 | 2.951 m | 0% |
| 130M (final) | 2,644 | 1.062 m | 0% |

Scored on the 32 episodes:

| Policy (same 32 episodes) | Distance (20 s) | Speed | Fell | Load | Rhythm |
|---|---|---|---|---|---|
| CPG gait, 2.25 Hz | 0.830 m | 0.041 m/s | 0% | 0.39 | 2.25 Hz |
| ARS, 5 seeds | 1.85 ± 0.22 m | 0.093 m/s | 0% | 0.89 | ~6.3 Hz |
| ARS, gentle reward | 2.194 m | 0.110 m/s | 0% | 0.85 | ~6.3 Hz |
| **PPO v2, best checkpoint (30.2M)** | **3.265 ± 0.012 m** | **0.163 m/s** | **0%** | **0.62** | 4.55 Hz |
| PPO v2, final (130M) | 1.038 ± 0.173 m | 0.052 m/s | 0% | 0.55 | 5.3 Hz |

- **PPO walks for the first time, and its best checkpoint is the best policy so far:** 3.27 m,
  3.9× the CPG and 1.5× gentle ARS, no falls, with lower servo load than ARS (0.62 vs 0.85–0.89)
  and a slower rhythm (4.55 Hz vs 6.3 Hz). The video (`results/ppo_v2_best.mp4`) shows the hand
  upright on its fingertips with quick short steps, like ARS.
- **It went through the same early dip** as runs 3–4 (walking at 3.9M, falling at 5.2M) but
  recovered this time, and stayed at 0% falls from 7.9M steps on.
- **After about 34M steps the distance slowly fell while the reward kept rising until about
  52M.** The best checkpoint walks at 0.163 m/s, above the 0.1 m/s where the progress reward
  stops counting (2 × the command), so going faster earns nothing; PPO instead traded speed for
  smaller penalties. After 52M both fell. Saving the best checkpoint was what kept the 3.27 m
  policy; for a rerun, 30–40M steps is enough.
- **Like ARS, it doesn't survive the real-hand proxy** (section 10): 0.001 m for both the best and
  final checkpoints, load 0.04. Its commands span only about 18° (gentle ARS 21°), which the
  8–15° slack and the speed limit swallow. To aim at the real hand, PPO needs C2's settings
  (realistic servos and randomization), where run `D1` still collapsed.
- One seed only, so this is one sample of PPO's training noise, not a mean.
- Files: `results/ppo_v2.json`, `_params.pkl` (final), `_best_params.pkl`,
  `results/ppo_v2_best.json` (settings, for `evaluate_sim2real.py`), `results/ppo_v2_best.mp4`,
  `results/ppo_v2.mp4`; video script `src/view_ppo.py`.

## 10. Sim-to-real (`notebook/ablation_sim2real.ipynb`, `src/evaluate_sim2real.py`)

**On the real hand (ESP32-S3 at 50 Hz) gentle ARS didn't move and the CPG barely did** (the team's
first report said neither moved; a later test found the CPG walks, very slowly, see below). Measurements of
the real hand found five gaps from the simulator:

| | Simulator | Real hand | Modelled in `HandEnv` as |
|---|---|---|---|
| Mass | 0.40 kg | 0.343 kg | `mass`: scales every body's mass and inertia |
| Command delay | 0 | 20–60 ms | `delay`: the servo sees the action 1–3 steps late |
| Servo speed | unlimited | 5.3–11.3 rad/s | `slew`: target moves at most 0.15–0.23 rad per step |
| Slack (gearbox + linkage) | 0° | 2–3° at the servo, over 15° at the fingertip | `backlash`: dead band per joint |
| Servo stiffness | kp 6.0 | drops under load | `kp`: 2.0–6.0 |

One servo (`ch4`) also has an 11.7° steady-state error, covered by the backlash range. `HandEnv`
gained these options plus sensor noise and a fingertip-lift reward (`w_clearance`, `w_drag`);
their defaults reproduce every earlier run.

**The "proxy" condition** fixes them at the measured values (0.343 kg, 8–15° slack, 40 ms delay,
0.18 rad/step, kp 3.0) as a stand-in for the real hand. Each step of the ablation adds one
factor; all ARS runs use the gentle settings (15M steps), scored on the same 32 episodes:

| Run | Adds | Ideal sim | Proxy | Proxy falls | Rhythm (proxy) |
|---|---|---|---|---|---|
| CPG | | 0.830 m | 0.028 m | 3% | 2.25 Hz |
| ARS gentle | | 2.187 m | 0.000 m | 0% | 4.6 Hz |
| A1 | action range ±0.9 rad | 1.841 m | −0.017 m | 91% | 0.9 Hz |
| A2 | + lift reward | 0.003 m | −0.072 m | 0% (palm down 98%) | 0.05 Hz |
| B1 | + 2 Hz clock | 0.026 m | −0.032 m | 81% | 2.6 Hz |
| C1 | + speed limit and delay | 0.023 m | 0.000 m | 3% (palm down 76%) | 1.5 Hz |
| **C2** | **+ slack, mass, kp randomized, sensor noise** | 0.084 m | **0.389 ± 0.328 m** | **0%** | 6.1 Hz |
| D1 | PPO with C2's settings | 0.017 m | 0.030 m | 0% | 2.0 Hz |

- **The proxy reproduces the bench failure.** Gentle ARS drops from 2.19 m to 0.000 m and the CPG
  from 0.83 m to 0.03 m. A slack sweep in the ideal sim shows gentle ARS walking at 0–4° (2.2 m),
  slowing at 8° (0.59 m) and stuck from 12°: its ±7–17° commands are used up by the slack. This
  is the deadlock behind the real-hand result.
- **C2 is the only policy that walks in the proxy:** 0.39 m in 20 s, no falls, no palm contact,
  servo load 0.25, and it beats both baselines there (vs gentle ARS +0.39 m, 95% CI +0.27 to
  +0.50, p < 10⁻⁴). It is poor in the ideal sim (0.08 m): it relies on the delay, speed limit and
  slack it trained with.
- **C2 really lifts fingers:** index 15 mm and ring 11 mm (95th percentile gap to the floor)
  while upright, where gentle ARS and A1 never pass 3 mm. It lifts the ring finger only briefly
  at its 6 Hz rhythm, which is how it avoids the fall seen in section 5's standing-lift test.
- **A wider action range alone (A1) doesn't lift fingers** (1–5 mm in the ideal sim, same as
  gentle ARS) and falls in 91% of proxy episodes.
- **The lift reward can be cheated.** Without randomization (A2, B1, C1) the policy vibrates one
  lifted finger at 25 Hz, so half its steps count as a forward swing, and the hand doesn't move.
  C2's randomization closed this loophole, but the reward should be fixed (per-cycle tip
  progress, or a penalty on high-frequency commands).
- **PPO (D1) collapsed to standing still again** (section 9).
- **Whether the clock prevents the slack deadlock is still open:** A2 and B1 were meant to answer
  it but neither walks.

Caveats: one training seed per variant (the CIs cover episodes, not training); the proxy is
itself a model (backlash on the joint target, joint sensor read after the slack); the proxy's
mass, delay, speed and kp lie inside C2's training ranges, which favours it; C2's 6 Hz rhythm
with 66° of command range needs about 4 rad/s, near the servos' measured lower limit.

**Real-hand test of the ablation (reported by the team, 2026-12-14):** none of the ARS or PPO
policies walked on the real hand, the ablation models (C2 included) as well as gentle ARS. The
main cause the team found is the cheap ball joints in the finger linkages: their slack absorbs
the servo motion before it reaches the fingertip. No per-model numbers or logs are in the repo
yet.

**The CPG does walk on the real hand, but much slower than in sim:** a few steps now and then,
far from 0.83 m in 20 s. Its commands are larger and slower (about 24° peak to peak at 2.25 Hz,
section 6) than gentle ARS's (about 21° at 6.3 Hz, mostly small fast corrections), so more of
each stroke survives the slack. The proxy gave the CPG 0.03 ± 0.17 m, with a large spread across
episodes, which fits "occasionally steps".

- **The proxy was too optimistic.** C2 walked 0.39 m in it but not on the real hand, so passing
  the proxy is not enough evidence to deploy. Likely gaps: the real slack is larger or behaves
  differently from the modelled dead band (the proxy uses 8–15°, measured at the fingertip as
  "over 15°"), and the simulated joint sensor reads after the slack while the real potentiometer
  reads before it.
- **Next attempt:** `HandEnv v3` (`docs/HAND_ENV_V3.md`, Hilal): settled reset, floor friction and
  centre-of-mass randomization, a forward-tilt penalty, action scale 0.55. The hardware fix
  (tighter linkage) would help every method, since gentle ARS still walks in sim at up to
  4–8° of slack.

**Earlier plan, before the real-hand test:** deploy C2 (`results/abl_C2_params.npz`, 36 observations with the 2 Hz
clock, action scale 0.9) for 3 × 15 s while logging servo temperature and command–position lag;
tighten the linkage, since gentle ARS still walks at up to 4–8° of slack; fix the lift reward and
rerun A2/B1.

### `HandEnv v3`, round 1: nothing learns from a standing start (2026-12-14)

Ryu implemented v3 on the `strict-env` branch (`src/hand_env.py`, `brax_env.py`, `ppo_v2.py`,
`evaluate_sim2real.py`): settled reset, friction on every contact, centre-of-mass shift, a
linear forward-lean penalty, servo torque randomization (`--force`), the joint angle read at
the servo shaft before the slack (`--sensor-shaft`), and two harder test conditions
(`proxy_v3`; `proxy_hard` with 15–18° slack, weaker servos and a slippery floor). The
randomization is still drawn once per env, not per episode.

Shared settings: `--progress-cap 1.0 --w-action-rate 0.1 --w-drag 0.5 --delay 1 3 --slew 0.15
0.23 --backlash 0.14 0.31 --mass 0.31 0.42 --kp 2.0 6.0 --jpos-noise 0.04 --imu-noise 0.03
--settle-steps 10 --friction 0.5 1.2 --com-shift 0.004 --w-pitch 2.0 --force 0.6 1.0
--sensor-shaft --w-posture 0.8`, so 8–18° of slack in training.

| Run | Method | Extra settings | Outcome |
|---|---|---|---|
| `v3_scratch_s0`, `_s1` | PPO | 2 Hz clock, action 0.55, 40M steps | Stiff fixed pose, ~0.02 m |
| `v3_warm25` | PPO | from `ppo_v2_best`, action 0.25, no clock | Inherited gait faded to standing |
| `v3_warm55` | PPO | as warm25, action 0.55 | 100% falls (stopped) |
| `v3_cur1` | PPO | slack only 0–0.10, 15M steps | Dives forward, 100% falls |
| `ars_v3_s0` | ARS | 2 Hz clock, action 0.55, 15M steps | 0.000 m, flat reward (standing) for all 15M steps |

- **From a standing start, neither method finds a gait under 8–18° slack.** ARS's small trial
  changes to its weights make commands of a few degrees, which the slack absorbs, so every
  direction scores the same and there is no signal (its training reward stayed at 476 ± 0.3,
  the standing score). PPO settles into a stiff pose.
- The second ARS seed was not run; it would have repeated this.
- **Round 2 starts from a walking gait instead.** A CPG gait still walks under the full v3
  randomization (Ryu's search of 288 gaits: `pairs`, 2.0 Hz, stroke 0.2, duty 0.75; 0.10 m in
  training conditions, 0.13 m in `proxy_v3`, no falls). Ryu's `ppo_prior.py` copies it into the
  PPO network (R² 0.998) before training. For ARS the same idea is a residual policy:
  `action = CPG gait + W × observations`, so ARS's zero start is exactly the gait
  (`cpg_prior` option; results in round 2 below).
- Results of `ars_v3_s0` are on the `strict-env` branch (`results/ars_v3_s0.json`), not on
  `main`.

### `HandEnv v3`, round 2: starting from the CPG gait walks (2026-12-15)

Both methods now start from the CPG gait that still walks under v3 (`pairs`, 2.0 Hz, stroke 0.2,
duty 0.75):

- **PPO** (Ryu): `ppo_prior.py` behaviour-clones the gait into the policy network, then PPO
  trains from it (`v3_robust_s*`, restored from `start_prior2_s0_8M`, 30M steps, best checkpoint
  by eval distance).
- **ARS** (`--cpg-prior`): residual policy, `action = CPG gait + W × observations`, W starts at
  zero. Two seeds, 15M steps, about 95 min each. Launch script `results/ars_v3_robust.sh`.

**Reward trap found first.** The first ARS residual run (`ars_v3_prior_s0`, `_s1`) used round 1's
reward (`--w-drag 0.5 --progress-cap 1`). Both seeds learned to cancel the gait and stand still
(0.002 m, load 0.06). Under that reward the gait itself scores below standing: its first eval was
412 against 476 for standing, because the drag penalty costs about 510 per 10 s episode and
progress capped at 1× earns only about 76. Lesson: check a starting gait's reward against
standing before launching. Round 2 uses Ryu's reward instead: `--w-drag 0 --progress-cap 6
--w-posture 0.2`, slack 0.10–0.31 rad (6–18°), friction 0.4–1.2, slew 0.10–0.23, plus
`--vel-from-angle` (servo speed from the change in angle, as on the real hand). The other settings
match round 1.

Scored by `evaluate_sim2real.py` on 32 episodes of 20 s in each condition
(`results/ars_v3_sim2real.json`); distance (falls):

| Policy | Ideal | `proxy` | `proxy_v3` | `proxy_hard` | Command range (`proxy_hard`) |
|---|---|---|---|---|---|
| CPG prior alone (Ryu's search) | | | 0.13 m (0%) | | |
| ARS residual CPG, seed 0 | 0.287 m (19%) | 0.516 m (16%) | 1.095 m (3%) | **1.660 ± 0.066 m (0%)** | 40° |
| ARS residual CPG, seed 1 | 0.283 m (0%, palm down 73%) | 0.702 m (0%) | 1.261 m (0%) | **1.635 ± 0.062 m (0%)** | 37° |
| PPO v3 with prior, `v3_robust_s0_best` | −0.036 m (100%) | 0.212 m (6%) | 1.001 m (0%) | 0.768 ± 0.091 m (0%) | 28° |
| PPO v3 with prior, `v3_robust_s2_best` | −0.058 m (100%) | 0.167 m (0%) | 1.112 m (0%) | 0.800 ± 0.081 m (0%) | 28° |

In ARS's own training conditions (randomized, 32 episodes): seed 0 0.82 ± 0.62 m with 16% falls,
seed 1 1.38 ± 0.58 m with no falls. Ryu's `speed_robust_best` PPO scored 1.61 m in `proxy_v3` and
1.06 m in `proxy_hard` with his own script; it has not been scored with this one, and has no
`proxy` score.

- **Starting from a walking gait breaks the round-1 deadlock.** Both methods learn under 6–18°
  of slack, where from a standing start neither had any signal. ARS improves on the gait it
  started from by roughly 10× in `proxy_v3`.
- **ARS holds up best under the largest slack:** about 1.65 m in `proxy_hard` on both seeds with
  no falls and no palm contact, about twice PPO v3's 0.77–0.80 m. Its commands span 37–51° peak
  to peak in the proxy conditions (PPO 28–30°), so more of each stroke survives the slack.
- **More slack walks farther.** All four policies go farther in `proxy_hard` (15–18°) than in
  `proxy` (8–15°). They were trained to push through slack, so with tighter joints their large
  strokes overshoot.
- **Like C2, they are poor in the ideal sim:** PPO falls in every episode, ARS seed 1 drags its
  palm 73% of the time. They depend on the slack and delay they trained with.
- **Rhythm stays at the prior's 2 Hz** for every policy in every proxy condition. Both methods
  tune the gait's shape and amplitude rather than finding a new rhythm, unlike ARS's own 6.3 Hz
  in the ideal sim.
- **Not yet tried on the real hand.** `proxy` was too optimistic for C2, so these numbers are a
  reason to test, not evidence that they transfer.
- Caveats: two ARS seeds and two PPO seeds; `proxy_hard`'s settings sit inside the training
  ranges; the PPO rows are best checkpoints chosen on eval distance in training conditions.
- Code and results are on the `strict-env` branch (`src/hand_env.py` `cpg_prior`,
  `results/ars_v3_*`, `results/ppo_v3/`), not yet merged into `main`.

## 11. Open questions

- Target speed and walking direction (now 0.05 m/s along world +x).
- How much room the standing pose leaves. In an early test, swinging all fingers ±0.15 rad from
  `home` put the palm on the floor; the gait search found gaits with 0.2 rad strokes that don't,
  so it depends on how the fingers move. Larger strokes did knock the hand down. A different
  standing pose may give every method, learned or not, more room.
- **Making ARS's gait real-hand friendly.** Partly answered by section 10: putting the servo
  speed limit, delay and slack in the sim (C2) gave a gait at load 0.25 that walks in the proxy.
  Still open: C2 on the real hand, more training seeds for C2, a lower force limit, and a penalty
  for walking faster than the command instead of only clipping the reward.
- **Does C2 transfer?** No (section 10): nothing walked on the real hand, mainly because of
  ball-joint slack. Open: how to model that slack so the proxy predicts the bench.
