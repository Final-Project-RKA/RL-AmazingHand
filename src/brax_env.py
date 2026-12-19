"""HandEnv as a Brax env, so Brax's trainers (ARS, PPO) can run on it.

Our whole env state goes in pipeline_state. Brax's AutoResetWrapper restores pipeline_state
and obs to their reset values when an episode ends, so the step counter, last action and
command reset with it (info is not restored).

Timeouts are left to Brax's EpisodeWrapper, which marks them as truncation rather than
termination, so learners with a value function (PPO's critic) bootstrap through them. Here,
done means the hand fell or the sim diverged.
"""

import json

import jax.numpy as jnp
from brax.envs.base import Env, State

from hand_env import ACTION_SCALE, EPISODE_STEPS, HandEnv


def add_env_args(ap) -> None:
    """HandEnv settings as command-line flags, shared by the trainers. A results file's
    "settings" holds them under these names; env_kwargs turns them back into HandEnv's."""
    ap.add_argument("--clock", type=float, default=None, help="clock input frequency, Hz")
    ap.add_argument("--progress-cap", type=float, default=2.0,
                    help="reward counts forward speed up to this many times the command")
    ap.add_argument("--w-action-rate", type=float, default=0.05, help="jerky-command penalty")
    ap.add_argument("--w-torque", type=float, default=0.05, help="servo load penalty")
    ap.add_argument("--action-scale", type=float, default=ACTION_SCALE,
                    help="rad of servo travel for an action of 1")
    ap.add_argument("--w-clearance", type=float, default=0.0,
                    help="pay for a swinging fingertip lifted off the floor")
    ap.add_argument("--w-drag", type=float, default=0.0,
                    help="penalty for a fingertip dragged forward along the floor")
    pair = dict(nargs=2, metavar=("LOW", "HIGH"), default=None)
    ap.add_argument("--delay", type=int, **pair, help="action delay, policy steps")
    ap.add_argument("--slew", type=float, **pair, help="servo speed limit, rad per step")
    ap.add_argument("--backlash", type=float, **pair, help="dead band per joint, rad")
    ap.add_argument("--mass", type=float, **pair, help="total hand mass, kg")
    ap.add_argument("--kp", type=float, **pair, help="servo position gain")
    ap.add_argument("--jpos-noise", type=float, default=0.0, help="joint angle noise, rad")
    ap.add_argument("--imu-noise", type=float, default=0.0, help="IMU reading noise")
    ap.add_argument("--w-posture", type=float, default=0.0,
                    help="penalty on squared joint offset from the standing pose")
    ap.add_argument("--settle-steps", type=int, default=0,
                    help="policy steps standing at home after reset, before step 0")
    ap.add_argument("--friction", type=float, **pair, help="sliding friction of every contact")
    ap.add_argument("--com-shift", type=float, default=0.0, help="palm centre-of-mass offset, m")
    ap.add_argument("--w-pitch", type=float, default=0.0, help="penalty on forward lean")
    ap.add_argument("--force", type=float, **pair,
                    help="servo torque limit, fraction of the model's")
    ap.add_argument("--cpg-prior", type=json.loads, default=None,
                    help='cpg.py gait added under the policy, as JSON, e.g. \'{"pattern": '
                         '"pairs", "freq": 2.0, "stroke": 0.2, "duty": 0.75, "side": [0, 0], '
                         '"bias": -0.1}\'')
    ap.add_argument("--sensor-shaft", action="store_true",
                    help="observe the servo shaft angle (before the slack), as the real hand")
    ap.add_argument("--vel-from-angle", action="store_true",
                    help="joint speeds from the change in the angle reading, as the real hand")


def env_kwargs(settings: dict) -> dict:
    """HandEnv keyword arguments from add_env_args's flags (argparse vars or a results
    file's settings). Keys missing from older results files take HandEnv's defaults."""
    kw = {"clock_hz": settings.get("clock"), "progress_cap": settings.get("progress_cap", 2.0),
          "w_action_rate": settings.get("w_action_rate", 0.05),
          "w_torque": settings.get("w_torque", 0.05),
          "action_scale": settings.get("action_scale", ACTION_SCALE),
          "w_clearance": settings.get("w_clearance", 0.0), "w_drag": settings.get("w_drag", 0.0),
          "jpos_noise": settings.get("jpos_noise", 0.0),
          "imu_noise": settings.get("imu_noise", 0.0),
          "w_posture": settings.get("w_posture", 0.0),
          "settle_steps": settings.get("settle_steps", 0),
          "com_shift": settings.get("com_shift", 0.0), "w_pitch": settings.get("w_pitch", 0.0),
          "sensor_shaft": settings.get("sensor_shaft", False),
          "vel_from_angle": settings.get("vel_from_angle", False),
          "cpg_prior": settings.get("cpg_prior")}
    for k in ("delay", "slew", "backlash", "mass", "kp", "friction", "force"):
        if settings.get(k) is not None:
            kw[k] = tuple(settings[k])
    return kw


class BraxHandEnv(Env):
    def __init__(self, **kwargs) -> None:
        self.env = HandEnv(**kwargs)

    @property
    def observation_size(self) -> int:
        return self.env.obs_size

    @property
    def action_size(self) -> int:
        return self.env.action_size

    @property
    def backend(self) -> str:
        return "mjx"

    def reset(self, rng) -> State:
        s = self.env.reset(rng)
        return State(pipeline_state=s, obs=s.obs, reward=s.reward,
                     done=jnp.zeros(()), metrics=dict(s.metrics))

    def step(self, state: State, action) -> State:
        s = self.env.step(state.pipeline_state, action)
        terminated = s.done & (s.step < EPISODE_STEPS)  # a fall, not a timeout
        # Update metrics in place: Brax's EvalWrapper adds its own keys (reward) to the dict.
        return state.replace(pipeline_state=s, obs=s.obs, reward=s.reward,
                             done=terminated.astype(jnp.float32),
                             metrics={**state.metrics, **s.metrics})
