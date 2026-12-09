"""HandEnv as a Brax env, so Brax's trainers (ARS, PPO) can run on it.

Our whole env state goes in pipeline_state. Brax's AutoResetWrapper restores pipeline_state
and obs to their reset values when an episode ends, so the step counter, last action and
command reset with it (info is not restored).

Timeouts are left to Brax's EpisodeWrapper, which marks them as truncation rather than
termination, so learners with a value function (PPO's critic) bootstrap through them. Here,
done means the hand fell or the sim diverged.
"""

import jax.numpy as jnp
from brax.envs.base import Env, State

from hand_env import EPISODE_STEPS, HandEnv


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
