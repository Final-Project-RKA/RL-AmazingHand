"""Hand-walking environment on MJX, for many parallel copies on the GPU.

The functions are pure JAX, so use them with jax.vmap and jax.jit:

    env = HandEnv()
    state = jax.jit(jax.vmap(env.reset))(jax.random.split(key, 1024))
    state = jax.jit(jax.vmap(env.step))(state, actions)

The policy runs at 50 Hz. Each action is 8 numbers in [-1, 1]: one per servo, as an
offset from the "home" pose. An episode ends when the hand falls or times out; the
caller resets ended copies (state.done).
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from scene import HAND_JOINT, HOME_KEY, MJX_WORLD_PATH

CONTROL_DT = 0.02  # policy step, seconds (50 Hz)
EPISODE_STEPS = 1000  # 20 s
ACTION_SCALE = 0.5  # rad of servo travel for an action of 1
FORWARD = jnp.array([1.0, 0.0])  # walking direction on the floor, world xy
TARGET_SPEED = 0.05  # m/s; faster (or backward faster) is not rewarded (or penalized) more

# Falling: the palm gets this close to the floor, or the hand tips this far.
MIN_PALM_HEIGHT = 0.04  # m (standing is about 0.10)
MIN_UPRIGHT = 0.5  # imu_up z; standing is about 0.92

# Reward weights.
W_FORWARD = 2.0
W_ALIVE = 0.5
W_UPRIGHT = 0.5
W_ACTION_RATE = 0.05
W_TORQUE = 0.05

# Reset noise.
ROOT_VEL_NOISE = 0.02  # m/s and rad/s on the hand's free joint
CTRL_NOISE = 0.05  # rad added to the home servo targets


@jax.tree_util.register_dataclass
@dataclass
class State:
    data: mjx.Data
    obs: jax.Array
    reward: jax.Array
    done: jax.Array
    step: jax.Array  # policy steps since reset
    last_action: jax.Array
    key: jax.Array


class HandEnv:
    def __init__(self) -> None:
        model = mujoco.MjModel.from_xml_path(str(MJX_WORLD_PATH))
        self.model = model
        self.mx = mjx.put_model(model)
        self.substeps = round(CONTROL_DT / model.opt.timestep)

        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key(HOME_KEY).id)
        mujoco.mj_forward(model, data)
        self.home = mjx.put_data(model, data)
        self.home_ctrl = jnp.asarray(data.ctrl)
        self.ctrl_low = jnp.asarray(model.actuator_ctrlrange[:, 0])
        self.ctrl_high = jnp.asarray(model.actuator_ctrlrange[:, 1])
        self.force_limit = jnp.asarray(model.actuator_forcerange[:, 1])
        self.root_dof = model.jnt_dofadr[model.joint(HAND_JOINT).id]

        def sensor(name: str) -> slice:
            i = model.sensor(name).id
            return slice(model.sensor_adr[i], model.sensor_adr[i] + model.sensor_dim[i])

        def sensors(prefix: str) -> np.ndarray:
            idx = [np.arange(model.sensor_adr[i], model.sensor_adr[i] + model.sensor_dim[i])
                   for i in range(model.nsensor) if model.sensor(i).name.startswith(prefix)]
            return np.concatenate(idx)

        self.s_up = sensor("imu_up")
        self.s_gyro = sensor("imu_gyro")
        self.s_acc = sensor("imu_acc")
        self.s_palm_pos = sensor("palm_pos")
        self.s_palm_vel = sensor("palm_vel")
        self.s_jpos = sensors("jpos_")
        self.s_jvel = sensors("jvel_")
        self.s_frc = sensors("frc_")

        self.action_size = model.nu
        self.obs_size = 3 + 3 + 3 + 8 + 8 + 8

    def reset(self, key: jax.Array) -> State:
        key, k_vel, k_ctrl = jax.random.split(key, 3)
        qvel = self.home.qvel.at[self.root_dof:self.root_dof + 6].add(
            jax.random.uniform(k_vel, (6,), minval=-ROOT_VEL_NOISE, maxval=ROOT_VEL_NOISE))
        ctrl = self.home_ctrl + jax.random.uniform(
            k_ctrl, (self.action_size,), minval=-CTRL_NOISE, maxval=CTRL_NOISE)
        data = self.home.replace(qvel=qvel, ctrl=jnp.clip(ctrl, self.ctrl_low, self.ctrl_high))
        data = mjx.forward(self.mx, data)
        action = jnp.zeros(self.action_size)
        return State(data=data, obs=self._obs(data, action), reward=jnp.zeros(()),
                     done=jnp.zeros((), bool), step=jnp.zeros((), jnp.int32),
                     last_action=action, key=key)

    def step(self, state: State, action: jax.Array) -> State:
        action = jnp.clip(action, -1.0, 1.0)
        ctrl = jnp.clip(self.home_ctrl + ACTION_SCALE * action, self.ctrl_low, self.ctrl_high)
        data = state.data.replace(ctrl=ctrl)
        data = jax.lax.fori_loop(0, self.substeps, lambda _, d: mjx.step(self.mx, d), data)

        s = data.sensordata
        up_z = s[self.s_up][2]
        palm_z = s[self.s_palm_pos][2]
        speed = jnp.dot(s[self.s_palm_vel][:2], FORWARD)
        load = s[self.s_frc] / self.force_limit

        fell = (palm_z < MIN_PALM_HEIGHT) | (up_z < MIN_UPRIGHT)
        diverged = ~jnp.all(jnp.isfinite(data.qpos))
        step = state.step + 1
        done = fell | diverged | (step >= EPISODE_STEPS)

        reward = (W_FORWARD * jnp.clip(speed, -TARGET_SPEED, TARGET_SPEED) / TARGET_SPEED
                  + W_ALIVE * ~fell
                  + W_UPRIGHT * up_z
                  - W_ACTION_RATE * jnp.sum((action - state.last_action) ** 2)
                  - W_TORQUE * jnp.sum(load ** 2))
        reward = jnp.where(diverged, 0.0, reward)

        obs = jnp.nan_to_num(self._obs(data, action))
        return State(data=data, obs=obs, reward=reward, done=done, step=step,
                     last_action=action, key=state.key)

    def _obs(self, data: mjx.Data, action: jax.Array) -> jax.Array:
        """What the real hand can sense: the IMU, servo angles and speeds, last action."""
        s = data.sensordata
        return jnp.concatenate([
            s[self.s_up],
            s[self.s_gyro],
            s[self.s_acc] / 9.81,
            s[self.s_jpos] - self.home_ctrl,
            s[self.s_jvel] * 0.1,
            action,
        ])
