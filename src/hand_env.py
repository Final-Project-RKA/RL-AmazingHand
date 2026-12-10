"""Hand-walking environment on MJX, for many parallel copies on the GPU.

The functions are pure JAX, so use them with jax.vmap and jax.jit:

    env = HandEnv()
    state = jax.jit(jax.vmap(env.reset))(jax.random.split(key, 1024))
    state = jax.jit(jax.vmap(env.step))(state, actions)

The policy runs at 50 Hz. Each action is 8 numbers in [-1, 1]: one per servo, as an
offset from the "home" pose. Each episode has a forward speed command, drawn at reset.
An episode ends when the hand falls or times out; the caller resets ended copies
(state.done).

The reward is for training and may change. To compare methods, use state.metrics: fixed
per-step measurements that every method is scored on (see METRICS).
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
TARGET_SPEED = 0.05  # m/s, the default speed command
PROGRESS_CAP = 2.0  # per-step forward speed counts up to this many times the command

# Falling: the palm gets this close to the floor, or the hand tips this far.
MIN_PALM_HEIGHT = 0.04  # m (standing is about 0.10)
MIN_UPRIGHT = 0.5  # imu_up z; standing is about 0.92

# Reward weights.
# Progress pays for distance walked (the per-step speed sums to distance), so the palm's
# surge and stall within each step averages out. An earlier term that scored the palm's
# instantaneous speed against the command (Gaussian, sigma 0.05 m/s) rated the best CPG gait
# only 1.7% above standing still, and Q-learning learned to shuffle backward (2026-12-08).
W_PROGRESS = 2.0
W_ALIVE = 0.5
W_UPRIGHT = 0.5
W_ACTION_RATE = 0.05
W_TORQUE = 0.05
W_PALM = 1.0  # palm touching the floor; only fingertips should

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
    command: jax.Array  # forward speed to walk at, m/s
    metrics: dict[str, jax.Array]  # this step's METRICS
    key: jax.Array


# Per-step measurements for scoring any method, independent of the reward. Sum distance
# and palm_contact over an episode; average load; fell is 1 on the step the hand fell.
METRICS = ("distance", "palm_contact", "load", "fell")


class HandEnv:
    def __init__(self, command_range: tuple[float, float] = (TARGET_SPEED, TARGET_SPEED),
                 clock_hz: float | None = None, progress_cap: float = PROGRESS_CAP,
                 w_action_rate: float = W_ACTION_RATE, w_torque: float = W_TORQUE,
                 action_scale: float = ACTION_SCALE, w_posture: float = 0.0) -> None:
        """command_range: speed commands (m/s) drawn uniformly at reset. The default is one
        fixed speed, so baselines without a command input are compared fairly.

        clock_hz: if set, the observation ends with sin and cos of a clock at this frequency
        (time since reset). A memoryless policy such as ARS's linear one can then produce a
        rhythm directly; the real hand can count time too."""
        self.command_range = command_range
        self.clock_hz = clock_hz
        # Reward knobs; the defaults reproduce every run before 2026-12-10. Raising them gives a
        # gentler gait (slower, smoother, lower servo load) for the real hand.
        self.progress_cap = progress_cap
        self.w_action_rate = w_action_rate
        self.w_torque = w_torque
        # action_scale: rad of servo travel for an action of 1; smaller keeps random exploration
        # near the standing pose. w_posture: penalty on the squared joint offset from home, so
        # drifting into a braced pose costs reward. Defaults reproduce the earlier runs.
        self.action_scale = action_scale
        self.w_posture = w_posture
        model = mujoco.MjModel.from_xml_path(str(MJX_WORLD_PATH))
        self.model = model
        self.mx = mjx.put_model(model)
        self.substeps = round(CONTROL_DT / model.opt.timestep)

        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key(HOME_KEY).id)
        mujoco.mj_forward(model, data)
        self.home = mjx.put_data(model, data)
        self.imu_site = model.site("imu").id

        # MJX keeps a fixed-size contact list, so the palm-floor rows are known up front.
        pair = {model.geom("lantai").id, model.geom("palm_col").id}
        geoms = np.asarray(mjx.forward(self.mx, self.home)._impl.contact.geom)
        self.palm_contacts = np.array([i for i, g in enumerate(geoms) if set(g.tolist()) == pair])
        assert len(self.palm_contacts), "no palm-floor contact pair"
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

        self.s_up = sensor("imu_up")  # world frame: for reward and falling, not observed
        self.s_gyro = sensor("imu_gyro")
        self.s_acc = sensor("imu_acc")
        self.s_palm_pos = sensor("palm_pos")
        self.s_jpos = sensors("jpos_")
        self.s_jvel = sensors("jvel_")
        self.s_frc = sensors("frc_")

        self.action_size = model.nu
        self.obs_size = 3 + 3 + 3 + 8 + 8 + 8 + 1 + (2 if clock_hz else 0)

    def reset(self, key: jax.Array) -> State:
        key, k_vel, k_ctrl, k_cmd = jax.random.split(key, 4)
        qvel = self.home.qvel.at[self.root_dof:self.root_dof + 6].add(
            jax.random.uniform(k_vel, (6,), minval=-ROOT_VEL_NOISE, maxval=ROOT_VEL_NOISE))
        ctrl = self.home_ctrl + jax.random.uniform(
            k_ctrl, (self.action_size,), minval=-CTRL_NOISE, maxval=CTRL_NOISE)
        data = self.home.replace(qvel=qvel, ctrl=jnp.clip(ctrl, self.ctrl_low, self.ctrl_high))
        data = mjx.forward(self.mx, data)
        command = jax.random.uniform(k_cmd, (), minval=self.command_range[0],
                                     maxval=self.command_range[1])
        action = jnp.zeros(self.action_size)
        return State(data=data, obs=self._obs(data, action, command, jnp.zeros((), jnp.int32)),
                     reward=jnp.zeros(()),
                     done=jnp.zeros((), bool), step=jnp.zeros((), jnp.int32),
                     last_action=action, command=command,
                     metrics={k: jnp.zeros(()) for k in METRICS}, key=key)

    def step(self, state: State, action: jax.Array) -> State:
        action = jnp.clip(action, -1.0, 1.0)
        ctrl = jnp.clip(self.home_ctrl + self.action_scale * action, self.ctrl_low, self.ctrl_high)
        data = state.data.replace(ctrl=ctrl)
        data = jax.lax.fori_loop(0, self.substeps, lambda _, d: mjx.step(self.mx, d), data)

        s = data.sensordata
        up_z = s[self.s_up][2]
        palm_z = s[self.s_palm_pos][2]
        load = s[self.s_frc] / self.force_limit
        moved = jnp.dot(s[self.s_palm_pos][:2] - state.data.sensordata[self.s_palm_pos][:2], FORWARD)
        palm_contact = jnp.any(data._impl.contact.dist[self.palm_contacts] < 0)

        fell = (palm_z < MIN_PALM_HEIGHT) | (up_z < MIN_UPRIGHT)
        diverged = ~jnp.all(jnp.isfinite(data.qpos))
        step = state.step + 1
        done = fell | diverged | (step >= EPISODE_STEPS)

        cap = self.progress_cap * state.command
        progress = jnp.clip(moved / CONTROL_DT, -cap, cap) / state.command
        reward = (W_PROGRESS * progress
                  + W_ALIVE * ~fell
                  + W_UPRIGHT * up_z
                  - self.w_action_rate * jnp.sum((action - state.last_action) ** 2)
                  - self.w_torque * jnp.sum(load ** 2)
                  - W_PALM * palm_contact
                  - self.w_posture * jnp.sum((s[self.s_jpos] - self.home_ctrl) ** 2))
        reward = jnp.where(diverged, 0.0, reward)

        metrics = {"distance": jnp.where(diverged, 0.0, moved),
                   "palm_contact": palm_contact.astype(jnp.float32),
                   "load": jnp.mean(jnp.abs(load)),
                   "fell": (fell | diverged).astype(jnp.float32)}
        metrics = {k: jnp.nan_to_num(v) for k, v in metrics.items()}

        obs = jnp.nan_to_num(self._obs(data, action, state.command, step))
        return State(data=data, obs=obs, reward=reward, done=done, step=step,
                     last_action=action, command=state.command, metrics=metrics,
                     key=state.key)

    def _obs(self, data: mjx.Data, action: jax.Array, command: jax.Array,
             step: jax.Array) -> jax.Array:
        """What the real hand can sense (IMU, servo angles and speeds), the last action and
        the speed command. Gravity is in the IMU frame, as an IMU's orientation filter
        gives it; the world-frame up axis would leak the heading."""
        s = data.sensordata
        gravity = -data.site_xmat[self.imu_site][2]  # world -z in IMU axes
        clock = []
        if self.clock_hz:
            angle = 2 * jnp.pi * self.clock_hz * step * CONTROL_DT
            clock = [jnp.stack([jnp.sin(angle), jnp.cos(angle)])]
        return jnp.concatenate([
            gravity,
            s[self.s_gyro],
            s[self.s_acc] / 9.81,
            s[self.s_jpos] - self.home_ctrl,
            s[self.s_jvel] * 0.1,
            action,
            command[None] / TARGET_SPEED,
            *clock,
        ])
