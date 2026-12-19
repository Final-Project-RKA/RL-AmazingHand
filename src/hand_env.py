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

from scene import HAND_BODY, HAND_JOINT, HOME_KEY, MJX_WORLD_PATH

CONTROL_DT = 0.02  # policy step, seconds (50 Hz)
VEL_EMA = 0.4  # weight of the newest angle change in the real hand's joint-speed filter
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

# Fingertip clearance (sim-to-real ablation, 2026-12-12). The tip sites sit at the centre of
# the 8 mm tip-pad spheres, so the gap to the floor is the site height minus the radius.
TIP_SITES = ("fingertip_index", "fingertip_middle", "fingertip_ring", "fingertip_thumb")
TIP_RADIUS = 0.008  # m
CLEAR_TARGET = 0.01  # m; a swinging tip at this height earns w_clearance per step
CLEAR_CAP = 0.015  # m; no extra pay above this
SWING_SPEED = 0.01  # m/s forward tip speed that counts as a swing
CONTACT_GAP = 0.002  # m; a tip this close to the floor counts as touching it
MAX_DELAY = 3  # policy steps of action delay the env can simulate
# Forward lean (IMU-frame gravity x) where w_pitch starts to cost; standing is about 0.34-0.39.
PITCH_MARGIN = 0.45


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
    actions: jax.Array  # (MAX_DELAY + 1, nu) recent policy actions, newest first
    servo: jax.Array  # servo positions after the speed limit, before backlash (rad)
    dr: dict[str, jax.Array]  # this episode's actuator and body randomization


# Per-step measurements for scoring any method, independent of the reward. Sum distance
# and palm_contact over an episode; average load; fell is 1 on the step the hand fell.
METRICS = ("distance", "palm_contact", "load", "fell")
# Reward terms, each also reported per step as metrics["r_<term>"] (not scores; for diagnosis).
REWARD_TERMS = ("progress", "alive", "upright", "action_rate", "torque", "palm", "clearance",
                "drag", "posture", "pitch")


class HandEnv:
    def __init__(self, command_range: tuple[float, float] = (TARGET_SPEED, TARGET_SPEED),
                 clock_hz: float | None = None, progress_cap: float = PROGRESS_CAP,
                 w_action_rate: float = W_ACTION_RATE, w_torque: float = W_TORQUE,
                 action_scale: float = ACTION_SCALE, w_clearance: float = 0.0,
                 w_drag: float = 0.0, delay: tuple[int, int] = (0, 0),
                 slew: tuple[float, float] | None = None,
                 backlash: tuple[float, float] = (0.0, 0.0),
                 mass: tuple[float, float] | None = None,
                 kp: tuple[float, float] | None = None,
                 jpos_noise: float = 0.0, imu_noise: float = 0.0,
                 w_posture: float = 0.0, settle_steps: int = 0,
                 friction: tuple[float, float] | None = None, com_shift: float = 0.0,
                 w_pitch: float = 0.0, force: tuple[float, float] | None = None,
                 sensor_shaft: bool = False, vel_from_angle: bool = False,
                 cpg_prior: dict | None = None) -> None:
        """command_range: speed commands (m/s) drawn uniformly at reset. The default is one
        fixed speed, so baselines without a command input are compared fairly.

        clock_hz: if set, the observation ends with sin and cos of a clock at this frequency
        (time since reset). A memoryless policy such as ARS's linear one can then produce a
        rhythm directly; the real hand can count time too.

        The rest are for the sim-to-real ablation; their defaults reproduce the env before it.
        action_scale: rad of servo travel for an action of 1.
        w_clearance: pay for a tip moving forward (a swing) while lifted off the floor, up to
        CLEAR_CAP; w_drag: penalty for a tip moving forward while touching the floor.
        Ranges below are drawn uniformly per episode, as (low, high):
        delay: policy steps between an action and the servo seeing it (integers, <= MAX_DELAY).
        slew: servo speed limit, rad per policy step.
        backlash: dead band width per joint (rad): the joint target only moves once the
        servo has taken up the slack.
        mass: total hand mass (kg), by scaling every body's mass and inertia.
        kp: servo position gain (N.m/rad), the same for all 8 servos.
        jpos_noise, imu_noise: uniform observation noise on joint angles (rad) and on the
        IMU's gravity, gyro and accelerometer readings.

        Real-hand additions (HandEnv v3, 2026-12-14), defaults off:
        settle_steps: policy steps the hand stands at home after reset, before step 0, so the
        first observation is a resting hand (~1 g) instead of the landing impact (~3.5 g),
        as on the real hand, which holds home for 10 steps before the policy starts.
        friction: sliding friction of every contact, drawn per episode. MuJoCo takes the
        larger of the two geoms' values, so the floor alone can't lower it (tips are 1.2).
        com_shift: palm centre-of-mass offset range (m), biased forward like the real hand.
        w_pitch: penalty on forward lean past PITCH_MARGIN (linear, so it bites early).
        force: servo torque limit as a fraction of the model's 0.18 N.m (supply sag, wear).
        sensor_shaft: observe the servo shaft angle (the real potentiometer, before the
        linkage slack) instead of the finger joint angle.
        vel_from_angle: joint speeds as the change in the joint angle reading since the last
        step (with its noise), smoothed by deploy_rl.py's EMA (VEL_EMA), as the real hand
        computes them, instead of the joint's own.

        cpg_prior: a cpg.py gait (pattern, freq, stroke, duty, side, bias) whose command is
        added to the policy's action every step, so the policy learns corrections on top of
        a walking gait (a residual policy; ARS's zero start is then exactly the gait)."""
        self.command_range = command_range
        self.clock_hz = clock_hz
        # Reward knobs; the defaults reproduce every run before 2026-12-10. Raising them gives a
        # gentler gait (slower, smoother, lower servo load) for the real hand.
        self.progress_cap = progress_cap
        self.w_action_rate = w_action_rate
        self.w_torque = w_torque
        self.action_scale = action_scale
        self.w_clearance, self.w_drag = w_clearance, w_drag
        assert 0 <= delay[0] <= delay[1] <= MAX_DELAY
        self.delay, self.slew, self.backlash = delay, slew, backlash
        self.mass, self.kp = mass, kp
        self.jpos_noise, self.imu_noise = jpos_noise, imu_noise
        # w_posture: penalty on the squared joint offset from home, so drifting into a braced
        # pose costs reward (ppo_v2.py). The default reproduces the earlier runs.
        self.w_posture = w_posture
        self.settle_steps, self.friction, self.com_shift = settle_steps, friction, com_shift
        self.w_pitch, self.force, self.sensor_shaft = w_pitch, force, sensor_shaft
        self.vel_from_angle = vel_from_angle
        self.cpg_prior = cpg_prior
        if cpg_prior:
            import cpg  # here, not at the top: cpg imports this module
            self._prior_params = {k: v[0] for k, v in cpg.to_params([cpg_prior]).items()}
            self._prior_at = cpg.policy_at
        model = mujoco.MjModel.from_xml_path(str(MJX_WORLD_PATH))
        self.model = model
        self.mx = mjx.put_model(model)
        self.substeps = round(CONTROL_DT / model.opt.timestep)

        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key(HOME_KEY).id)
        mujoco.mj_forward(model, data)
        self.home = mjx.put_data(model, data)
        self.imu_site = model.site("imu").id
        self.tip_sites = np.array([model.site(n).id for n in TIP_SITES])
        self.total_mass = float(model.body_mass.sum())
        self.palm_body = model.body(HAND_BODY).id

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
        # Separate streams so the reset noise above matches runs before randomization existed.
        k_dr, k_obs = jax.random.fold_in(key, 1), jax.random.fold_in(key, 2)
        qvel = self.home.qvel.at[self.root_dof:self.root_dof + 6].add(
            jax.random.uniform(k_vel, (6,), minval=-ROOT_VEL_NOISE, maxval=ROOT_VEL_NOISE))
        ctrl = self.home_ctrl + jax.random.uniform(
            k_ctrl, (self.action_size,), minval=-CTRL_NOISE, maxval=CTRL_NOISE)
        data = self.home.replace(qvel=qvel, ctrl=jnp.clip(ctrl, self.ctrl_low, self.ctrl_high))
        dr = self._draw_dr(k_dr)
        if self.settle_steps:
            # The reset noise goes in first, so the settle absorbs it and step 0 is at rest.
            mx = self._model(dr)
            data = jax.lax.fori_loop(0, self.settle_steps * self.substeps,
                                     lambda _, d: mjx.step(mx, d), data)
        else:
            data = mjx.forward(self.mx, data)
        command = jax.random.uniform(k_cmd, (), minval=self.command_range[0],
                                     maxval=self.command_range[1])
        action = jnp.zeros(self.action_size)
        return State(data=data,
                     obs=self._obs(data, action, command, jnp.zeros((), jnp.int32), k_obs,
                                   jnp.zeros(self.action_size)),
                     reward=jnp.zeros(()),
                     done=jnp.zeros((), bool), step=jnp.zeros((), jnp.int32),
                     last_action=action, command=command,
                     metrics={k: jnp.zeros(()) for k in (*METRICS, *(f"r_{t}" for t in REWARD_TERMS))},
                     key=key,
                     actions=jnp.zeros((MAX_DELAY + 1, self.action_size)), servo=data.ctrl,
                     dr=dr)

    def _draw_dr(self, key: jax.Array) -> dict[str, jax.Array]:
        k = jax.random.split(key, 5)
        u = lambda i, r, shape=(): jax.random.uniform(k[i], shape, minval=r[0], maxval=r[1])
        dr = {"delay": jax.random.randint(k[0], (), self.delay[0], self.delay[1] + 1),
              "slew": u(1, self.slew) if self.slew else jnp.asarray(jnp.inf),
              "backlash": u(2, self.backlash, (self.action_size,)),
              "mass_scale": u(3, self.mass) / self.total_mass if self.mass else jnp.ones(()),
              "kp": u(4, self.kp) if self.kp else jnp.asarray(self.model.actuator_gainprm[0, 0])}
        # v3 draws use their own stream, so the draws above match runs before v3.
        k3 = jax.random.split(jax.random.fold_in(key, 3), 3)
        if self.friction:
            dr["friction"] = jax.random.uniform(k3[0], (), minval=self.friction[0],
                                                maxval=self.friction[1])
        if self.com_shift:
            c = self.com_shift  # forward (+x) up to 1.25 c, back 0.6 c; sideways and up +-0.5/0.8 c
            dr["com_shift"] = jax.random.uniform(k3[1], (3,), minval=jnp.array([-0.6, -0.5, -0.8]) * c,
                                                 maxval=jnp.array([1.25, 0.5, 0.8]) * c)
        if self.force:
            dr["force"] = jax.random.uniform(k3[2], (self.action_size,), minval=self.force[0],
                                             maxval=self.force[1])
        return dr

    def _model(self, dr: dict[str, jax.Array]) -> mjx.Model:
        """The MJX model with this episode's mass and servo gain."""
        mx = self.mx
        if self.mass:
            mx = mx.replace(body_mass=mx.body_mass * dr["mass_scale"],
                            body_inertia=mx.body_inertia * dr["mass_scale"])
        if self.kp:
            mx = mx.replace(actuator_gainprm=mx.actuator_gainprm.at[:, 0].set(dr["kp"]),
                            actuator_biasprm=mx.actuator_biasprm.at[:, 1].set(-dr["kp"]))
        if self.friction:
            mx = mx.replace(geom_friction=mx.geom_friction.at[:, 0].set(dr["friction"]))
        if self.com_shift:
            mx = mx.replace(body_ipos=mx.body_ipos.at[self.palm_body].add(dr["com_shift"]))
        if self.force:
            mx = mx.replace(actuator_forcerange=mx.actuator_forcerange * dr["force"][:, None])
        return mx

    def step(self, state: State, action: jax.Array) -> State:
        action = jnp.clip(action, -1.0, 1.0)
        command = action
        if self.cpg_prior:
            # cpg.policy_at gives actions for ACTION_SCALE; rescale to this env's action scale.
            p = self._prior_params
            prior = self._prior_at(p, p["freq"] * state.step * CONTROL_DT) * ACTION_SCALE
            command = jnp.clip(action + prior / self.action_scale, -1.0, 1.0)
        # Actuator chain: delay, then the servo's speed limit, then backlash in the linkage.
        # With the defaults each stage passes the target through unchanged.
        dr = state.dr
        actions = jnp.concatenate([command[None], state.actions[:-1]])
        target = jnp.clip(self.home_ctrl + self.action_scale * actions[dr["delay"]],
                          self.ctrl_low, self.ctrl_high)
        servo = state.servo + jnp.clip(target - state.servo, -dr["slew"], dr["slew"])
        half = dr["backlash"] / 2
        ctrl = jnp.clip(state.data.ctrl, servo - half, servo + half)
        data = state.data.replace(ctrl=ctrl)
        mx = self._model(dr)
        data = jax.lax.fori_loop(0, self.substeps, lambda _, d: mjx.step(mx, d), data)

        s = data.sensordata
        up_z = s[self.s_up][2]
        palm_z = s[self.s_palm_pos][2]
        load = s[self.s_frc] / self.force_limit
        moved = jnp.dot(s[self.s_palm_pos][:2] - state.data.sensordata[self.s_palm_pos][:2], FORWARD)
        palm_contact = jnp.any(data._impl.contact.dist[self.palm_contacts] < 0)
        lean = -data.site_xmat[self.imu_site][2, 0]  # gravity x in IMU axes: forward lean

        fell = (palm_z < MIN_PALM_HEIGHT) | (up_z < MIN_UPRIGHT)
        diverged = ~jnp.all(jnp.isfinite(data.qpos))
        step = state.step + 1
        done = fell | diverged | (step >= EPISODE_STEPS)

        tip = data.site_xpos[self.tip_sites]
        clear = tip[:, 2] - TIP_RADIUS
        tip_vx = (tip[:, :2] - state.data.site_xpos[self.tip_sites][:, :2]) @ FORWARD / CONTROL_DT
        swing_clear = jnp.sum((tip_vx > SWING_SPEED) * jnp.clip(clear, 0, CLEAR_CAP)) / CLEAR_TARGET
        drag = jnp.sum((clear < CONTACT_GAP) * jnp.clip(tip_vx, 0, None)) / TARGET_SPEED

        cap = self.progress_cap * state.command
        progress = jnp.clip(moved / CONTROL_DT, -cap, cap) / state.command
        terms = {"progress": W_PROGRESS * progress,  # keys as REWARD_TERMS
                 "alive": W_ALIVE * ~fell,
                 "upright": W_UPRIGHT * up_z,
                 "action_rate": -self.w_action_rate * jnp.sum((action - state.last_action) ** 2),
                 "torque": -self.w_torque * jnp.sum(load ** 2),
                 "palm": -W_PALM * palm_contact,
                 "clearance": self.w_clearance * swing_clear,
                 "drag": -self.w_drag * drag,
                 "posture": -self.w_posture * jnp.sum((s[self.s_jpos] - self.home_ctrl) ** 2),
                 "pitch": -self.w_pitch * jnp.maximum(lean - PITCH_MARGIN, 0.0)}
        reward = sum(terms.values())
        reward = jnp.where(diverged, 0.0, reward)

        metrics = {"distance": jnp.where(diverged, 0.0, moved),
                   "palm_contact": palm_contact.astype(jnp.float32),
                   "load": jnp.mean(jnp.abs(load)),
                   "fell": (fell | diverged).astype(jnp.float32),
                   # Each reward term's share of this step's reward, for diagnosing training.
                   **{f"r_{k}": jnp.where(diverged, 0.0, v).astype(jnp.float32) for k, v in terms.items()}}
        metrics = {k: jnp.nan_to_num(v) for k, v in metrics.items()}

        key, k_obs = jax.random.split(state.key)
        obs = jnp.nan_to_num(self._obs(data, action, state.command, step, k_obs, servo - ctrl,
                                       state.obs[9:17], state.obs[17:25] / 0.1))  # last readings
        return State(data=data, obs=obs, reward=reward, done=done, step=step,
                     last_action=action, command=state.command, metrics=metrics,
                     key=key, actions=actions, servo=servo, dr=dr)

    def _obs(self, data: mjx.Data, action: jax.Array, command: jax.Array,
             step: jax.Array, key: jax.Array, slack: jax.Array,
             last_jpos: jax.Array | None = None, last_jvel: jax.Array | None = None) -> jax.Array:
        """What the real hand can sense (IMU, servo angles and speeds), the last action and
        the speed command. Gravity is in the IMU frame, as an IMU's orientation filter
        gives it; the world-frame up axis would leak the heading. slack is servo - ctrl, the
        linkage slack taken up: with sensor_shaft the joint angle reads the shaft (finger +
        slack), which also shows a stalled servo, as the real potentiometer does."""
        s = data.sensordata
        gravity = -data.site_xmat[self.imu_site][2]  # world -z in IMU axes
        clock = []
        if self.clock_hz:
            angle = 2 * jnp.pi * self.clock_hz * step * CONTROL_DT
            clock = [jnp.stack([jnp.sin(angle), jnp.cos(angle)])]
        k_imu, k_jpos = jax.random.split(key)
        imu = jnp.concatenate([gravity, s[self.s_gyro], s[self.s_acc] / 9.81])
        if self.imu_noise:
            imu += jax.random.uniform(k_imu, (9,), minval=-self.imu_noise, maxval=self.imu_noise)
        jpos = s[self.s_jpos] - self.home_ctrl + (slack if self.sensor_shaft else 0.0)
        if self.jpos_noise:
            jpos += jax.random.uniform(k_jpos, jpos.shape, minval=-self.jpos_noise,
                                       maxval=self.jpos_noise)
        jvel = s[self.s_jvel]
        if self.vel_from_angle and last_jpos is None:  # reset: no earlier reading, speed 0
            jvel = jnp.zeros_like(jpos)
        elif self.vel_from_angle:  # deploy_rl.py: EMA of the reading's change, last value in obs
            jvel = VEL_EMA * (jpos - last_jpos) / CONTROL_DT + (1 - VEL_EMA) * last_jvel
        return jnp.concatenate([
            imu,
            jpos,
            jvel * 0.1,
            action,
            command[None] / TARGET_SPEED,
            *clock,
        ])
