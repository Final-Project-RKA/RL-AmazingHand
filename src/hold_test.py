"""Test whether the motors can hold the hand up in the "home" standing pose.

The hand starts from the "home" keyframe and stands for a few seconds. The test
repeats for several total hand masses, because the palm's mass in the model is an
estimate.

By default the hand keeps its starting orientation and can only move up and down,
which tests motor strength alone. With --free it can also tip and slide, which tests
balance too.
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from scene import HAND_BODY, HAND_JOINT, HOME_KEY, WORLD_PATH

MASSES = [0.2, 0.3, 0.4, 0.5, 0.7, 1.0]  # total hand mass, kg
HOLD_TIME = 5.0  # seconds to stand
FLOOR = 0.0  # floor height, metres


def load(total_mass: float, free: bool) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load the scene in the home pose, scaling the palm so the hand weighs total_mass."""
    spec = mujoco.MjSpec.from_file(str(WORLD_PATH))
    model = spec.compile()
    key = model.key(HOME_KEY)
    root = model.body(HAND_BODY).id
    other = model.body_subtreemass[root] - model.body_mass[root]
    palm_mass = total_mass - other
    if palm_mass <= 0:
        raise SystemExit(f"mass must be above {other:.3f} kg (the fingers alone)")

    # Keep the model's centre of mass and scale its inertia with the mass.
    body = spec.body(HAND_BODY)
    body.inertia = body.inertia * palm_mass / body.mass
    body.mass = palm_mass

    qpos = key.qpos.copy()
    if not free:
        # Fix the hand at its home orientation and let it slide along world up.
        body.pos = qpos[:3]
        body.quat = qpos[3:7]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, qpos[3:7])
        spec.delete(spec.joint(HAND_JOINT))
        joint = body.add_joint(name=HAND_JOINT, type=mujoco.mjtJoint.mjJNT_SLIDE,
                               axis=rot.reshape(3, 3).T @ [0, 0, 1])
        joint.limited = False
        joint.armature = 0
        joint.frictionloss = 0
        joint.damping = np.zeros_like(joint.damping)
        spec.delete(spec.key(HOME_KEY))  # its qpos no longer fits
        qpos = np.concatenate([[0.0], qpos[7:]])

    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.ctrl[:] = key.ctrl
    mujoco.mj_forward(model, data)
    return model, data


def measure(model: mujoco.MjModel, data: mujoco.MjData) -> dict:
    """Simulate the stand and measure the palm and motors over the last second."""
    palm = model.geom("palm_col").id
    motor_joints = model.actuator_trnid[:, 0]
    limit = model.actuator_forcerange[:, 1]
    load, error, touching = [], [], []

    while data.time < HOLD_TIME:
        mujoco.mj_step(model, data)
        if data.time >= HOLD_TIME - 1.0:
            angles = data.qpos[model.jnt_qposadr[motor_joints]]
            load.append(np.abs(data.actuator_force) / limit)
            error.append(np.abs(data.ctrl - angles))
            touching.append(any(palm in (c.geom1, c.geom2) for c in data.contact))

    mujoco.mj_forward(model, data)
    rot = data.geom_xmat[palm].reshape(3, 3)
    bottom = data.geom_xpos[palm][2] - np.abs(rot[2]) @ model.geom_size[palm]
    mean_load = np.mean(load, axis=0)
    return {
        "clearance": (bottom - FLOOR) * 1000,
        "tilt": np.degrees(np.arccos(np.clip(data.sensor("imu_up").data[2], -1, 1))),
        "load": mean_load.max() * 100,
        "saturated": int((mean_load > 0.99).sum()),
        "error": np.degrees(np.mean(error, axis=0).max()),
        "touching": np.mean(touching) > 0.5,
        "speed": np.linalg.norm(data.joint(HAND_JOINT).qvel[:3]),  # or the slide speed
        "warnings": sum(w.number for w in data.warning),
    }


def show(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.sync()
        time.sleep(1.0)
        while viewer.is_running():
            start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, model.opt.timestep - (time.time() - start)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mass", type=float, nargs="+", default=MASSES,
                        help="total hand mass in kg (one or more)")
    parser.add_argument("--free", action="store_true",
                        help="let the hand tip and slide")
    parser.add_argument("--view", action="store_true",
                        help="watch the first mass in the viewer")
    args = parser.parse_args()

    if args.view:
        show(*load(args.mass[0], args.free))
        return

    print("mass_kg  palm_gap_mm  tilt_deg  max_load_%  motors_maxed  max_error_deg  result")
    for mass in args.mass:
        r = measure(*load(mass, args.free))
        if r["warnings"]:
            result = "UNSTABLE SIM"
        elif r["touching"]:
            result = "PALM ON FLOOR"
        elif r["speed"] > 0.005:
            result = "STILL MOVING"
        else:
            result = "HOLDS"
        print(f"{mass:7.3f}  {r['clearance']:11.1f}  {r['tilt']:8.1f}  {r['load']:10.0f}"
              f"  {r['saturated']:12d}  {r['error']:13.1f}  {result}")


if __name__ == "__main__":
    main()
