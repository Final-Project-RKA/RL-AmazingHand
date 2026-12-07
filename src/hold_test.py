"""Test whether the motors can hold the hand up while it stands on its fingers.

The fingers move to a standing pose while the hand is in the air, then the hand is
released just above the table. The test repeats for several total hand masses,
because the palm's mass in the model (0.312 kg) is an estimate.

By default the hand is kept level and can only move up and down, which tests motor
strength alone. With --free it can also tip and slide, which tests balance too.
"""

import argparse
import pathlib
import time

import mujoco
import mujoco.viewer
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "world_palm_down.xml"

MASSES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]  # total hand mass, kg
FLEX = 1.0  # standing pose: motor1 = +FLEX, motor2 = -FLEX on every finger, rad
POSE_TIME = 1.5  # seconds to move into the pose, with the hand held in the air
HOLD_TIME = 5.0  # seconds to stand after release
TABLE_TOP = 0.015  # from the table in world_palm_down.xml, metres
AIR_HEIGHT = 0.3  # root height while posing, metres

def load_model(total_mass: float, free: bool) -> mujoco.MjModel:
    """Load the scene, scaling the palm's mass so the hand weighs total_mass."""
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    model = spec.compile()
    root = model.body("r_wrist_interface").id
    other = model.body_subtreemass[root] - model.body_mass[root]
    palm_mass = total_mass - other
    if palm_mass <= 0:
        raise SystemExit(f"mass must be above {other:.3f} kg (the fingers alone)")

    # Keep the model's centre of mass and scale its inertia with the mass.
    body = spec.body("r_wrist_interface")
    body.inertia = body.inertia * palm_mass / body.mass
    body.mass = palm_mass

    if not free:
        spec.delete(spec.joint("root"))
        # The root body is rotated, so its local -X axis is world up.
        joint = body.add_joint(name="root", type=mujoco.mjtJoint.mjJNT_SLIDE,
                               axis=[-1, 0, 0])
        joint.limited = False
        joint.armature = 0
        joint.frictionloss = 0
        joint.damping = np.zeros_like(joint.damping)
    return spec.compile()


def lowest_point(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Height of the lowest point on the hand's colliding shapes."""
    hand = model.body("r_wrist_interface").id
    heights = []
    for i in range(model.ngeom):
        if model.body_rootid[model.geom_bodyid[i]] != hand:
            continue
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        rot = data.geom_xmat[i].reshape(3, 3)
        size = model.geom_size[i]
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE:
            reach = size[0]
        elif model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            reach = size[0] + size[1] * abs(rot[2, 2])
        else:  # box
            reach = np.abs(rot[2]) @ size
        heights.append(data.geom_xpos[i][2] - reach)
    return min(heights)


def prepare(model: mujoco.MjModel, flex: float) -> mujoco.MjData:
    """Pose the fingers in the air, then place the hand just above the table."""
    data = mujoco.MjData(model)
    hand = data.joint("root")
    height = 2 if len(hand.qpos) == 7 else 0  # free joint or vertical slide
    hand.qpos[height] += AIR_HEIGHT
    air_pose = hand.qpos.copy()
    target = np.array([flex, -flex] * (model.nu // 2))

    steps = round(POSE_TIME / model.opt.timestep)
    for step in range(steps):
        data.ctrl[:] = target * min(1.0, 2 * step / steps)
        mujoco.mj_step(model, data)
        hand.qpos[:] = air_pose  # hold the hand still while the fingers move
        hand.qvel[:] = 0.0

    mujoco.mj_forward(model, data)
    hand.qpos[height] -= lowest_point(model, data) - TABLE_TOP - 0.001
    data.qvel[:] = 0.0
    data.time = 0.0
    mujoco.mj_forward(model, data)
    return data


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
        "clearance": (bottom - TABLE_TOP) * 1000,
        "tilt": np.degrees(np.arccos(np.clip(-rot[2, 0], -1, 1))),
        "load": mean_load.max() * 100,
        "saturated": int((mean_load > 0.99).sum()),
        "error": np.degrees(np.mean(error, axis=0).max()),
        "touching": np.mean(touching) > 0.5,
        "speed": np.linalg.norm(data.joint("root").qvel[:3]),  # or the slide speed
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
    parser.add_argument("--flex", type=float, default=FLEX,
                        help="standing pose in radians")
    parser.add_argument("--free", action="store_true",
                        help="let the hand tip and slide")
    parser.add_argument("--view", action="store_true",
                        help="watch the first mass in the viewer")
    args = parser.parse_args()

    if args.view:
        model = load_model(args.mass[0], args.free)
        show(model, prepare(model, args.flex))
        return

    print("mass_kg  palm_gap_mm  tilt_deg  max_load_%  motors_maxed  max_error_deg  result")
    for mass in args.mass:
        model = load_model(mass, args.free)
        r = measure(model, prepare(model, args.flex))
        if r["warnings"]:
            result = "UNSTABLE SIM"
        elif r["touching"]:
            result = "PALM ON TABLE"
        elif r["speed"] > 0.005:
            result = "STILL MOVING"
        else:
            result = "HOLDS"
        print(f"{mass:7.3f}  {r['clearance']:11.1f}  {r['tilt']:8.1f}  {r['load']:10.0f}"
              f"  {r['saturated']:12d}  {r['error']:13.1f}  {result}")


if __name__ == "__main__":
    main()
