"""List the model's actuators and check that it stays stable without commands."""

import pathlib

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "world_palm_down.xml"
DURATION = 2.0  # seconds of simulated time


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    print("model:", MODEL_PATH.name)
    print("joints:", model.njnt, "actuators:", model.nu, "bodies:", model.nbody)

    print("\nactuators:")
    for i in range(model.nu):
        print(i, model.actuator(i).name)

    steps = round(DURATION / model.opt.timestep)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos)), "simulation diverged"

    # Read qpos by joint: free joints take 7 values and ball joints take 4,
    # so a joint's index is not its position in qpos.
    print(f"\njoint positions after {DURATION} s:")
    for i in range(model.njnt):
        joint = model.joint(i)
        name = joint.name or f"(unnamed joint {i}, body {model.body(joint.bodyid[0]).name})"
        print(f"{name}: {np.round(data.joint(i).qpos, 3)}")


if __name__ == "__main__":
    main()
