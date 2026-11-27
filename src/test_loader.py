"""Load and sanity-check the palm-down Amazing Hand model."""

import pathlib

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "RL-Assets-2026" / "amazing_hand_palm_down.xml"


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    print("model:", MODEL_PATH.name)
    print("joints:", model.njnt, "actuators:", model.nu, "bodies:", model.nbody)

    palm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "palm_col")
    normal = data.geom_xmat[palm].reshape(3, 3)[:, 0]
    print("palm normal:", np.round(normal, 3), "(expected [0 0 -1])")
    assert np.allclose(normal, [0, 0, -1], atol=1e-3), "palm is not facing down"

    for _ in range(1000):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos)), "simulation diverged"
    print("1000 steps: OK")


if __name__ == "__main__":
    main()
