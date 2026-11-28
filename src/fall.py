"""Drop the palm-down hand in the MuJoCo viewer, with no finger commands."""

import pathlib
import time

import mujoco
import mujoco.viewer

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "world_palm_down.xml"
START_DELAY = 1.0  # seconds to wait before the fall
EXTRA_HEIGHT = 0.2  # metres added above the model's starting height


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    data.joint("hand_free").qpos[2] += EXTRA_HEIGHT
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.sync()
        time.sleep(START_DELAY)
        while viewer.is_running():
            start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, model.opt.timestep - (time.time() - start)))


if __name__ == "__main__":
    main()
