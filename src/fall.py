"""Drop the hand onto the floor in the MuJoCo viewer, with no finger commands."""

import time

import mujoco
import mujoco.viewer

from scene import HAND_JOINT, WORLD_PATH

START_DELAY = 1.0  # seconds to wait before the fall
EXTRA_HEIGHT = 0.2  # metres added above the model's starting height


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(WORLD_PATH))
    data = mujoco.MjData(model)
    data.joint(HAND_JOINT).qpos[2] += EXTRA_HEIGHT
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
