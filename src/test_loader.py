"""Check the hand model loads and that the "home" keyframe stands on its own."""

import mujoco
import numpy as np

from scene import HOME_KEY, WORLD_PATH

STAND_TIME = 5.0  # seconds to stand
MIN_PALM_HEIGHT = 0.05  # palm must stay this high above the floor, metres


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(WORLD_PATH))
    data = mujoco.MjData(model)
    print("model:", WORLD_PATH.name)
    print("joints:", model.njnt, "actuators:", model.nu, "bodies:", model.nbody,
          "sensors:", model.nsensor)

    mujoco.mj_resetDataKeyframe(model, data, model.key(HOME_KEY).id)
    while data.time < STAND_TIME:
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos)), "simulation diverged"
    assert not any(w.number for w in data.warning), "simulation warnings"

    height = data.sensor("palm_pos").data[2]
    print(f"palm height after {STAND_TIME} s: {height * 1000:.1f} mm")
    assert height > MIN_PALM_HEIGHT, "hand did not stay standing"
    print("OK")


if __name__ == "__main__":
    main()
