"""View or render a video of the best CPG gait from results/cpg.json in CPU MuJoCo.

    python src/view_cpg.py                     # interactive MuJoCo viewer
    python src/view_cpg.py --video results/cpg.mp4  # render 20 s MP4 video
"""

import argparse
import json
import os
import subprocess
import sys
import time

if "--video" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")

import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

from cpg import PATTERNS, RESULTS, policy
from hand_env import ACTION_SCALE, CONTROL_DT, EPISODE_STEPS
from scene import HOME_KEY, MJX_WORLD_PATH


def load_best_params() -> dict:
    g = json.loads((RESULTS / "cpg.json").read_text())["best"]["gait"]
    return {
        "phase": jnp.array(PATTERNS[g["pattern"]]),
        "freq": jnp.asarray(float(g["freq"])),
        "stroke": jnp.asarray(float(g["stroke"])),
        "duty": jnp.asarray(float(g["duty"])),
        "side": jnp.asarray(float(g["side"][0])),
        "side_lag": jnp.asarray(float(g["side"][1])),
        "bias": jnp.asarray(float(g["bias"])),
    }


def make_sim():
    model = mujoco.MjModel.from_xml_path(str(MJX_WORLD_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(HOME_KEY).id)
    mujoco.mj_forward(model, data)
    home_ctrl = data.ctrl.copy()
    substeps = round(CONTROL_DT / model.opt.timestep)
    return model, data, home_ctrl, substeps


def step_cpg(model, data, home_ctrl, substeps, params, step: int) -> None:
    act = np.asarray(policy(params, None, jnp.asarray(step)))
    data.ctrl[:] = np.clip(home_ctrl + ACTION_SCALE * act,
                           model.actuator_ctrlrange[:, 0],
                           model.actuator_ctrlrange[:, 1])
    for _ in range(substeps):
        mujoco.mj_step(model, data)


def render_video(out_path: str, seconds: float = 20.0, fps: int = 25) -> None:
    model, data, home_ctrl, substeps = make_sim()
    params = load_best_params()
    steps = int(round(seconds / CONTROL_DT))
    stride = max(1, round((1.0 / fps) / CONTROL_DT))

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 0.55
    cam.azimuth = 135.0
    cam.elevation = -22.0

    w, h = 640, 480
    renderer = mujoco.Renderer(model, height=h, width=w)
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for step in range(steps):
            if step % stride == 0:
                palm = data.sensor("palm_pos").data
                cam.lookat[:] = [palm[0], palm[1], 0.06]
                renderer.update_scene(data, camera=cam)
                proc.stdin.write(renderer.render().tobytes())
            step_cpg(model, data, home_ctrl, substeps, params, step)
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(proc.stderr.read().decode())
    finally:
        renderer.close()


def run_viewer() -> None:
    model, data, home_ctrl, substeps = make_sim()
    params = load_best_params()
    step = 0
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.sync()
        while viewer.is_running():
            start = time.time()
            step_cpg(model, data, home_ctrl, substeps, params, step)
            step = (step + 1) % EPISODE_STEPS
            viewer.sync()
            time.sleep(max(0.0, CONTROL_DT - (time.time() - start)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=str, default=None, help="Render MP4 to this path")
    args = ap.parse_args()
    if args.video:
        render_video(args.video)
        print(f"saved {args.video}")
    else:
        run_viewer()


if __name__ == "__main__":
    main()
