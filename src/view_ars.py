"""Render a 20 s video of a trained ARS policy, and print how its servo commands move.

The episode runs in MJX (the same env it was trained and scored in); the frames are drawn
afterwards with CPU MuJoCo from the recorded joint positions.

    python view_ars.py ars_noclock          # reads results/ars_noclock.json and _params.npz
"""

import argparse
import json
import os
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from cpg import RESULTS
from evaluate_sim2real import ideal_kwargs
from hand_env import CONTROL_DT, EPISODE_STEPS, HandEnv
from scene import MJX_WORLD_PATH


def rollout(name: str):
    settings = json.loads((RESULTS / f"{name}.json").read_text())["settings"]
    p = np.load(RESULTS / f"{name}_params.npz")
    w, mean, std = (jnp.asarray(p[k]) for k in ("weights", "mean", "std"))
    env = HandEnv(**ideal_kwargs(settings))  # reward settings don't affect the rollout

    def body(st, _):
        act = jnp.clip(((st.obs - mean) / std) @ w, -1.0, 1.0)
        st = env.step(st, act)
        return st, (st.data.qpos, act)

    _, (qpos, acts) = jax.jit(lambda k: jax.lax.scan(body, env.reset(k), None,
                                                     length=EPISODE_STEPS))(jax.random.PRNGKey(0))
    return np.asarray(qpos), np.asarray(acts)


def action_report(acts: np.ndarray) -> None:
    """Dominant frequency and step-to-step change of the servo commands."""
    freqs = np.fft.rfftfreq(len(acts), CONTROL_DT)
    spec = np.abs(np.fft.rfft(acts - acts.mean(0), axis=0)).mean(1)
    top = freqs[np.argsort(spec[1:])[::-1][:3] + 1]
    print(f"action: mean |a| {np.abs(acts).mean():.2f}, at the ±1 limit "
          f"{(np.abs(acts) > 0.99).mean():.0%} of the time, mean |Δa| per step "
          f"{np.abs(np.diff(acts, axis=0)).mean():.3f}; strongest frequencies "
          f"{', '.join(f'{f:.2f} Hz' for f in top)}")


def render(qpos: np.ndarray, out: str, fps: int = 25) -> None:
    model = mujoco.MjModel.from_xml_path(str(MJX_WORLD_PATH))
    data = mujoco.MjData(model)
    w, h = 640, 480
    renderer = mujoco.Renderer(model, height=h, width=w)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 0.55, 135.0, -22.0
    stride = max(1, round(1 / fps / CONTROL_DT))
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-vcodec", "libx264",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for q in qpos[::stride]:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        palm = data.sensor("palm_pos").data
        cam.lookat[:] = [palm[0], palm[1], 0.06]
        renderer.update_scene(data, camera=cam)
        proc.stdin.write(renderer.render().tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    renderer.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    args = ap.parse_args()
    qpos, acts = rollout(args.name)
    action_report(acts)
    out = str(RESULTS / f"{args.name}.mp4")
    render(qpos, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
