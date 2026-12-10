"""python src/finger_lift_video.py

Videos of the fingers curled past the training limit (±0.5 rad) to ±1.0 rad.

air:   hand pinned 15 cm up, floor contacts off; each finger in turn curls to -1.0 rad
       (lift + forward), back, to +1.0 rad, back. Side view.
floor: hand standing; each finger in turn curls to -1.0 rad (lift) and back, to see whether
       the other three hold the hand up.
"""

import os
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from scene import HAND_JOINT, HOME_KEY, MJX_WORLD_PATH

from cpg import RESULTS

OUT = str(RESULTS)
FPS, W, H = 30, 640, 480


def smooth(t):  # 0 -> 1 -> 0 over t in [0, 1], with zero speed at the ends
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.clip(t, 0, 1))


def make(contacts: bool):
    m = mujoco.MjModel.from_xml_path(str(MJX_WORLD_PATH))
    if not contacts:
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key(HOME_KEY).id)
    mujoco.mj_forward(m, d)
    return m, d, d.ctrl.copy()


def record(name, contacts, curl_at, seconds, cam_setup, pin=False):
    m, d, home = make(contacts)
    ja = m.jnt_qposadr[m.joint(HAND_JOINT).id]
    va = m.jnt_dofadr[m.joint(HAND_JOINT).id]
    root = d.qpos[ja:ja + 7].copy()
    root[2] += 0.15
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_setup(cam)
    r = mujoco.Renderer(m, height=H, width=W)
    path = f"{OUT}/{name}.mp4"
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-s", f"{W}x{H}",
         "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-", "-vcodec", "libx264",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    per_frame = round(1 / FPS / m.opt.timestep)
    for f in range(int(seconds * FPS)):
        t = f / FPS
        c = home.copy()
        for finger, a in curl_at(t):
            c[2 * finger] += a
            c[2 * finger + 1] -= a
        d.ctrl[:] = np.clip(c, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
        for _ in range(per_frame):
            if pin:
                d.qpos[ja:ja + 7] = root
                d.qvel[va:va + 6] = 0
            mujoco.mj_step(m, d)
        palm = d.sensor("palm_pos").data
        cam.lookat[:] = [palm[0], palm[1], palm[2] - 0.03 if pin else 0.05]
        r.update_scene(d, camera=cam)
        proc.stdin.write(r.render().tobytes())
    proc.stdin.close()
    proc.wait()
    r.close()
    print("saved", path)


def air_curl(t):  # 4 fingers x 4 s: 0 -> -1 -> 0 -> +1 -> 0
    finger, u = int(t // 4), (t % 4) / 4
    if finger > 3:
        return []
    a = -smooth(u * 2) if u < 0.5 else smooth(u * 2 - 1)
    return [(finger, a)]


def floor_curl(t):  # 1 s settle, then 4 fingers x 3 s: lift to -1.0 rad and back
    t -= 1.0
    if t < 0 or t >= 12:
        return []
    return [(int(t // 3), -smooth((t % 3) / 3))]


def air_cam(c):
    c.distance, c.azimuth, c.elevation = 0.45, 90.0, -8.0


def floor_cam(c):
    c.distance, c.azimuth, c.elevation = 0.5, 135.0, -18.0


record("finger_lift_air", False, air_curl, 16.5, air_cam, pin=True)
record("finger_lift_floor", True, floor_curl, 13.5, floor_cam)
