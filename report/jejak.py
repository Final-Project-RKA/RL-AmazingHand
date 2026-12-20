"""Rekam jejak satu episode per kebijakan dan render bingkai simulasi untuk gambar naskah.

    uv run python report/jejak.py
"""
import json, os, pathlib, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import jax, jax.numpy as jnp, mujoco
import evaluate_sim2real as es
from hand_env import ACTION_SCALE, CONTROL_DT, EPISODE_STEPS, HandEnv
from scene import HAND_JOINT, HOME_KEY, MJX_WORLD_PATH

OUT = pathlib.Path(__file__).parent / "data"


def trace(name, cond, n=1000):
    settings, policy, params = es.load(name)
    env = HandEnv(**{**es.ideal_kwargs(settings), **es.CONDITIONS[cond]})
    p0 = jax.tree.map(lambda x: x[0], params)
    key = jax.random.split(jax.random.PRNGKey(es.EVAL_KEY), es.EPISODES)[0]

    def body(st, _):
        a = jnp.clip(policy(p0, st.obs, st.step), -1, 1)
        st2 = env.step(st, a)
        s = st2.data.sensordata
        return st2, {"qpos": st2.data.qpos, "policy": env.action_scale * a,
                     "cmd": env.action_scale * st2.actions[0], "servo": st2.servo - env.home_ctrl,
                     "target": st2.data.ctrl - env.home_ctrl, "joint": s[env.s_jpos] - env.home_ctrl,
                     "palm": s[env.s_palm_pos], "clear": st2.data.site_xpos[env.tip_sites][:, 2] - es.TIP_RADIUS,
                     "load": s[env.s_frc] / env.force_limit, "fell": st2.metrics["fell"]}

    f = jax.jit(lambda k: jax.lax.scan(body, env.reset(k), None, length=n)[1])
    r = {k: np.asarray(v) for k, v in f(key).items()}
    print(name, cond, "jarak", r["palm"][-1, 0] - r["palm"][0, 0], "jatuh", r["fell"].max(), flush=True)
    return r


if __name__ == "__main__":
    out = {}
    for tag, name, cond in [("cpg_ideal", "cpg", "ideal"), ("ars_ideal", "ars_gentle", "ideal"),
                            ("ppo2_ideal", "ppo_v2_best", "ideal"), ("ppo2_proxy", "ppo_v2_best", "proxy"),
                            ("arsres_hard", "ars_v3_robust_s0", "proxy_hard"),
                            ("ppo3_hard", "ppo_v3/v3_speed_robust_best", "proxy_hard"),
                            ("ppo3_v3", "ppo_v3/v3_speed_robust_best", "proxy_v3")]:
        for k, v in trace(name, cond).items():
            out[f"{tag}/{k}"] = v
        np.savez_compressed(OUT / "jejak.npz", **out)
    print("SELESAI")
