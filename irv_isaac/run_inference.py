"""Pi0.5 inference test in the edited scene: N episodes, success rate, videos, and the rollouts saved as demos.

    <isaac python> irv_isaac/run_inference.py --project default --out data/projects/default/vla_runs/<run> --headless

The Pi0.5 server must already listen on --server (the GUI starts it from the chosen checkpoint).
The rollouts (episode_XXX.npz) are what the teacher learns from: teacher_obs + rl_action (behaviour cloning) and
ctrl_joint_pos (the imitation reward's reference trajectory).
"""
import time

from common import ROOT, load, parser, start_app, write_json  # noqa: F401

ap = parser("Pi0.5 inference test")
ap.add_argument("--checkpoint", default="")
ap.add_argument("--server", default="")
ap.add_argument("--episodes", type=int, default=0)
args, app = start_app(ap, cameras=True)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from pathlib import Path  # noqa: E402

from irv.vla import openpi_bridge as ob  # noqa: E402
from irv_isaac import labcompat as lc  # noqa: E402
from irv_isaac.pick_place_env import make_env  # noqa: E402

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
task, info = load(args.project)
vla = task["vla"]
ckpt = args.checkpoint or vla.get("checkpoint", "")
episodes = args.episodes or int(vla.get("episodes", 5))
status = {"state": "starting", "checkpoint": ckpt, "episodes": [], "started": time.time()}
write_json(out / "summary.json", status)

try:
    # The GUI starts openpi's server on the host (irv.jobs) and passes --server, so this also works from the
    # Isaac Lab docker image, which has no openpi environment.
    server = args.server or vla["server"]
    status["server"] = server
    client = ob.Pi05Client(vla, server)
    status["server_metadata"] = {k: v for k, v in client.meta.items() if isinstance(v, (str, int, float, list))}
    cams = [c for c in set(vla.get("image_keys", {}).values()) if task["cameras"].get(c, {}).get("enabled", True)]
    env = make_env(task, info, control="vla_absolute", cameras=cams, num_envs=1)
    prompt = client.prompt(task["task_text"])
    status.update(state="running", prompt=prompt, vla_joints=env.vla_names, cameras=cams)
    write_json(out / "summary.json", status)
    try:
        import imageio.v2 as imageio
    except ImportError:
        imageio = None
    obs, _ = env.reset()
    for ep in range(episodes):
        rec = {"teacher_obs": [], "rl_action": [], "ctrl_joint_pos": [], "vla_action": []}
        frames = []
        queue = []
        done = False
        steps = 0
        t0 = time.time()
        while not done:
            q = lc.T(env.robot.data.joint_pos)[0]
            state = q[env.vla_ids].cpu().numpy()
            imgs = {n: im[0].cpu().numpy().astype(np.uint8) for n, im in obs.get("images", {}).items()}
            if not queue:
                chunk = client.infer(imgs, state, prompt)
                queue = list(ob.chunk_to_targets(chunk, state, vla.get("action", "absolute"), int(vla.get("action_steps", 8))))
            tgt = torch.tensor(queue.pop(0), device=env.device).unsqueeze(0)
            rec["teacher_obs"].append(obs["teacher"][0].cpu().numpy())
            rec["ctrl_joint_pos"].append(q[env.ctrl_ids].cpu().numpy())
            full = env.q_target.clone()
            full[:, env.vla_ids] = tgt
            rec["rl_action"].append(env.rl_from_targets(full[:, env.ctrl_ids])[0].cpu().numpy())
            rec["vla_action"].append(tgt[0].cpu().numpy())
            if vla.get("record_video", True) and imgs and steps % 2 == 0:
                frames.append(next(iter(imgs.values())))
            obs, r, term, trunc, _ = env.step(tgt)
            done = bool(term[0] or trunc[0])
            steps += 1
        succ = bool(env.last_success[0])
        np.savez_compressed(out / f"episode_{ep:03d}.npz", success=succ, **{k: np.stack(v) for k, v in rec.items()})
        vid = None
        if frames and imageio is not None:
            vid = f"episode_{ep:03d}.mp4"
            try:
                imageio.mimsave(out / vid, frames, fps=max(1, task["sim"]["control_hz"] // 2))
            except Exception:  # noqa: BLE001 - no ffmpeg plugin: keep a few stills instead
                vid = None
                for i, fr in enumerate(frames[:: max(1, len(frames) // 6)]):
                    imageio.imwrite(out / f"episode_{ep:03d}_{i}.png", fr)
        status["episodes"].append({"episode": ep, "success": succ, "steps": steps, "seconds": round(time.time() - t0, 1),
                                   "video": vid})
        status["success_rate"] = sum(e["success"] for e in status["episodes"]) / len(status["episodes"])
        write_json(out / "summary.json", status)
        print(f"episode {ep}: {'성공' if succ else '실패'} ({steps} steps)", flush=True)
    status["state"] = "done"
except SystemExit as e:
    status.update(state="failed", error=str(e))
    raise
except Exception as e:  # noqa: BLE001
    status.update(state="failed", error=f"{type(e).__name__}: {e}")
    raise
finally:
    status["finished"] = time.time()
    write_json(out / "summary.json", status)
    app.close()
