"""Watch a trained teacher or student in the scene (window or WebRTC stream like Real_to_sim's viewer).

    <isaac python> irv_isaac/play.py --project default --policy <run>/student_best.pt --out <run>/play [--episodes 5]
"""
from common import load, parser, start_app, write_json

ap = parser("play a trained policy")
ap.add_argument("--policy", required=True)
ap.add_argument("--episodes", type=int, default=5)
args, app = start_app(ap)

import torch  # noqa: E402

from irv.rl.teacher_student import load_policy  # noqa: E402
from irv_isaac.pick_place_env import VecEnv, make_env  # noqa: E402

task, info = load(args.project)
env = VecEnv(make_env(task, info, control="rl", num_envs=1))
pol, ck = load_policy(args.policy, env.device)
key = ck.get("obs_key", "student")
obs = env.reset()
res = []
while len(res) < args.episodes and app.is_running():
    with torch.no_grad():
        a = pol.mean_action(obs[key])
    obs, r, done, inf = env.step(a.clamp(-1, 1))
    if bool(done[0]):
        res.append(bool(inf["success"][0]))
        print(f"episode {len(res) - 1}: {'성공' if res[-1] else '실패'}", flush=True)
write_json(f"{args.out}/play.json", {"policy": args.policy, "success": res,
                                      "success_rate": sum(res) / max(len(res), 1)})
app.close()
