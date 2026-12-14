"""Teacher or student training in the edited scene.

    <isaac python> irv_isaac/train.py --project default --stage teacher --out data/projects/default/rl/<run> \
        --demos data/projects/default/vla_runs/<run> [--demos ...] --headless
    <isaac python> irv_isaac/train.py --project default --stage student --teacher <run>/teacher_best.pt --out ... --headless
"""
from common import load, parser, start_app, write_json

ap = parser("teacher-student RL")
ap.add_argument("--stage", choices=("teacher", "student"), required=True)
ap.add_argument("--demos", action="append", default=[])
ap.add_argument("--teacher", default="")
ap.add_argument("--init", default="", help="continue from a checkpoint")
args, app = start_app(ap)

import time  # noqa: E402
from pathlib import Path  # noqa: E402

from irv.rl import teacher_student as ts  # noqa: E402
from irv_isaac.pick_place_env import VecEnv, make_env  # noqa: E402

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
task, info = load(args.project)
st = {"state": "running", "stage": args.stage, "started": time.time(), "demos": args.demos, "teacher": args.teacher}
write_json(out / "status.json", st)
try:
    sc = task["rl"][args.stage]
    if args.stage == "student" and task["rl"]["student"].get("obs") == "image":
        raise SystemExit("image student는 아직 준비 중입니다: obs=proprio_noisy_object를 쓰세요.")
    env = VecEnv(make_env(task, info, control="rl", num_envs=sc["num_envs"], demo_dirs=args.demos))
    if args.stage == "teacher":
        best = ts.train_teacher(env, task, out, init=args.init or None)
    else:
        if not args.teacher:
            raise SystemExit("--teacher 체크포인트가 필요합니다.")
        best = ts.train_student(env, args.teacher, task, out)
    st.update(state="done", best=str(best))
except Exception as e:  # noqa: BLE001
    st.update(state="failed", error=f"{type(e).__name__}: {e}")
    raise
finally:
    st["finished"] = time.time()
    write_json(out / "status.json", st)
    app.close()
