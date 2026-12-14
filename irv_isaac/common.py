"""Shared start-up for the Isaac Sim scripts: repository on sys.path, task + scene_info, Isaac Sim app."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from irv import config, paths, urdf  # noqa: E402


def parser(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--project", default="default")
    ap.add_argument("--out", required=True, help="output folder (the GUI makes data/projects/<p>/<kind>/<run>)")
    return ap


def start_app(ap, cameras=False):
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    if cameras:
        args.enable_cameras = True
    app = AppLauncher(args).app
    return args, app


def load(project):
    task = config.load(project)
    f = paths.project_dir(project) / "scene" / "scene_info.json"
    if not f.is_file():
        raise SystemExit("장면을 아직 만들지 않았습니다: GUI의 '장면 만들기'를 먼저 누르세요.")
    info = json.loads(f.read_text("utf-8"))
    r2s = paths.real_to_sim_dir(task["scene"]["real_to_sim_dir"])
    u = (r2s / task["scene"]["robot_urdf"]) if r2s else None
    task["_joint_table"] = urdf.joints(u) if u and u.is_file() else []
    return task, info


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf-8")
    tmp.replace(path)
