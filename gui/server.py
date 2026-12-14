#!/usr/bin/env python3
"""VLA RL GUI: Real_to_sim scene -> robot pose / joints / objects -> Pi0.5 inference test -> teacher-student RL.

Run:  bash scripts/run_gui.sh      -> http://127.0.0.1:7893/
Binds 127.0.0.1 only (same rules as Real_to_sim's GUI: Host check, JSON POST only).
"""
import argparse
import json
import mimetypes
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from irv import claude_assist, config, isaac_runtime, jobs, paths, reward, roles, urdf  # noqa: E402
from irv.vla import openpi_bridge as ob  # noqa: E402

HERE = Path(__file__).resolve().parent
SETTINGS_FILE = paths.DATA / "settings.json"
DEFAULT_SETTINGS = {"isaac_runtime": "auto", "isaaclab_root": "", "isaac_image": "", "isaac_python": "", "project": "default"}
APP = {"mgr": None, "settings": None, "inspect": {}}
LOCK = threading.RLock()


def load_settings():
    s = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.is_file():
        try:
            s.update({k: v for k, v in json.loads(SETTINGS_FILE.read_text("utf-8")).items() if k in DEFAULT_SETTINGS})
        except ValueError:
            pass
    return s


def save_settings(new):
    s = load_settings()
    for k, v in new.items():
        if k in DEFAULT_SETTINGS:
            if k == "isaac_runtime" and v not in ("auto", "isaac62", "local", "docker", "python"):
                raise ValueError("isaac_runtime")
            s[k] = str(v).strip()
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(s, indent=1), "utf-8")
    APP["settings"] = s
    return s


def project():
    return APP["settings"].get("project") or "default"


def task():
    return config.load(project())


def joint_table(t):
    r2s = paths.real_to_sim_dir(t["scene"]["real_to_sim_dir"])
    u = (r2s / t["scene"]["robot_urdf"]) if r2s else None
    return urdf.joints(u) if u and u.is_file() else []


def scene_info():
    f = paths.project_dir(project()) / "scene" / "scene_info.json"
    if f.is_file():
        try:
            return json.loads(f.read_text("utf-8"))
        except ValueError:
            return None
    return None


def inspect_scene(usd, robot_prim):
    p = subprocess.run([jobs.usd_python(), "-m", "irv.scene_edit", "inspect", usd, "--robot", robot_prim], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip().splitlines()[-1] if (p.stderr or p.stdout).strip() else "inspect 실패")
    info = json.loads(p.stdout)
    loc = roles.local(info)
    out = {"robot": info["robot"], "prims": info["prims"], "roles_local": loc, "usd": usd,
           "up_axis": info["up_axis"], "meters_per_unit": info["meters_per_unit"]}
    d = paths.project_dir(project()) / "scene"
    d.mkdir(parents=True, exist_ok=True)
    (d / "inspect.json").write_text(json.dumps(out, ensure_ascii=False), "utf-8")
    return out


def cached_inspect():
    f = paths.project_dir(project()) / "scene" / "inspect.json"
    if f.is_file():
        try:
            return json.loads(f.read_text("utf-8"))
        except ValueError:
            pass
    return None


def state():
    t = task()
    r2s = paths.real_to_sim_dir(t["scene"]["real_to_sim_dir"])
    try:
        rt = isaac_runtime.detect({**APP["settings"], "real_to_sim_dir": t["scene"]["real_to_sim_dir"]})
    except Exception as e:  # noqa: BLE001
        rt = {"mode": "none", "error": str(e)}
    return {
        "settings": APP["settings"], "task": t, "real_to_sim": str(r2s) if r2s else "",
        "scenes": paths.list_scenes(r2s), "inspect": cached_inspect(), "scene_info": scene_info(),
        "joints": joint_table(t), "checkpoints": ob.find_checkpoints(t["vla"].get("checkpoint_roots", [])),
        "reward_terms": reward.describe(), "reward_presets": presets(), "jobs": APP["mgr"].list(),
        "vla_runs": jobs.list_runs(project(), "vla_runs"), "rl_runs": jobs.list_runs(project(), "rl"),
        "claude": {"key": claude_assist.Key.masked(), "mode": claude_assist.auth_mode(),
                   "cli": bool(claude_assist.find_claude()), "usage": claude_assist.usage()},
        "runtime": rt, "root": str(ROOT)}


def vla_joint_check(t):
    """state / action joint lists resolved against the URDF (same order rule as the Isaac env)."""
    from irv import urdf as urdf_mod
    order = [j["name"] for j in joint_table(t)]
    out = {}
    for key in ("state_joints", "action_joints"):
        spec = t["vla"].get(key) or (t["vla"]["state_joints"] if key == "action_joints" else [])
        try:
            names = urdf_mod.expand(spec, order) if order else []
            out[key] = {"names": names, "dim": len(names)}
        except ValueError as e:
            out[key] = {"error": str(e)}
    return out


def presets():
    return {n: reward.load_preset(n) for n in reward.presets()}


def analyze(run_dir):
    """The one manual Claude call: a compact summary of a training run -> suggested reward / hyper-parameter changes."""
    rows = jobs.metrics(run_dir, 2000)
    if not rows:
        raise ValueError("이 실행에는 아직 기록이 없습니다.")
    t = task()
    ppo_rows = [r for r in rows if r.get("stage") in ("teacher", "student")]
    pick = ppo_rows[:: max(1, len(ppo_rows) // 15)][-15:]
    brief = [{k: r.get(k) for k in ("stage", "it", "ret", "success", "bc_w", "distill_w", "std", "policy", "value", "kl", "parts")}
             for r in pick]
    spec = t["rl"].get("reward") or reward.load_preset(t["rl"]["reward_preset"])
    prompt = ("You tune an RL reward for a robot pick-and-place task (RB-Y1 arm + 5-finger hand picks a 10 cm box on a "
              "workbench and drops it into a black box). Teacher: PPO + behaviour cloning on Pi0.5 VLA demos; student: "
              "DAgger + PPO with a distillation loss. Below: reward spec and training metrics sampled over time "
              "(parts = mean weighted reward per term per step).\n"
              f"Reward: {json.dumps(spec['terms'])}\nMetrics: {json.dumps(brief)}\n"
              'Answer only JSON: {"diagnosis": "<2-3 sentences, Korean>", "reward_changes": [{"term": "...", "weight": 0.0, '
              '"params": {}}], "hyperparams": {"key": value}, "confidence": 0..1}')
    c = t["claude"]
    return claude_assist.ask_json("rl_analysis", prompt, project=project(), model=c.get("model") or "",
                                  max_calls=c.get("max_calls_per_day", 5))


def open_preview():
    """Open the edited scene in Isaac Sim with Real_to_sim's own viewer (window, or WebRTC stream over SSH)."""
    info = scene_info()
    if not info:
        raise ValueError("먼저 '장면 만들기'를 하세요.")
    r2s = paths.real_to_sim_dir(task()["scene"]["real_to_sim_dir"])
    if not r2s:
        raise ValueError("Real_to_sim 폴더를 찾지 못했습니다.")
    sys.path.insert(0, str(r2s / "real2sim_gui"))
    import agent as r2s_agent  # Real_to_sim's module
    cmd = r2s_agent.isaac_open_command(r2s_agent.load_settings(), info["build"]["edit"])
    if not cmd:
        raise ValueError("Isaac Sim을 찾지 못했습니다. Real_to_sim GUI 설정에서 Isaac Sim python을 지정하세요.")
    subprocess.Popen(cmd, cwd=str(r2s), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return " ".join(cmd)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, body, ctype, status=200):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, data, status=200):
        self.send(json.dumps(data, ensure_ascii=False, default=str).encode(), "application/json; charset=utf-8", status)

    def host_ok(self):
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self.host_ok():
            return self.reply({"error": "host"}, 403)
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.send((HERE / "page.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                with LOCK:
                    return self.reply(state())
            if u.path == "/api/log":
                j = APP["mgr"].get(q.get("id", ""))
                if not j:
                    return self.reply({"error": "no job"}, 404)
                text, size = j.tail(int(q.get("since", 0)))
                return self.reply({"text": text, "size": size, "job": j.meta})
            if u.path == "/api/metrics":
                return self.reply({"rows": jobs.metrics(self._data_path(q.get("run", "")))})
            if u.path == "/api/summary":
                f = self._data_path(q.get("run", "")) / "summary.json"
                return self.reply(json.loads(f.read_text("utf-8")) if f.is_file() else {})
            if u.path == "/file":
                f = self._data_path(q.get("path", ""))
                if not f.is_file():
                    return self.reply({"error": "no file"}, 404)
                return self.send(f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        except (ValueError, OSError) as e:
            return self.reply({"error": str(e)}, 400)
        self.reply({"error": "not found"}, 404)

    def _data_path(self, p):
        f = Path(p).resolve()
        if not str(f).startswith(str(paths.DATA.resolve())):
            raise ValueError("data/ 밖의 경로")
        return f

    def do_POST(self):
        if not self.host_ok() or not self.headers.get("Content-Type", "").startswith("application/json"):
            self.close_connection = True
            return self.reply({"error": "forbidden"}, 403)
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self.reply({"error": "json"}, 400)
        try:
            return self.reply(self.route(urlparse(self.path).path, body))
        except claude_assist.ClaudeUnavailable as e:
            return self.reply({"error": str(e)}, 409)
        except (ValueError, RuntimeError, KeyError, OSError, subprocess.SubprocessError) as e:
            return self.reply({"error": f"{e}"}, 400)

    def route(self, path, b):
        mgr = APP["mgr"]
        if path == "/api/settings":
            return {"settings": save_settings(b)}
        if path == "/api/task":
            with LOCK:
                t = config.merge(task(), b.get("task", {}))
                if "objects" in b.get("task", {}):
                    t["objects"] = b["task"]["objects"]
                config.save(t, project())
                return {"ok": True, "task": t}
        if path == "/api/scene/inspect":
            t = task()
            usd = b.get("usd") or t["scene"]["usdz"]
            if not usd:
                raise ValueError("장면 파일을 고르세요.")
            usd = str(paths.resolve(usd))
            if b.get("usd"):
                t["scene"]["usdz"] = b["usd"]
                config.save(t, project())
            return inspect_scene(usd, t["scene"]["robot_prim"])
        if path == "/api/scene/build":
            if mgr.busy({"scene"}):
                raise ValueError("장면을 이미 만들고 있습니다.")
            return {"job": mgr.scene_build().meta}
        if path == "/api/scene/preview":
            return {"cmd": open_preview()}
        if path == "/api/vla/run":
            if mgr.busy({"inference", "teacher", "student", "play"}):
                raise ValueError("다른 Isaac 작업이 실행 중입니다.")
            if not scene_info():
                raise ValueError("먼저 '장면 만들기'를 하세요.")
            t = task()
            ck = b.get("checkpoint", t["vla"].get("checkpoint", ""))
            if ck:
                t["vla"]["checkpoint"] = ck
                config.save(t, project())
            return {"job": mgr.inference(t, APP["settings"], ck, int(b.get("episodes") or t["vla"]["episodes"]),
                                         live=bool(b.get("live"))).meta}
        if path == "/api/vla/configs":
            return ob.list_configs(task()["vla"])
        if path == "/api/vla/ckpt_info":
            from irv.vla import remote
            v = task()["vla"]
            ck = b.get("path") or v.get("checkpoint", "")
            if remote.cfg(v):
                found = ob.run_openpi(v, ["ckpts", ck], "원격 체크포인트를 읽지 못했습니다", 120)["checkpoints"]
                if not found:
                    raise ValueError(f"원격에 체크포인트가 없습니다: {ck}")
                return found[0]
            return ob.checkpoint_info(ck)
        if path == "/api/vla/remote_check":
            from irv.vla import remote
            r = remote.cfg(task()["vla"])
            if not r:
                raise ValueError("원격 서버를 켜고 SSH 주소를 넣으세요.")
            return remote.check(r)
        if path == "/api/vla/remote_ckpts":
            v = task()["vla"]
            roots = [x for x in (v.get("remote") or {}).get("checkpoint_roots", []) if x] or ["checkpoints"]
            return ob.run_openpi(v, ["ckpts", *roots], "원격 체크포인트를 찾지 못했습니다", 120)
        if path == "/api/vla/autofill":
            rep, ok = jobs.apply_training_layout(project(), b.get("checkpoint", ""))
            return {"report": rep, "ok": ok, "joints": vla_joint_check(task())}
        if path == "/api/vla/joints":
            return vla_joint_check(task())
        if path == "/api/rl/teacher":
            if mgr.busy({"inference", "teacher", "student", "play"}):
                raise ValueError("다른 Isaac 작업이 실행 중입니다.")
            if not scene_info():
                raise ValueError("먼저 '장면 만들기'를 하세요.")
            return {"job": mgr.train("teacher", APP["settings"], demos=b.get("demos", []), init=b.get("init", "")).meta}
        if path == "/api/rl/student":
            if mgr.busy({"inference", "teacher", "student", "play"}):
                raise ValueError("다른 Isaac 작업이 실행 중입니다.")
            if not b.get("teacher"):
                raise ValueError("teacher 체크포인트를 고르세요.")
            return {"job": mgr.train("student", APP["settings"], teacher=b["teacher"]).meta}
        if path == "/api/rl/play":
            return {"job": mgr.play(APP["settings"], b["policy"]).meta}
        if path == "/api/job/stop":
            return {"ok": mgr.stop(b.get("id", ""))}
        if path == "/api/claude/key":
            claude_assist.Key.set(b.get("key", ""), bool(b.get("remember")))
            return {"key": claude_assist.Key.masked(), "mode": claude_assist.auth_mode()}
        if path == "/api/claude/analyze":
            return {"answer": analyze(self._data_path(b.get("run", "")))}
        if path == "/api/claude/roles":
            info = cached_inspect()
            if not info:
                raise ValueError("먼저 장면을 불러오세요.")
            t = task()
            r = roles.resolve({**t, "roles": {}}, {"prims": info["prims"]}, project(), allow_claude=True)
            return {"roles": r}
        raise ValueError(f"unknown {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7893)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    APP["settings"] = load_settings()
    claude_assist.Key.load()
    APP["mgr"] = jobs.Manager(project())
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"VLA RL GUI: {url}", flush=True)
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
