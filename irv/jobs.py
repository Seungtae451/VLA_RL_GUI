"""Background jobs the GUI starts: scene build, Pi0.5 inference test (server + Isaac), teacher / student training, play.

Each job: data/projects/<p>/jobs/<id>/ (job.json, log.txt) and its own output folder. Jobs are children of the GUI,
in their own process group, stopped with STOP file (training saves and exits) -> SIGINT -> SIGTERM -> SIGKILL.

One job runs at a time: a job started while another runs or waits is "queued" and starts, in order, when the ones
before it have finished (one GPU, one Isaac Sim). A queued job can be cancelled with stop.
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import isaac_runtime, paths
from .vla import openpi_bridge as ob

LOCK = threading.RLock()
QUEUE = []                    # ids of jobs waiting or running, in order: one queue for every project (one GPU)
COND = threading.Condition(LOCK)


def usd_python():
    """A python with pxr for scene editing: this repository's .venv (usd-core), else the current one."""
    v = paths.ROOT / ".venv/bin/python"
    return str(v) if v.exists() else sys.executable


class Job:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.meta = json.loads((self.dir / "job.json").read_text("utf-8"))
        self.procs = []
        self.thread = None

    @property
    def id(self):
        return self.meta["id"]

    def save(self):
        tmp = self.dir / "job.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=1, ensure_ascii=False), "utf-8")
        tmp.replace(self.dir / "job.json")

    def log(self, text):
        with open(self.dir / "log.txt", "a", encoding="utf-8") as f:
            f.write(text.rstrip("\n") + "\n")

    def tail(self, since=0, limit=200_000):
        f = self.dir / "log.txt"
        if not f.exists():
            return "", 0
        with open(f, "rb") as h:
            h.seek(0, 2)
            size = h.tell()
            start = max(since, size - limit) if since < size else size
            h.seek(start)
            return h.read().decode("utf-8", "replace"), size

    def running(self):
        return self.meta.get("status") == "running"

    def active(self):
        return self.meta.get("status") in ("running", "queued")


class Manager:
    def __init__(self, project="default"):
        self.project = project
        self.root = paths.project_dir(project) / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs = {}
        self.queue, self.cond = QUEUE, COND
        for d in sorted(self.root.iterdir()):
            if (d / "job.json").is_file():
                j = Job(d)
                if j.active():                   # the GUI was restarted while it ran or waited
                    j.meta["status"] = "stopped"
                    j.save()
                self.jobs[j.id] = j

    def list(self):
        with LOCK:
            ahead = {jid: i for i, jid in enumerate(self.queue)}
            out = []
            for j in sorted(self.jobs.values(), key=lambda j: j.meta["created"], reverse=True):
                m = dict(j.meta)
                if m.get("status") == "queued":
                    m["ahead"] = ahead.get(j.id, 0)     # jobs before this one (running + waiting)
                out.append(m)
            return out

    def get(self, jid):
        return self.jobs.get(jid)

    def busy(self, kinds):
        return [j for j in self.jobs.values() if j.active() and j.meta["kind"] in kinds]

    def _new(self, kind, title, out=None, **meta):
        with LOCK:
            jid = time.strftime("%Y%m%d-%H%M%S") + f"-{kind}"
            n = 2
            while (self.root / jid).exists():    # two jobs in the same second
                jid = time.strftime("%Y%m%d-%H%M%S") + f"-{kind}-{n}"
                n += 1
            d = self.root / jid
            d.mkdir(parents=True)
        m = {"id": jid, "kind": kind, "title": title, "status": "queued", "created": time.time(), "out": str(out or d), **meta}
        (d / "job.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), "utf-8")
        j = Job(d)
        self.jobs[jid] = j
        return j

    # ------------------------------------------------------------ running processes
    def _run(self, job, argv, env=None, cwd=None):
        job.log("$ " + " ".join(argv)[:2000])
        with open(job.dir / "log.txt", "ab") as log:
            p = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                 cwd=str(cwd or paths.ROOT), start_new_session=True)
        job.procs.append(p)
        rc = p.wait()
        job.procs.remove(p)
        return rc

    def _thread(self, job, fn):
        with self.cond:
            self.queue.append(job.id)
            if len(self.queue) > 1:
                job.log(f"대기열에 들어갔습니다: 앞에 {len(self.queue) - 1}개 작업이 끝나면 시작합니다.")

        def run():
            with self.cond:                      # wait for our turn (or a cancel)
                while self.queue and self.queue[0] != job.id and job.meta["status"] == "queued":
                    self.cond.wait(1.0)
                if job.meta["status"] != "queued":
                    if job.id in self.queue:
                        self.queue.remove(job.id)
                    self.cond.notify_all()
                    return
                job.meta["status"] = "running"
                job.meta["started"] = time.time()
                job.save()
            try:
                fn(job)
                if job.meta["status"] == "running":
                    job.meta["status"] = "done"
            except Exception as e:  # noqa: BLE001 - shown in the page
                job.log(f"오류: {type(e).__name__}: {e}")
                if job.meta["status"] == "running":
                    job.meta["status"] = "failed"
                    job.meta["error"] = f"{type(e).__name__}: {e}"
            finally:
                job.meta["finished"] = time.time()
                job.save()
                with self.cond:
                    if job.id in self.queue:
                        self.queue.remove(job.id)
                    self.cond.notify_all()
        job.thread = threading.Thread(target=run, daemon=True)
        job.thread.start()
        return job

    def _check(self, rc, what):
        if rc != 0:
            raise RuntimeError(f"{what} 실패 (종료 코드 {rc})")

    # ------------------------------------------------------------ job kinds
    def scene_build(self):
        j = self._new("scene", "장면 만들기", out=paths.project_dir(self.project) / "scene")

        def fn(job):
            from .claude_assist import Key
            env = dict(os.environ)
            if Key.value:                      # a key typed in the GUI but not remembered on disk
                env["ANTHROPIC_API_KEY"] = Key.value
            rc = self._run(job, [usd_python(), "-m", "irv.scene_edit", "build", "--project", self.project], env)
            self._check(rc, "장면 만들기")
        return self._thread(j, fn)

    def inference(self, task, settings, checkpoint, episodes, live=False):
        out = paths.project_dir(self.project) / "vla_runs" / time.strftime("%Y%m%d-%H%M%S")
        j = self._new("inference", f"Pi0.5 추론 ({Path(checkpoint).name if checkpoint else 'server'})", out=out,
                      checkpoint=checkpoint, episodes=episodes)
        vla = task["vla"]

        def fn(job):
            out.mkdir(parents=True, exist_ok=True)
            if vla.get("auto_layout", True) and vla.get("train_config"):
                job.log("학습 설정(openpi config + 데이터셋 meta)에서 관절 순서·카메라·fps 읽는 중 ...")
                try:
                    rep, ok = apply_training_layout(self.project, checkpoint)
                    for line in rep:
                        job.log("  " + line)
                    if not ok:
                        job.log("  관절 이름을 맞추지 못한 항목은 4단계 화면의 값을 그대로 씁니다.")
                except Exception as e:  # noqa: BLE001 - the saved settings still work
                    job.log(f"  학습 설정을 읽지 못해 저장된 설정을 씁니다: {e}")
            server = vla["server"]
            host, port = server.rsplit(":", 1)
            if vla.get("mode", "launch") == "launch":
                if not checkpoint:
                    raise RuntimeError("체크포인트를 고르세요.")
                from .vla import remote
                rc = remote.cfg(vla)
                if rc:
                    job.log(f"Pi0.5 서버 시작: 원격 {rc['ssh']} (openpi: {rc.get('openpi_dir')}, config: "
                            f"{vla.get('train_config')}), SSH 터널 127.0.0.1:{port} → 원격 {rc.get('port') or 8000}")
                else:
                    job.log(f"Pi0.5 서버 시작 (openpi: {vla.get('openpi_dir')}, config: {vla.get('train_config')}): "
                            f"{' '.join(ob.launch_command(vla, checkpoint, port))}")
                sp = ob.launch_server(vla, checkpoint, int(port), log_path=out / "policy_server.log")
                job.procs.append(sp)
                server = f"127.0.0.1:{port}"
                job.log(f"Pi0.5 서버 준비됨 ({server})")
            elif not ob.port_open(host, int(port)):
                raise RuntimeError(f"Pi0.5 서버({server})에 연결할 수 없습니다.")
            try:
                args = ["--project", self.project, "--out", str(out), "--server", server,
                        "--checkpoint", checkpoint or "", "--episodes", str(episodes), "--headless"]
                argv, env, rt = isaac_runtime.command(paths.ROOT / "irv_isaac/run_inference.py", args, settings)
                if live:
                    extra, ip = isaac_runtime.livestream_args({**settings, "stream_ip": vla.get("stream_ip") or settings.get("stream_ip", "")}, env)
                    if rt["mode"] == "docker":       # docker gets the variables through -e
                        argv[argv.index("--rm") + 1:argv.index("--rm") + 1] = ["-e", f"PUBLIC_IP={ip}", "-e", "LIVESTREAM=2"]
                        argv[-1] += " " + " ".join(extra)
                    else:
                        argv += extra
                    job.meta["stream_ip"] = ip
                    job.save()
                    job.log(f"실시간 보기: 내 PC의 'Isaac Sim WebRTC Streaming Client'에서 서버 {ip} 로 연결하세요 "
                            "(TCP 49100, UDP 47998). 처음엔 셰이더 컴파일로 몇 분 걸립니다.")
                job.log(f"Isaac 실행 방식: {rt['mode']}")
                self._check(self._run(job, argv, env), "추론 테스트")
            finally:
                if vla.get("mode", "launch") == "launch":
                    for p in list(job.procs):
                        _kill(p)
        return self._thread(j, fn)

    def train(self, stage, settings, demos=(), teacher="", init=""):
        out = paths.project_dir(self.project) / "rl" / (time.strftime("%Y%m%d-%H%M%S") + f"-{stage}")
        j = self._new(stage, "teacher 학습" if stage == "teacher" else "student 학습", out=out, demos=list(demos),
                      teacher=teacher)

        def fn(job):
            args = ["--project", self.project, "--out", str(out), "--stage", stage, "--headless"]
            for d in demos:
                args += ["--demos", d]
            if teacher:
                args += ["--teacher", teacher]
            if init:
                args += ["--init", init]
            argv, env, rt = isaac_runtime.command(paths.ROOT / "irv_isaac/train.py", args, settings)
            job.log(f"Isaac 실행 방식: {rt['mode']}")
            self._check(self._run(job, argv, env), f"{stage} 학습")
        return self._thread(j, fn)

    def play(self, settings, policy):
        out = Path(policy).parent / "play"
        j = self._new("play", f"정책 보기 ({Path(policy).name})", out=out)

        def fn(job):
            out.mkdir(parents=True, exist_ok=True)
            argv, env, _ = isaac_runtime.command(paths.ROOT / "irv_isaac/play.py",
                                                 ["--project", self.project, "--out", str(out), "--policy", policy], settings)
            self._check(self._run(job, argv, env), "정책 보기")
        return self._thread(j, fn)

    def stop(self, jid):
        j = self.jobs.get(jid)
        if not j or not j.active():
            return False
        if j.meta["status"] == "queued":           # not started yet: just leave the queue
            with self.cond:
                j.meta["status"] = "stopped"
                j.log("대기 중에 취소했습니다.")
                j.save()
                if jid in self.queue:
                    self.queue.remove(jid)
                self.cond.notify_all()
            return True
        out = Path(j.meta.get("out", j.dir))
        if out.is_dir():
            (out / "STOP").touch()            # training loops save a checkpoint and exit on their own
        j.meta["status"] = "stopped"
        j.save()

        def later():
            time.sleep(45 if j.meta["kind"] in ("teacher", "student") else 1)
            for p in list(j.procs):
                _kill(p)
        threading.Thread(target=later, daemon=True).start()
        return True


def apply_training_layout(project, checkpoint=""):
    """Read the training layout in the openpi venv, write it into the project's task.json. Returns (report, ok)."""
    from . import config, urdf
    from .vla import layout
    t = config.load(project)
    desc = ob.describe(t["vla"], checkpoint or t["vla"].get("checkpoint", ""))
    r2s = paths.real_to_sim_dir(t["scene"]["real_to_sim_dir"])
    u = (r2s / t["scene"]["robot_urdf"]) if r2s else None
    names = [j["name"] for j in urdf.joints(u)] if u and u.is_file() else []
    if not names:
        raise RuntimeError("로봇 URDF를 찾지 못했습니다 (Real_to_sim/robots/rby1_dg5f).")
    new, rep, ok = layout.apply(t, desc, names)
    config.save(new, project)
    return rep, ok


def _kill(p):
    if p.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, 10), (signal.SIGTERM, 10), (signal.SIGKILL, 0)):
        try:
            os.killpg(p.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            p.wait(timeout=wait or 1)
            return
        except subprocess.TimeoutExpired:
            continue


def list_runs(project, kind):
    """vla_runs (summary.json) or rl runs (status.json + metrics.jsonl), newest first."""
    base = paths.project_dir(project) / kind
    out = []
    if not base.is_dir():
        return out
    for d in sorted(base.iterdir(), reverse=True):
        f = d / ("summary.json" if kind == "vla_runs" else "status.json")
        info = {}
        if f.is_file():
            try:
                info = json.loads(f.read_text("utf-8"))
            except ValueError:
                pass
        ck = sorted(str(p) for p in d.glob("*.pt"))
        out.append({"dir": str(d), "name": d.name, "info": info, "checkpoints": ck,
                    "episodes": len(list(d.glob("episode_*.npz")))})
    return out


def metrics(run_dir, last=400):
    f = Path(run_dir) / "metrics.jsonl"
    rows = []
    if f.is_file():
        for line in f.read_text("utf-8").splitlines()[-last:]:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows
