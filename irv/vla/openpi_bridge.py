"""Pi0.5 (openpi) checkpoints: find them, serve the one the person picked, talk to it.

openpi's own server (scripts/serve_policy.py, websocket + msgpack) runs in openpi's own environment (uv, JAX). This
repository never imports JAX: Isaac Sim's python only needs the small `openpi-client` package
(<openpi>/packages/openpi-client), the same split Real_to_sim's upstream uses (real2sim/tools/policy/openpi_serve.py +
ServedOpenpiRunner).
"""
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

from ..paths import resolve

MARKERS = ("_CHECKPOINT_METADATA", "params", "model.safetensors", "assets")


def is_checkpoint(d):
    d = Path(d)
    if not d.is_dir():
        return False
    names = {p.name for p in d.iterdir()}
    return "params" in names or "model.safetensors" in names or ("_CHECKPOINT_METADATA" in names and "assets" in names)


def find_checkpoints(roots, max_depth=5):
    """Training step folders (<checkpoints>/<config>/<exp>/<step>/ with params/ or model.safetensors), newest first."""
    out, seen = [], set()
    for r in roots:
        root = resolve(r)
        if not root.is_dir():
            continue
        for dirpath, dirnames, _ in os.walk(root):
            depth = len(Path(dirpath).relative_to(root).parts)
            if depth > max_depth:
                dirnames[:] = []
                continue
            if is_checkpoint(dirpath):
                p = Path(dirpath).resolve()
                dirnames[:] = []
                if str(p) in seen:
                    continue
                seen.add(str(p))
                parts = p.parts
                cfg_guess = next((x for x in reversed(parts[:-1]) if re.match(r"pi0", x)), parts[-3] if len(parts) >= 3 else "")
                out.append({"path": str(p), "step": parts[-1], "exp": parts[-2] if len(parts) > 1 else "",
                            "config_guess": cfg_guess, "mtime": p.stat().st_mtime})
    out.sort(key=lambda d: -d["mtime"])
    return out


def checkpoint_info(path):
    """What the GUI shows next to the checkpoint: JAX (params/) or PyTorch, norm stats asset ids and dims."""
    import json
    p = resolve(path) if path else None
    if not p or not p.is_dir():
        raise ValueError(f"체크포인트 폴더가 없습니다: {path}")
    if p.name == "params" and not (p / "params").exists():
        p = p.parent
    ns = sorted((p / "assets").glob("**/norm_stats.json")) if (p / "assets").is_dir() else []
    out = {"path": str(p), "format": "pytorch" if (p / "model.safetensors").exists() else "jax" if (p / "params").is_dir() else "?",
           "asset_ids": [str(f.parent.relative_to(p / "assets")) for f in ns]}
    if ns:
        d = json.loads(ns[0].read_text())
        d = d.get("norm_stats", d)
        out["norm_dims"] = {k: len(v.get("mean", [])) for k, v in d.items()}
    return out


def port_open(host, port, timeout=0.3):
    with socket.socket() as s:
        s.settimeout(timeout)
        return s.connect_ex((host, int(port))) == 0


SERVER_SCRIPT = Path(__file__).resolve().parent / "rtc_server.py"
LOADER_SCRIPT = Path(__file__).resolve().parent / "openpi_load.py"


def openpi_python(vla):
    """The person's openpi virtualenv python (like pi0.5_analyzer): vla.openpi_python, else <openpi>/.venv/bin/python."""
    if (vla.get("openpi_python") or "").strip():
        return str(resolve(vla["openpi_python"]))
    op = resolve(vla.get("openpi_dir", "~/openpi"))
    for c in (op / ".venv/bin/python", op / ".venv/Scripts/python.exe"):
        if c.exists():
            return str(c)
    raise RuntimeError(f"openpi 가상환경 python 을 찾지 못했습니다 ({op}/.venv). openpi 폴더를 확인하거나 'openpi python' 칸에 "
                       "경로를 넣으세요.")


def openpi_env(device=""):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(PYTHONUNBUFFERED="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    if device == "cpu":
        env["JAX_PLATFORMS"] = "cpu"
    return env


def launch_command(vla, checkpoint, port):
    """argv of the policy server. Default: this repository's RTC server in the person's openpi python (cwd = openpi).
    A custom `launch_cmd` template ({openpi_dir} {train_config} {checkpoint} {port}) runs through bash instead."""
    tmpl = (vla.get("launch_cmd") or "").strip()
    if tmpl and tmpl != "builtin":
        return ["bash", "-lc", tmpl.format(openpi_dir=shlex.quote(str(resolve(vla.get("openpi_dir", "~/openpi")))),
                                           train_config=shlex.quote(vla.get("train_config", "")),
                                           checkpoint=shlex.quote(str(checkpoint)), port=int(port))]
    rtc = vla.get("rtc", {})
    argv = [openpi_python(vla), str(SERVER_SCRIPT), "--config", vla.get("train_config", ""), "--checkpoint", str(checkpoint),
            "--port", str(int(port)), "--num-steps", str(int(rtc.get("num_steps", 10))),
            "--beta", str(float(rtc.get("beta", 5.0))), "--schedule", rtc.get("schedule", "exp")]
    if (vla.get("tokenizer") or "").strip():
        argv += ["--tokenizer", str(resolve(vla["tokenizer"]))]
    if vla.get("online"):
        argv.append("--online")
    return argv


def launch_server(vla, checkpoint, port=8000, log_path=None, wait_s=900):
    """Start the policy server; returns the Popen once the port answers. Loading pi0.5 takes 1-5 minutes."""
    if port_open("127.0.0.1", port):
        raise RuntimeError(f"포트 {port}가 이미 쓰이고 있습니다. 서버가 떠 있다면 '떠 있는 서버에 연결'로 바꾸세요.")
    argv = launch_command(vla, checkpoint, port)
    log = open(log_path, "ab") if log_path else subprocess.DEVNULL
    p = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=openpi_env(),
                         cwd=str(resolve(vla.get("openpi_dir", "~/openpi"))), start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if p.poll() is not None:
            raise RuntimeError(f"Pi0.5 서버가 종료됨 (코드 {p.returncode}). 로그: {log_path}")
        if port_open("127.0.0.1", port):
            return p
        time.sleep(2)
    p.terminate()
    raise RuntimeError(f"Pi0.5 서버가 {wait_s}초 안에 뜨지 않았습니다. 로그: {log_path}")


def list_configs(vla, timeout=300):
    """Train configs registered in the person's openpi (the GUI's '목록' button), like pi0.5_analyzer."""
    import json
    r = subprocess.run([openpi_python(vla), str(LOADER_SCRIPT)], cwd=str(resolve(vla.get("openpi_dir", "~/openpi"))),
                       capture_output=True, text=True, timeout=timeout, env=openpi_env("cpu"))
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("JSON ")), None)
    if not line:
        raise RuntimeError("openpi config 목록을 읽지 못했습니다:\n" + (r.stderr or r.stdout)[-1500:])
    return json.loads(line[5:])


def _client_import(openpi_dir):
    try:
        from openpi_client import websocket_client_policy  # noqa: F401
    except ImportError:
        src = resolve(openpi_dir) / "packages/openpi-client/src"
        if src.is_dir():
            sys.path.insert(0, str(src))
        from openpi_client import websocket_client_policy  # noqa: F401
    from openpi_client import websocket_client_policy
    return websocket_client_policy


def put(obs, key, value):
    """Policy input keys from the config's repack transform: "images::cam_high" is obs["images"]["cam_high"],
    "observation/image" (libero style) stays one flat key."""
    parts = key.split("::")
    d = obs
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def describe(vla, checkpoint="", timeout=300):
    """The training layout read in the person's openpi venv (irv/vla/openpi_load.py describe)."""
    import json
    argv = [openpi_python(vla), str(LOADER_SCRIPT), "describe", vla.get("train_config", ""), str(checkpoint or ""),
            str(resolve(vla["dataset"])) if (vla.get("dataset") or "").strip() else ""]
    env = openpi_env("cpu")
    if (vla.get("tokenizer") or "").strip():
        env["IRV_TOKENIZER"] = str(resolve(vla["tokenizer"]))
    if vla.get("online"):
        env["IRV_OPENPI_ONLINE"] = "1"
    r = subprocess.run(argv, cwd=str(resolve(vla.get("openpi_dir", "~/openpi"))), capture_output=True, text=True,
                       timeout=timeout, env=env)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("JSON ")), None)
    if not line:
        raise RuntimeError("학습 설정을 읽지 못했습니다:\n" + (r.stderr or r.stdout)[-1500:])
    return json.loads(line[5:])


class Pi05Client:
    """Observation -> action chunk. Keys follow the config (vla.image_keys, vla.state_key) unless the server metadata
    (Real_to_sim's openpi_serve.py: joints, state_index, camera, prompt, fps) says otherwise."""

    def __init__(self, vla, server=None):
        wcp = _client_import(vla.get("openpi_dir", "~/openpi"))
        host, port = (server or vla["server"]).rsplit(":", 1)
        self.client = wcp.WebsocketClientPolicy(host, int(port))
        self.meta = {}
        try:
            self.meta = self.client.get_server_metadata() or {}
        except Exception:  # noqa: BLE001 - older servers send no metadata
            self.meta = {}
        self.vla = vla

    def prompt(self, task_text):
        return self.vla.get("prompt") or self.meta.get("prompt") or task_text

    def infer(self, images, state, prompt, rtc=None):
        """images: {camera name: uint8 HxWx3}; state: float32 vector in vla.state_joints order.
        rtc: None, or {"prev_actions": [L, D], "inference_delay": d, "start_index": s} (irv/vla/rtc_server.py).
        Returns the action chunk [H, D_out]; the whole reply (timing, rtc info) stays in self.last."""
        import numpy as np
        obs = {"prompt": prompt}
        put(obs, self.vla.get("state_key", "observation/state"), np.asarray(state, np.float32))
        cams = dict(self.vla.get("image_keys", {}))
        for key, cam in cams.items():
            if cam in images:
                put(obs, key, np.asarray(images[cam], np.uint8))
        if rtc is not None:
            obs["rtc"] = {"prev_actions": np.asarray(rtc["prev_actions"], np.float32),
                          "inference_delay": int(rtc["inference_delay"]), "start_index": int(rtc["start_index"])}
        out = self.client.infer(obs)
        self.last = out
        return np.asarray(out["actions"], np.float32)


def chunk_to_targets(chunk, state, mode="absolute", n=None, dims=None):
    """Action chunk [H, D] -> joint targets for the next n control steps. delta: relative to the state at inference.
    dims: how many action dims are joint targets (default len(state))."""
    import numpy as np
    chunk = np.asarray(chunk, np.float32)
    D = int(dims or len(state))
    chunk = chunk[:, :D]
    if mode == "delta":
        chunk = chunk + np.asarray(state, np.float32)[None, :D]
    return chunk[: (n or len(chunk))]


def targets_to_chunk(targets, state, mode="absolute"):
    """Inverse of chunk_to_targets (the RTC prefix goes back to the server in its own output space)."""
    import numpy as np
    t = np.asarray(targets, np.float32)
    if mode == "delta":
        t = t - np.asarray(state, np.float32)[None, : t.shape[1]]
    return t
