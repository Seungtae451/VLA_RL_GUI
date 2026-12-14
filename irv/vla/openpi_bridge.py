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


def port_open(host, port, timeout=0.3):
    with socket.socket() as s:
        s.settimeout(timeout)
        return s.connect_ex((host, int(port))) == 0


def launch_command(vla, checkpoint, port):
    tmpl = vla.get("launch_cmd") or ""
    return tmpl.format(openpi_dir=shlex.quote(str(resolve(vla.get("openpi_dir", "~/openpi")))),
                       train_config=shlex.quote(vla.get("train_config", "")), checkpoint=shlex.quote(str(checkpoint)),
                       port=int(port))


def launch_server(vla, checkpoint, port=8000, log_path=None, wait_s=900):
    """Start openpi's policy server; returns the Popen once the port answers. Loading pi0.5 takes 1-5 minutes."""
    if port_open("127.0.0.1", port):
        raise RuntimeError(f"포트 {port}가 이미 쓰이고 있습니다. 서버가 떠 있다면 mode=connect로 바꾸세요.")
    cmd = launch_command(vla, checkpoint, port)
    log = open(log_path, "ab") if log_path else subprocess.DEVNULL
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):   # Isaac Sim's python must not leak into openpi's uv env
        env.pop(k, None)
    p = subprocess.Popen(["bash", "-lc", cmd], stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if p.poll() is not None:
            raise RuntimeError(f"Pi0.5 서버가 종료됨 (코드 {p.returncode}). 로그: {log_path}")
        if port_open("127.0.0.1", port):
            return p
        time.sleep(2)
    p.terminate()
    raise RuntimeError(f"Pi0.5 서버가 {wait_s}초 안에 뜨지 않았습니다. 로그: {log_path}")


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

    def infer(self, images, state, prompt):
        """images: {camera name: uint8 HxWx3}; state: float32 vector in vla.state_joints order."""
        import numpy as np
        obs = {self.vla.get("state_key", "observation/state"): np.asarray(state, np.float32), "prompt": prompt}
        cams = dict(self.vla.get("image_keys", {}))
        for key, cam in cams.items():
            if cam in images:
                obs[key] = np.asarray(images[cam], np.uint8)
        out = self.client.infer(obs)
        return np.asarray(out["actions"], np.float32)


def chunk_to_targets(chunk, state, mode="absolute", n=None):
    """Action chunk [H, D] -> joint targets for the next n control steps. delta: relative to the state at inference."""
    import numpy as np
    chunk = np.asarray(chunk, np.float32)
    D = len(state)
    chunk = chunk[:, :D]
    if mode == "delta":
        chunk = chunk + np.asarray(state, np.float32)[None]
    return chunk[: (n or len(chunk))]
