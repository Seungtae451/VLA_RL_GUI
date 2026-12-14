"""How to run an Isaac Lab script on this PC, reusing what Real_to_sim already installed.

runtime (GUI setting `isaac_runtime`):
  auto     Real_to_sim/envs/isaac62 if present (Isaac Sim 6.2 + Isaac Lab 3), else Real_to_sim's own setting
           (local Isaac Lab path or the docker image)
  isaac62  <Real_to_sim>/envs/isaac62/bin/python <script>
  local    <isaaclab_root>/isaaclab.sh -p <script>         (Isaac Lab 2.3 / Isaac Sim 5.1 installed by the person)
  docker   docker run ... nvcr.io/nvidia/isaac-lab:2.3.0 /workspace/isaaclab/isaaclab.sh -p <script>
  python   any python that already imports isaaclab (`isaac_python` setting)
"""
import json
import os
import shutil
from pathlib import Path

from .paths import ROOT, real_to_sim_dir

DEFAULT_IMAGE = "nvcr.io/nvidia/isaac-lab:2.3.0"


def r2s_settings(r2s):
    f = Path(r2s) / "settings.json" if r2s else None
    if f and f.is_file():
        try:
            return json.loads(f.read_text("utf-8"))
        except ValueError:
            return {}
    return {}


def detect(settings):
    r2s = real_to_sim_dir(settings.get("real_to_sim_dir", ""))
    mode = settings.get("isaac_runtime") or "auto"
    rs = r2s_settings(r2s)
    root = settings.get("isaaclab_root") or rs.get("isaaclab_root") or ""
    image = settings.get("isaac_image") or rs.get("isaac_image") or DEFAULT_IMAGE
    py = settings.get("isaac_python") or ""
    i62 = (r2s / "envs/isaac62/bin/python") if r2s else None
    if mode == "auto":
        if py:
            mode = "python"
        elif i62 and i62.exists() and rs.get("isaac_profile", "auto") in ("auto", "6.2"):
            mode = "isaac62"
        elif root or rs.get("isaac_runtime") == "local":
            mode = "local"
        elif shutil.which("docker"):
            mode = "docker"
        else:
            mode = "none"
    return {"mode": mode, "isaaclab_root": root, "image": image, "python": py,
            "isaac62_python": str(i62) if i62 else "", "real_to_sim": str(r2s) if r2s else ""}


def command(script, args, settings, gpus="all"):
    """argv + env to run `script` (path inside this repository) with Isaac Lab."""
    rt = detect(settings)
    m = rt["mode"]
    script = str(Path(script).resolve())
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update(OMNI_KIT_ACCEPT_EULA="YES", ACCEPT_EULA="Y", PYTHONUNBUFFERED="1")
    if m == "isaac62":
        return [rt["isaac62_python"], script, *args], env, rt
    if m == "python":
        return [rt["python"], script, *args], env, rt
    if m == "local":
        sh = Path(rt["isaaclab_root"]).expanduser() / "isaaclab.sh"
        if not sh.exists():
            raise RuntimeError(f"Isaac Lab 경로에 isaaclab.sh가 없습니다: {sh}")
        return [str(sh), "-p", script, *args], env, rt
    if m == "docker":
        parent = str(ROOT.parent)            # the folder holding Real_to_sim and this repository
        home = str(Path.home())
        mounts = ["-v", f"{parent}:{parent}"]
        if not parent.startswith(home):
            mounts += ["-v", f"{home}:{home}:ro"]
        cmd = ["docker", "run", "--rm", "--gpus", gpus, "--network", "host", "--ipc", "host",
               "-e", "ACCEPT_EULA=Y", "-e", "OMNI_KIT_ACCEPT_EULA=YES", "-e", "PYTHONUNBUFFERED=1",
               "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
               *mounts, "-w", str(ROOT), "--entrypoint", "bash", rt["image"], "-lc",
               # openpi-client from this repository's wheels/isaac: no network inside the container
               f"/workspace/isaaclab/isaaclab.sh -p -m pip install -q --no-index --no-deps --find-links {_q(ROOT / 'wheels/isaac')} "
               f"-r {_q(ROOT / 'requirements-isaac.txt')} >/dev/null 2>&1; "
               + " ".join(["/workspace/isaaclab/isaaclab.sh", "-p", _q(script)] + [_q(a) for a in args])]
        return cmd, env, rt
    raise RuntimeError("Isaac Lab을 찾지 못했습니다. Real_to_sim에서 Isaac Sim을 설치하거나 (setup.sh --isaac62 / --isaac), "
                       "설정에서 Isaac Lab 경로를 넣으세요.")


def _q(s):
    import shlex
    return shlex.quote(str(s))


def stream_ip(settings, env=None):
    """Address the Isaac Sim WebRTC Streaming Client on the person's PC connects to (as in Real_to_sim's viewer):
    the `stream_ip` setting, the address an SSH login reached, else the default route's address."""
    import socket
    env = os.environ if env is None else env
    if (settings.get("stream_ip") or "").strip():
        return settings["stream_ip"].strip()
    parts = env.get("SSH_CONNECTION", "").split()
    if len(parts) >= 3 and parts[2] not in ("127.0.0.1", "::1"):
        return parts[2]
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))     # sends nothing; picks the outgoing interface
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def livestream_args(settings, env):
    """`--livestream 2` (WebRTC, private network) + PUBLIC_IP for an Isaac Lab script; returns (args, ip)."""
    ip = stream_ip(settings)
    env["PUBLIC_IP"] = ip
    env["LIVESTREAM"] = "2"
    return ["--livestream", "2"], ip
