"""Pi0.5 on another machine (the training server) over SSH: nothing to install there.

The simulator's server needs no openpi environment: the policy server runs where training ran (its venv, its code, its
checkpoint), and Isaac Sim reaches it through an SSH tunnel (openpi's websocket protocol). Config `vla.remote`:

    {"enabled": true, "ssh": "me@train-server" | "<~/.ssh/config Host>", "ssh_opts": "-p 2222",
     "openpi_dir": "~/openpi_wuji", "python": "", "port": 8000}

  push_code   the 5 files the remote side runs (irv/vla/{rtc,rtc_server,openpi_load}.py) + the local PaliGemma tokenizer
              go to ~/.vla_rl_gui_remote
              through the same SSH connection (tar | ssh tar x); nothing is installed
  run_loader  irv/vla/openpi_load.py there (config list, training layout, checkpoint search)
  launch      `ssh -tt -L <local>:127.0.0.1:<remote> host '... rtc_server.py --host 127.0.0.1'`: one process holds both the
              server and the tunnel; stopping it (SIGHUP through the tty) stops the remote server too
Remote python: vla.remote.python, else <openpi>/.venv/bin/python, else `uv run --no-sync python`, else python3.
SSH must log in without a password prompt (key / agent): BatchMode=yes.
"""
import io
import json
import shlex
import subprocess
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REMOTE_DIR = ".vla_rl_gui_remote"          # under the remote $HOME
FILES = ("irv/__init__.py", "irv/vla/__init__.py", "irv/vla/rtc.py", "irv/vla/rtc_server.py", "irv/vla/openpi_load.py")


def cfg(vla):
    r = vla.get("remote") or {}
    if not (r.get("enabled") and (r.get("ssh") or "").strip()):
        return None
    return dict(r, _tokenizer=(vla.get("tokenizer") or "").strip())


TOKENIZER_ARC = "third_party/paligemma/paligemma_tokenizer.model"


def local_tokenizer(r):
    """The PaliGemma tokenizer on THIS machine (the GUI's setting if it is a local file, else the openpi cache or the
    pi0.5_analyzer copy next to this repo, like pi0.5_analyzer finds it). It travels with the code to the remote side."""
    from .openpi_load import find_tokenizer
    t = (r or {}).get("_tokenizer") or ""
    if t and Path(t).expanduser().is_file():
        return Path(t).expanduser().resolve()
    return find_tokenizer()


def tokenizer_arg(r):
    """--tokenizer for the remote server: only a path that is NOT a local file (then it names a file over there)."""
    t = (r or {}).get("_tokenizer") or ""
    return t if t and not Path(t).expanduser().is_file() else ""


def rpath(p):
    """A remote path for the shell: ~ and $HOME expand there, the rest is quoted."""
    p = str(p or "").strip()
    if p in ("~", ""):
        return '"$HOME"'
    if p.startswith("~/"):
        return '"$HOME"/' + shlex.quote(p[2:])
    return shlex.quote(p)


def ssh_base(r, extra=()):
    import shutil
    if not shutil.which("ssh"):
        raise RuntimeError("이 서버에 ssh 명령이 없습니다 (openssh-client).")
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
            *shlex.split(r.get("ssh_opts") or ""), *extra, r["ssh"].strip()]


def _bundle(r=None):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for f in FILES:
            tf.add(str(REPO / f), arcname=f)
        tok = local_tokenizer(r)
        if tok:                                  # ~4 MB; the remote openpi_load finds it under its REPO/third_party
            tf.add(str(tok), arcname=TOKENIZER_ARC)
    return buf.getvalue()


def push_code(r, timeout=60):
    """Copy the remote-side files (a few tens of kB) over SSH."""
    cmd = f'mkdir -p "$HOME"/{REMOTE_DIR} && tar xzf - -C "$HOME"/{REMOTE_DIR} && echo PUSHED'
    p = subprocess.run(ssh_base(r) + [cmd], input=_bundle(r), capture_output=True, timeout=timeout)
    if b"PUSHED" not in p.stdout:
        raise RuntimeError(ssh_error(r, p.stderr.decode("utf-8", "replace") or p.stdout.decode("utf-8", "replace")))


def ssh_error(r, err):
    err = err.strip()
    hint = ""
    if "Permission denied" in err or "publickey" in err:
        hint = (f"\n→ 비밀번호 없이 SSH 로그인이 되어야 합니다. 이 서버에서 한 번: ssh-keygen -t ed25519 (엔터 3번) 후 "
                f"ssh-copy-id {r['ssh']}")
    elif "Could not resolve" in err or "timed out" in err or "No route" in err or "refused" in err:
        hint = "\n→ 이 서버에서 학습 서버로 SSH가 닿는지 확인하세요: ssh " + r["ssh"]
    elif "Host key verification failed" in err:
        hint = f"\n→ 처음 접속하는 서버입니다. 터미널에서 한 번 ssh {r['ssh']} 로 접속해 yes를 눌러 주세요."
    return f"SSH {r['ssh']}: " + "\n".join(err.splitlines()[-12:]) + hint


def prelude(r, cpu=False):
    """Shell lines run on the remote side before python: cd to openpi, pick its python."""
    op = rpath(r.get("openpi_dir") or "~/openpi")
    if (r.get("python") or "").strip():
        pick = f"P={rpath(r['python'])}"
    else:
        pick = ('if [ -x .venv/bin/python ]; then P=.venv/bin/python; '
                'elif command -v uv >/dev/null 2>&1; then P="uv run --no-sync python"; '
                'elif [ -x "$HOME/.local/bin/uv" ]; then P="$HOME/.local/bin/uv run --no-sync python"; '
                'else P=python3; fi')
    env = "export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false" + (" JAX_PLATFORMS=cpu" if cpu else "")
    return f"cd {op} || {{ echo 'openpi 폴더가 없습니다: '{shlex.quote(str(r.get('openpi_dir')))} >&2; exit 97; }}; {pick}; {env}; "


def script(name):
    return f'"$HOME"/{REMOTE_DIR}/irv/vla/{name}'


def run_loader(r, args, what, timeout=300, extra_env=None):
    """openpi_load.py on the remote machine; JSON result. CPU first (no GPU memory taken), then with the GPU."""
    push_code(r)
    envs = " ".join(f"{k}={shlex.quote(v)}" for k, v in (extra_env or {}).items())
    errors = []
    for cpu in (True, False):
        cmd = prelude(r, cpu) + (f"export {envs}; " if envs else "") + f"exec $P {script('openpi_load.py')} " + \
            " ".join(shlex.quote(a) if not a.startswith("~/") else rpath(a) for a in args)
        try:
            p = subprocess.run(ssh_base(r) + [cmd], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            errors.append(f"{timeout}초 안에 끝나지 않았습니다")
            continue
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("JSON ")), None)
        if line:
            return json.loads(line[5:])
        if p.returncode == 255:                 # ssh itself failed: no point in retrying with the GPU
            raise RuntimeError(f"{what}:\n" + ssh_error(r, p.stderr))
        errors.append("\n".join((p.stderr or p.stdout).strip().splitlines()[-12:]))
    raise RuntimeError(f"{what} (원격 {r['ssh']}):\n" + "\n--- GPU 보이게 다시 ---\n".join(errors))


def check(r, timeout=60):
    """Connection test for the GUI: login, openpi folder, python, GPUs."""
    push_code(r)
    cmd = prelude(r) + ('echo "python: $P"; $P -c "import sys; print(sys.version.split()[0])" 2>&1 | tail -1; '
                        'nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "GPU 없음"')
    p = subprocess.run(ssh_base(r) + [cmd], capture_output=True, text=True, timeout=timeout)
    if p.returncode == 255:
        raise RuntimeError(ssh_error(r, p.stderr))
    if p.returncode == 97:
        raise RuntimeError(p.stderr.strip())
    return {"ok": True, "lines": [x for x in p.stdout.strip().splitlines() if x]}


def server_command(r, args, local_port):
    """ssh argv that starts rtc_server.py there and forwards local_port to it."""
    rport = int(r.get("port") or 8000)
    cmd = prelude(r) + f"exec $P {script('rtc_server.py')} --host 127.0.0.1 --port {rport} " + \
        " ".join(rpath(a) if a.startswith("~/") else shlex.quote(a) for a in args)
    return ssh_base(r, ["-tt", "-o", "ExitOnForwardFailure=yes", "-L", f"{int(local_port)}:127.0.0.1:{rport}"]) + [cmd]


def wait_ready(p, log_path, wait_s=900, marker="RTC SERVER READY"):
    """The tunnel's local port opens at once; the server is ready when its log says so."""
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if p.poll() is not None:
            tail = Path(log_path).read_text("utf-8", "replace")[-3000:] if log_path and Path(log_path).exists() else ""
            raise RuntimeError(f"원격 Pi0.5 서버가 종료됨 (코드 {p.returncode}).\n{tail[-1500:]}")
        if log_path and Path(log_path).exists() and marker in Path(log_path).read_text("utf-8", "replace"):
            return p
        time.sleep(2)
    p.terminate()
    raise RuntimeError(f"원격 Pi0.5 서버가 {wait_s}초 안에 뜨지 않았습니다. 로그: {log_path}")
