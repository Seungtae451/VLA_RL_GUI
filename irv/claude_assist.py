"""The only place this repository talks to Claude, the way Real_to_sim does it: the `claude` CLI, headless.

Kept to a minimum on purpose:
- Called only for questions local code cannot settle (scene roles when the scores are unsure) or when the person
  presses the analysis button. Never inside a simulation or training loop.
- One `claude -p` call, no tools (`--tools ""`), no MCP, no session saved, JSON answer.
- Every answer is cached by a hash of (purpose, prompt, model): the same question is never paid for twice.
- A daily cap (`claude.max_calls_per_day`) counts real calls; every call is written to data/claude_calls.jsonl.

Auth follows Real_to_sim (real2sim_gui/agent.py):
- `sk-ant-api...` Console API key  -> ANTHROPIC_API_KEY + `--bare`
- `sk-ant-oat...` subscription token (`claude setup-token`) -> CLAUDE_CODE_OAUTH_TOKEN, `--setting-sources project,local`
- no key -> this machine's `claude auth login`
Key sources, first wins: ANTHROPIC_API_KEY, ~/.config/vla_rl_gui/anthropic_key, Real_to_sim's
~/.config/real2sim_gui/anthropic_key (so a key remembered there works here too).
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from . import paths
from .paths import ROOT, real_to_sim_dir

KEY_FILES = [Path.home() / ".config/vla_rl_gui/anthropic_key", Path.home() / ".config/real2sim_gui/anthropic_key"]


class ClaudeUnavailable(RuntimeError):
    pass


class Key:
    value = ""

    @classmethod
    def load(cls):
        if os.environ.get("ANTHROPIC_API_KEY"):
            cls.value = os.environ["ANTHROPIC_API_KEY"].strip()
            return
        for f in KEY_FILES:
            if f.is_file():
                cls.value = f.read_text("utf-8").strip()
                return
        cls.value = ""

    @classmethod
    def set(cls, key, remember=False):
        key = (key or "").strip()
        if key and not re.fullmatch(r"[A-Za-z0-9_\-]{20,300}", key):
            raise ValueError("키 형식이 아닙니다 (API 키 sk-ant-api... 또는 구독 토큰 sk-ant-oat...).")
        cls.value = key
        f = KEY_FILES[0]
        if remember and key:
            f.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(f.parent, 0o700)
            fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as h:
                h.write(key)
        elif not remember and f.exists():
            f.unlink()

    @classmethod
    def masked(cls):
        v = cls.value
        return (v[:7] + "…" + v[-4:]) if len(v) > 12 else ("설정됨" if v else "")

    @classmethod
    def redact(cls, text):
        return text.replace(cls.value, "[API_KEY]") if cls.value and len(cls.value) > 8 else text


def auth_mode():
    if not Key.value:
        return "login"
    return "token" if Key.value.startswith("sk-ant-oat") else "api_key"


def find_claude():
    r2s = real_to_sim_dir()
    for c in (os.environ.get("CLAUDE_BIN"), shutil.which("claude"), str(Path.home() / ".local/bin/claude"),
              str(r2s / ".tools/bin/claude") if r2s else None):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "PYTHONPATH", "PYTHONHOME")}
    mode = auth_mode()
    if mode == "api_key":
        env["ANTHROPIC_API_KEY"] = Key.value
    elif mode == "token":
        env["CLAUDE_CODE_OAUTH_TOKEN"] = Key.value
    env.setdefault("DISABLE_AUTOUPDATER", "1")
    return env


def _iso(mode):
    return {"api_key": ["--bare"], "token": ["--setting-sources", "project,local"]}.get(mode, [])


def _ledger():
    return paths.DATA / "claude_calls.jsonl"


def _today_calls():
    LEDGER = _ledger()
    if not LEDGER.is_file():
        return 0
    day = time.strftime("%Y-%m-%d")
    n = 0
    for line in LEDGER.read_text("utf-8").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        n += int(e.get("day") == day and not e.get("cached") and e.get("called", True))
    return n


def _log(entry):
    LEDGER = _ledger()
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    entry.update(t=time.strftime("%Y-%m-%dT%H:%M:%S"), day=time.strftime("%Y-%m-%d"))
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def usage():
    LEDGER = _ledger()
    rows = []
    if LEDGER.is_file():
        for line in LEDGER.read_text("utf-8").splitlines()[-200:]:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return {"today": _today_calls(), "total_cost_usd": round(sum(r.get("cost_usd") or 0 for r in rows), 4),
            "recent": rows[-20:]}


def _extract_json(text):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < a:
        raise ValueError("JSON 답이 아님")
    return json.loads(text[a:b + 1])


def ask_json(purpose, prompt, project="default", model="", max_calls=5, timeout=180, force=False):
    """One question, one JSON answer. Cached; capped per day. Raises ClaudeUnavailable when it cannot or may not ask."""
    if Key.value == "" and not os.environ.get("ANTHROPIC_API_KEY"):
        Key.load()
    h = hashlib.sha256(json.dumps([purpose, prompt, model]).encode()).hexdigest()[:24]
    cf = paths.CACHE / "claude" / f"{purpose}-{h}.json"
    if cf.is_file() and not force:
        ans = json.loads(cf.read_text("utf-8"))
        _log({"purpose": purpose, "cached": True, "hash": h, "project": project})
        ans["_cached"] = True
        return ans
    if _today_calls() >= int(max_calls):
        raise ClaudeUnavailable(f"오늘 Claude 호출 한도({max_calls}회)를 다 썼습니다. 설정에서 늘리거나 값을 직접 넣으세요.")
    claude = find_claude()
    if not claude:
        raise ClaudeUnavailable("claude 명령이 없습니다 (Real_to_sim의 scripts/setup.sh가 설치합니다).")
    mode = auth_mode()
    cmd = [claude, *_iso(mode), "--strict-mcp-config", "--no-session-persistence", "--tools", "",
           "-p", prompt, "--output-format", "json"] + (["--model", model] if model else [])
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=_env(), cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL)
        out = json.loads(p.stdout[p.stdout.find("{"):] or "{}")
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        _log({"purpose": purpose, "cached": False, "ok": False, "error": f"{type(e).__name__}", "project": project})
        raise ClaudeUnavailable(f"Claude 호출 실패: {type(e).__name__}: {Key.redact(str(e))[:200]}")
    cost = out.get("total_cost_usd")
    if p.returncode != 0 or out.get("is_error"):
        msg = Key.redact(str(out.get("result") or p.stderr or p.stdout))[:300]
        _log({"purpose": purpose, "cached": False, "ok": False, "error": msg[:120], "cost_usd": cost, "project": project})
        raise ClaudeUnavailable(f"Claude 오류: {msg}")
    try:
        ans = _extract_json(str(out.get("result", "")))
    except ValueError:
        _log({"purpose": purpose, "cached": False, "ok": False, "error": "not json", "cost_usd": cost, "project": project})
        raise ClaudeUnavailable("Claude 답을 JSON으로 읽지 못했습니다.")
    cf.parent.mkdir(parents=True, exist_ok=True)
    cf.write_text(json.dumps(ans, ensure_ascii=False, indent=1), "utf-8")
    _log({"purpose": purpose, "cached": False, "ok": True, "hash": h, "cost_usd": cost, "auth": mode,
          "seconds": round(time.time() - t0, 1), "project": project})
    return ans
