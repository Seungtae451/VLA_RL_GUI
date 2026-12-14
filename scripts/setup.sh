#!/usr/bin/env bash
# One-time setup, safe to re-run. No PyPI and no mirror needed: everything comes from GitHub.
#
#   cd <folder with Real_to_sim>
#   git clone https://github.com/Seungtae451/VLA_RL_GUI.git && cd VLA_RL_GUI
#   bash scripts/setup.sh
#
# What it uses, all from git clones:
#   wheels/gui/    usd-core, Pillow, numpy for this repository's .venv (Linux x86_64, CPython 3.12), SHA256 checked
#   wheels/isaac/  openpi-client + websockets + msgpack for the Isaac Sim python (3.11 / 3.12), installed --no-deps
#   uv and Python 3.12 from the sibling Real_to_sim (its .tools/bin/uv or wheels/tools/uv-*.whl, its uv-managed 3.12)
# Options:  REAL_TO_SIM_DIR=/path/Real_to_sim   ISAAC_PYTHON=/path/python   ISAACLAB_ROOT=/path/IsaacLab   SKIP_ISAAC=1
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m!! %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31m%s\033[0m\n' "$*"; exit 1; }
if [ -n "${PYTHONPATH:-}" ] || [ -n "${PYTHONHOME:-}" ]; then
  echo "Ignoring PYTHONPATH=${PYTHONPATH:-} PYTHONHOME=${PYTHONHOME:-} (ROS / conda)"; unset PYTHONPATH PYTHONHOME
fi
unset PIP_NO_BUILD_ISOLATION UV_NO_BUILD_ISOLATION VIRTUAL_ENV
export UV_SYSTEM_CERTS="${UV_SYSTEM_CERTS:-true}" UV_NO_PROGRESS=1
[ "$(uname -m)" = "x86_64" ] || warn "이 저장소의 wheels/는 Linux x86_64용입니다 ($(uname -m))."

say "Real_to_sim (옆 폴더)"
R2S=""
for d in "${REAL_TO_SIM_DIR:-}" ../Real_to_sim ../real_to_sim ../Real_to_sim_gui; do
  [ -n "$d" ] && [ -d "$d/robots" ] && { R2S="$(cd "$d" && pwd)"; break; }
done
if [ -n "$R2S" ]; then echo "ok  $R2S"; else
  die "Real_to_sim을 찾지 못했습니다. 이 폴더와 나란히 두세요:
  cd $(dirname "$ROOT") && git clone --recursive https://github.com/Seungtae451/Real_to_sim.git && (cd Real_to_sim && bash scripts/setup.sh)
  다른 곳에 있으면: REAL_TO_SIM_DIR=/path/Real_to_sim bash scripts/setup.sh"
fi

say "동봉 패키지 (wheels/)"
for first in wheels/*/*.whl.part00; do
  [ -e "$first" ] || continue
  whl="${first%.part00}"
  [ -f "$whl" ] || { cat "$whl".part* > "$whl.tmp" && mv "$whl.tmp" "$whl"; }
done
(cd wheels && sha256sum -c --quiet SHA256SUMS) || die "wheels/가 깨졌습니다 (clone이 중간에 끊김?). git pull 후 다시 실행하세요."
echo "ok  $(find wheels -name '*.whl' | wc -l)개, SHA256 확인"

say "uv"
export PATH="$ROOT/.tools/bin:$R2S/.tools/bin:$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  UVW="$(ls "$R2S"/wheels/tools/uv-*.whl 2>/dev/null | tail -1 || true)"
  [ -n "$UVW" ] || die "uv가 없습니다. Real_to_sim에서 먼저 bash scripts/setup.sh 를 실행하세요."
  mkdir -p .tools/bin
  if command -v python3 >/dev/null; then
    python3 - "$UVW" "$ROOT/.tools/bin/uv" <<'PY'
import os, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    name = next(n for n in z.namelist() if n.endswith("/scripts/uv"))
    open(sys.argv[2], "wb").write(z.read(name))
os.chmod(sys.argv[2], 0o755)
PY
  else
    unzip -o -j -q "$UVW" '*/scripts/uv' -d .tools/bin && chmod +x .tools/bin/uv
  fi
fi
uv --version
UVMIN="$(uv --version | awk '{print $2}' | cut -d. -f2)"; [ "$(uv --version | awk '{print $2}' | cut -d. -f1)" = 0 ] && [ "${UVMIN:-9}" -lt 9 ] && export UV_NATIVE_TLS=1

say "Python 3.12"
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if uv python find 3.12 >/dev/null 2>&1; then PY="$(uv python find 3.12)"
  elif [ -x "$R2S/.venv/bin/python" ] && "$R2S/.venv/bin/python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    PY="$(readlink -f "$R2S/.venv/bin/python")"
  else
    echo "Python 3.12이 없어 uv가 GitHub(python-build-standalone)에서 받습니다 (약 30 MB)."
    uv python install 3.12 || die "Python 3.12을 받지 못했습니다. sudo apt-get install -y python3.12 후 다시 실행하거나 PYTHON=/path/python3.12 를 붙이세요."
    PY="$(uv python find 3.12)"
  fi
fi
uv venv -q --allow-existing -p "$PY" .venv
VER="$(.venv/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "venv: .venv (Python $VER, $PY)"

say "GUI 패키지 (오프라인)"
if [ "$VER" = "3.12" ]; then
  uv pip install -q -p .venv/bin/python --offline --no-index --find-links wheels/gui -r requirements.txt
else
  warn "Python $VER: 동봉 패키지는 3.12용이라 인덱스에서 받습니다 (네트워크 필요)."
  uv pip install -q -p .venv/bin/python --find-links wheels/gui usd-core pillow numpy
fi
.venv/bin/python -c "from pxr import Usd; import PIL, numpy; print('pxr', Usd.GetVersion(), '· Pillow', PIL.__version__, '· numpy', numpy.__version__)"

say "Isaac Sim python에 openpi-client (Pi0.5 서버와 통신, 오프라인)"
ISAAC_DONE=0
install_isaac() {   # $1 = python command (may be "isaaclab.sh -p"), $2 = label
  local pyv
  pyv="$($1 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null | tail -1)" || return 1
  case "$pyv" in 3.11|3.12) ;; *) warn "$2: Python $pyv (동봉 휠은 3.11/3.12)"; return 1;; esac
  if [[ "$1" == *"/envs/isaac62/bin/python" ]]; then
    uv pip install -q -p "$1" --offline --no-index --no-deps --find-links wheels/isaac -r requirements-isaac.txt
  else
    $1 -m pip install -q --no-index --no-deps --find-links wheels/isaac -r requirements-isaac.txt
  fi
  $1 -c "import openpi_client, websockets, msgpack; print('ok  $2: openpi_client', 'websockets', websockets.__version__)" | tail -1
  ISAAC_DONE=1
}
if [ "${SKIP_ISAAC:-0}" = "1" ]; then echo "SKIP_ISAAC=1: 건너뜀"
else
  [ -n "${ISAAC_PYTHON:-}" ] && install_isaac "$ISAAC_PYTHON" "ISAAC_PYTHON" || true
  [ -x "$R2S/envs/isaac62/bin/python" ] && install_isaac "$R2S/envs/isaac62/bin/python" "Isaac Sim 6.2 (Real_to_sim/envs/isaac62)" || true
  ILR="${ISAACLAB_ROOT:-}"
  [ -z "$ILR" ] && [ -f "$R2S/settings.json" ] && ILR="$(python3 -c "import json;print(json.load(open('$R2S/settings.json')).get('isaaclab_root',''))" 2>/dev/null || true)"
  [ -z "$ILR" ] && [ -f data/settings.json ] && ILR="$(python3 -c "import json;print(json.load(open('data/settings.json')).get('isaaclab_root',''))" 2>/dev/null || true)"
  ILR="${ILR/#\~/$HOME}"
  [ -n "$ILR" ] && [ -x "$ILR/isaaclab.sh" ] && install_isaac "$ILR/isaaclab.sh -p" "Isaac Lab ($ILR)" || true
  if [ "$ISAAC_DONE" = 0 ]; then
    if command -v docker >/dev/null; then echo "docker 방식: 실행할 때 wheels/isaac에서 자동 설치합니다 (네트워크 불필요)."
    else warn "Isaac Sim python을 찾지 못했습니다. Real_to_sim에서 setup.sh --isaac62 를 하거나 ISAACLAB_ROOT=<경로> 를 붙여 다시 실행하세요."; fi
  fi
fi

say "Pi0.5 서버 (openpi)"
OP="${OPENPI_DIR:-$HOME/openpi}"
if [ -d "$OP/.venv" ]; then echo "ok  $OP (기존 openpi 환경 사용; 서버는 uv run --no-sync 로 띄워 네트워크를 쓰지 않습니다)"
else
  warn "openpi 환경이 없습니다 ($OP/.venv). Pi0.5를 학습한 서버라면 그 openpi 폴더를 GUI 4단계 'openpi 폴더'에 넣으세요.
   새로 만들려면 JAX/CUDA 패키지(수 GB)가 필요해 이 저장소에 담을 수 없습니다: git clone https://github.com/Physical-Intelligence/openpi.git ~/openpi && cd ~/openpi && uv sync"
fi

say "자체 테스트"
.venv/bin/python -m unittest tests.test_scene_edit tests.test_gui 2>&1 | tail -1

say "완료. 시작:  bash scripts/run_gui.sh   (http://127.0.0.1:7890/)"
