#!/usr/bin/env bash
# Install VLA_RL_GUI next to Real_to_sim.
#   bash scripts/setup.sh                    GUI + scene editing (.venv with usd-core, Pillow)
#   bash scripts/setup.sh --openpi-client    also put openpi-client into the Isaac Sim python Real_to_sim uses
#   bash scripts/setup.sh --openpi           also clone openpi (~/openpi) and run `uv sync` there (Pi0.5 server env)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
say(){ printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn(){ printf '\033[1;33m!!\033[0m %s\n' "$*"; }
OPENPI_CLIENT=0; OPENPI=0
for a in "$@"; do case "$a" in --openpi-client) OPENPI_CLIENT=1;; --openpi) OPENPI=1; OPENPI_CLIENT=1;; esac; done

R2S=""
for d in "${REAL_TO_SIM_DIR:-}" ../Real_to_sim ../real_to_sim ../Real_to_sim_gui; do
  [ -n "$d" ] && [ -d "$d/robots" ] && { R2S="$(cd "$d" && pwd)"; break; }
done
if [ -n "$R2S" ]; then say "Real_to_sim: $R2S"; else
  warn "Real_to_sim을 찾지 못했습니다. 이 폴더와 같은 위치에 두세요:  git clone --recursive https://github.com/Seungtae451/Real_to_sim.git ../Real_to_sim"
fi

PY=python3
command -v "$PY" >/dev/null || { echo "python3가 없습니다"; exit 1; }
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then uv venv -q .venv --python 3.12 || "$PY" -m venv .venv
  elif [ -n "$R2S" ] && [ -x "$R2S/.tools/bin/uv" ]; then "$R2S/.tools/bin/uv" venv -q .venv --python 3.12 || "$PY" -m venv .venv
  else "$PY" -m venv .venv; fi
fi
say "패키지 설치 (usd-core, Pillow, numpy)"
if [ -x .venv/bin/pip ]; then .venv/bin/pip install -q ${PYPI_MIRROR:+-i "$PYPI_MIRROR"} usd-core pillow numpy
else (command -v uv >/dev/null && uv pip install -q -p .venv/bin/python ${PYPI_MIRROR:+-i "$PYPI_MIRROR"} usd-core pillow numpy) \
  || "$R2S/.tools/bin/uv" pip install -q -p .venv/bin/python ${PYPI_MIRROR:+-i "$PYPI_MIRROR"} usd-core pillow numpy; fi
.venv/bin/python -c "import pxr, PIL; print('pxr', pxr.Usd.GetVersion())"

if [ "$OPENPI" = 1 ]; then
  OP="${OPENPI_DIR:-$HOME/openpi}"
  [ -d "$OP/.git" ] || git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git "$OP"
  command -v uv >/dev/null || { warn "uv가 없습니다: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
  say "openpi 환경 (uv sync, 수 분)"
  (cd "$OP" && GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .)
fi

if [ "$OPENPI_CLIENT" = 1 ]; then
  OP="${OPENPI_DIR:-$HOME/openpi}"
  ISPY=""
  [ -n "$R2S" ] && [ -x "$R2S/envs/isaac62/bin/python" ] && ISPY="$R2S/envs/isaac62/bin/python"
  [ -z "$ISPY" ] && [ -n "${ISAACLAB_ROOT:-}" ] && ISPY="$ISAACLAB_ROOT/isaaclab.sh -p"
  if [ -z "$ISPY" ]; then warn "Isaac Sim python을 찾지 못했습니다. ISAACLAB_ROOT=<Isaac Lab 경로> 를 붙여 다시 실행하세요 (docker 방식은 실행할 때 자동 설치)."
  elif [ -d "$OP/packages/openpi-client" ]; then say "openpi-client → $ISPY"; $ISPY -m pip install -q "$OP/packages/openpi-client"
  else $ISPY -m pip install -q websockets msgpack; warn "openpi 폴더가 없어 websockets/msgpack만 설치했습니다. 실행 때 $OP/packages/openpi-client/src 를 찾습니다."; fi
fi

say "자체 테스트"
.venv/bin/python -m unittest discover -s tests -p 'test_scene*.py' -q 2>&1 | tail -3
.venv/bin/python -m unittest tests.test_gui -q 2>&1 | tail -3 || true
say "완료. 시작:  bash scripts/run_gui.sh   (http://127.0.0.1:7890/)"
