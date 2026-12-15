# AGENTS.md — install and run VLA_RL_GUI

You are an AI coding agent (Claude Code or similar). A person pointed you at this file, usually with a message like
"https://github.com/Seungtae451/VLA_RL_GUI/blob/main/AGENTS.md 읽고 그대로 따라서 설치하고 실행해 줘".
Do the steps below yourself, in order, without asking the person unless a step says **ASK**.
Talk to the person in the language they wrote to you in (Korean by default for this repository).

What this repository is: a browser GUI (`gui/server.py`, Python standard library) on `127.0.0.1:7893` that loads a
Real_to_sim scene, runs a Pi0.5 checkpoint in it through Isaac Sim, and trains teacher → student RL policies.
It reuses Real_to_sim's Isaac Sim, uv and Python. The person's user manual is `docs/MANUAL.md` (Korean).

Rules for the whole task:
- Never run `sudo`. Do not change shell profiles, global git config or system Python.
- Never ask for, print or write the Anthropic key: the person types it in the GUI (설정).
- Do not modify Real_to_sim's `runs/`, a LeRobot dataset or a checkpoint. Do not run `uv sync` in the person's openpi
  folder without **ASK** (it needs PyPI and can change their training environment).
- Do not open the server to the network (no `0.0.0.0`, no firewall changes). Do not disable TLS verification.
- Report exactly what you did and what you verified. If a step failed, say so with the error output.

## Step 1 — Find Real_to_sim
This repository must sit next to it: `<parent>/Real_to_sim` and `<parent>/VLA_RL_GUI`.
If Real_to_sim is elsewhere, use `REAL_TO_SIM_DIR=/path/Real_to_sim` in front of the commands below.
If it is missing, follow https://github.com/Seungtae451/Real_to_sim/blob/main/AGENTS.md first.

## Step 2 — Get the code
If the current directory is already a clone (`git remote get-url origin` ends in `VLA_RL_GUI` or `VLA_RL_GUI.git`),
run `git pull`. Otherwise `cd <parent> && git clone https://github.com/Seungtae451/VLA_RL_GUI.git && cd VLA_RL_GUI`.

## Step 3 — Install
`bash scripts/setup.sh`. No PyPI or mirror needed: wheels are in `wheels/`, uv and Python 3.12 come from Real_to_sim.
Success: `pxr ...` printed and the self-test ends with `OK`. If Isaac Lab was installed by hand, add
`ISAACLAB_ROOT=/path/IsaacLab`.

## Step 4 — Pi0.5
Use the person's existing openpi checkout (the GUI's step 4 `openpi 폴더`). setup.sh already put openpi-client into
Isaac's python from `wheels/isaac/`. If the checkpoint and openpi venv live on another server, tell the person about
step 4 `학습 서버` mode (docs/MANUAL.md 8.2): it needs passwordless SSH (`ssh-keygen`, `ssh-copy-id`), which the
person sets up.

## Step 5 — Start and check
`tmux new-session -d -s vlarl "bash scripts/run_gui.sh --no-browser"`, then `curl -s 127.0.0.1:7893/api/state | head -c 200`.
Over SSH, give the person: `ssh -N -L 7893:127.0.0.1:7893 <user>@<server>` then http://localhost:7893/.

## Step 6 — Report
Say what you verified and the Isaac runtime shown in the GUI header (`Isaac: isaac62 | local | docker`). Point the
person to the "다음 할 일" banner at the top of the page and to docs/MANUAL.md section 2 for the order of work.

Code map: see [DESIGN.md](DESIGN.md).
