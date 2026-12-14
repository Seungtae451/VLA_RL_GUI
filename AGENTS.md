# AGENTS.md — install and run VLA_RL_GUI

You are an AI coding agent. Do these steps yourself, in order. Talk to the person in Korean unless they wrote otherwise.
Never run `sudo`; never ask for or write the Anthropic key (the person types it in the GUI).

1. Find Real_to_sim: this repository must sit next to it (`<parent>/Real_to_sim`, `<parent>/VLA_RL_GUI`).
   If it is missing, follow https://github.com/Seungtae451/Real_to_sim/blob/main/AGENTS.md first.
2. `bash scripts/setup.sh`. No PyPI or mirror needed: wheels are in `wheels/`, uv and Python 3.12 come from Real_to_sim. Success: `pxr ...` printed and tests OK.
3. Pi0.5: use the person's existing openpi checkout (set `openpi 폴더` in step 4 of the GUI). setup.sh already put
   openpi-client into Isaac's python from `wheels/isaac/`. Do not run `uv sync` for openpi without asking (it needs PyPI).
4. Start: `tmux new-session -d -s vlarl "bash scripts/run_gui.sh --no-browser"`; check `curl -s 127.0.0.1:7893/api/state | head -c 200`.
   Over SSH, give the person: `ssh -N -L 7893:127.0.0.1:7893 <user>@<server>` then http://localhost:7893/.
5. Report what you verified, and the Isaac runtime shown in the GUI header (`Isaac: isaac62 | local | docker`).

Code map: `irv/` (stdlib + pxr + torch, no Isaac), `irv_isaac/` (runs inside Isaac Lab), `gui/` (stdlib server + page),
`configs/` (task defaults, reward presets), `tests/` (run with `python -m unittest discover -s tests`).
