# VLA RL GUI — design

Developer notes on why the tool works the way it does. For usage see [docs/MANUAL.md](docs/MANUAL.md) (Korean).

## Intent
Take a Pi0.5 checkpoint trained with the person's own openpi fork (60-D "wuji openpi") and see it run in the
Real_to_sim scene (RB-Y1 + Tesollo DG-5F-M, green workbench, black box), then use it as the teacher's starting point
for teacher → student RL. One browser GUI, run on the GPU server next to Real_to_sim.

## Non-goals
- No network installs: setup uses wheels in `wheels/` and uv / Python from Real_to_sim. No mirror.
- No Claude calls inside simulation or training loops (cost); only on an unsure scene role or a button press.
- Never modify the source usdz, the LeRobot dataset or the checkpoint.
- No multi-user, no auth: the server binds to 127.0.0.1 and checks the Host header.

## Layout
```
irv/            core, no Isaac: config, scene_edit (pxr), roles, urdf, reward, rl/, jobs (queue), video, joint_report
irv/vla/        openpi_load (runs in the openpi venv), openpi_bridge (calls it), rtc + rtc_server (RTC policy server),
                layout (training layout → task settings, joint name mapping), remote (SSH + tunnel to the training server)
irv_isaac/      runs inside Isaac Lab 2.x / 3.x: pick_place_env, run_inference, train, play, labcompat (2.x/3.x shim)
gui/            stdlib http.server + one page (page.html, no build step)
configs/        task_default.json, reward presets
tests/          python -m unittest discover -s tests (Isaac-free; openpi-dependent tests skip without it)
```

## Decisions
- **openpi loading** (user asked): exactly like Seungtae451/pi0.5_analyzer: the openpi folder's `.venv/bin/python`,
  cwd = openpi, train config by registered name or `file.py:VAR`, norm stats from checkpoint `assets/`, offline
  PaliGemma tokenizer. Missing norm stats are computed from the dataset once (openpi `compute_norm_stats` logic, capped
  frames) into `computed_norm_stats/` (user asked).
- **RTC** (user asked): Black et al. 2025 Algorithm 1 (guided inpainting, PiGDM, soft exp prefix mask, β clip) in
  `rtc_server.py`, same websocket protocol as openpi's server. Prefix actions go back into model space through the
  config's input transforms; forks whose transforms reject output-space actions use DeltaActions/Normalize/Pad only,
  else the last raw chunk.
- **Training on another server** (user decision 2026-12-14): `vla.remote` runs the policy server there over SSH and
  tunnels the port; a handful of files are copied to `~/.vla_rl_gui_remote`, nothing installed.
- **Joint order is never typed by hand** (user asked): read from the config repack transform and dataset
  `meta/info.json` names; names in another scheme are mapped by body part + finger word + numbers
  (`layout.structural_match`), names with no part words fall back to the URDF policy order only when the count fits
  and the report says it is a guess. Then lists found by AST-parsing the fork's code.
- **Cameras**: RB-Y1 ships none. Mounts follow the real robot (user, 2026-12-15): head on link_head_2 pitched 20° down;
  wrist cams on the palm side looking along the fingers. The policy-input view is saved per episode (`*_vision.mp4`).
- **One job at a time** (user asked): every job kind shares one FIFO queue across projects (one GPU, one Isaac Sim);
  the next starts only after the previous job's processes exited; queued jobs can be cancelled.
- **Object placement**: `table_anchor` [front/back, left/right] in -1..1 seen from the robot (head camera), snapped to
  the workbench bbox axes. Orange box default [-0.5, 0.5] (user asked, 2026-12-15).
- **GUI** follows the look of Seungtae451/subtask_labeling_gui (dark panels, pills, status dots) and is organised
  around the person's next action: a "다음 할 일" banner and per-step status in the left list.

## Open risks
Pi0.5 success in sim depends on camera mounts, initial joint values and drive gains matching the real robot; the hand
close pose and camera offsets are estimates until checked against real data.
