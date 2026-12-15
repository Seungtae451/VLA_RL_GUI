"""Pi0.5 inference test in the edited scene: N episodes, success rate, videos, and the rollouts saved as demos.

    <isaac python> irv_isaac/run_inference.py --project default --out data/projects/default/vla_runs/<run> --headless
    ... --livestream 2   (PUBLIC_IP=<server address>)  watch it live from your PC with the Isaac Sim WebRTC client

Action chunks are executed with real-time chunking (vla.rtc, irv/vla/rtc.py; server irv/vla/rtc_server.py) or, with
vla.rtc.enabled = false, the plain way (vla.action_steps actions per chunk, then wait for the next one).
The Pi0.5 server must already listen on --server (the GUI starts it from the chosen checkpoint).
The rollouts (episode_XXX.npz) are what the teacher learns from: teacher_obs + rl_action (behaviour cloning) and
ctrl_joint_pos (the imitation reward's reference trajectory).
"""
import time

from common import ROOT, load, parser, start_app, write_json  # noqa: F401

ap = parser("Pi0.5 inference test")
ap.add_argument("--checkpoint", default="")
ap.add_argument("--server", default="")
ap.add_argument("--episodes", type=int, default=0)
args, app = start_app(ap, cameras=True)
LIVE = bool(getattr(args, "livestream", 0) and int(args.livestream) > 0)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from pathlib import Path  # noqa: E402

from irv.vla import openpi_bridge as ob  # noqa: E402
from irv.vla import rtc as rtc_mod  # noqa: E402
from irv_isaac import labcompat as lc  # noqa: E402
from irv_isaac.pick_place_env import make_env  # noqa: E402

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
task, info = load(args.project)
vla = task["vla"]
rc = {"enabled": True, "timing": "simulated", "delay_steps": "auto", "min_exec": 0, "delay_buffer": 10, **vla.get("rtc", {})}
ckpt = args.checkpoint or vla.get("checkpoint", "")
episodes = args.episodes or int(vla.get("episodes", 5))
hz = float(task["sim"]["control_hz"])
status = {"state": "starting", "checkpoint": ckpt, "episodes": [], "started": time.time(), "live": LIVE,
          "rtc": {k: rc[k] for k in ("enabled", "timing", "delay_steps", "min_exec")}}
write_json(out / "summary.json", status)


def side_by_side(view, small):
    """viewer frame | robot camera (scaled to the same height, nearest neighbour)."""
    if small is None:
        return view
    h = view.shape[0]
    k = max(1, h // small.shape[0])
    s = np.repeat(np.repeat(small, k, 0), k, 1)[:h]
    if s.shape[0] < h:
        s = np.pad(s, ((0, h - s.shape[0]), (0, 0), (0, 0)))
    return np.concatenate([view, s], 1)


def jumps(actions, switches):
    """Mean |a_t - a_{t-1}| at chunk switches vs elsewhere: how visible the chunk boundaries are (RTC: close to 1x)."""
    a = np.asarray(actions)
    if len(a) < 3:
        return None
    d = np.abs(np.diff(a, axis=0)).mean(-1)
    sw = [t - 1 for t in switches if 1 <= t < len(a)]
    other = np.delete(d, sw) if sw else d
    return {"at_switch": float(d[sw].mean()) if sw else None, "elsewhere": float(other.mean()),
            "ratio": float(d[sw].mean() / max(other.mean(), 1e-9)) if sw else None}


try:
    server = args.server or vla["server"]
    status["server"] = server
    client = ob.Pi05Client(vla, server)
    status["server_metadata"] = {k: v for k, v in client.meta.items() if isinstance(v, (str, int, float, list, dict))}
    if rc["enabled"] and not client.meta.get("rtc"):
        print("주의: 이 서버는 RTC를 지원하지 않습니다 (openpi serve_policy.py?). RTC 없이 실행합니다.", flush=True)
        rc["enabled"] = False
        status["rtc"]["enabled"] = False
    cams = [c for c in dict.fromkeys(vla.get("image_keys", {}).values())
            if task["cameras"].get(c, {}).get("enabled", True)]
    record = bool(vla.get("record_video", True))
    env = make_env(task, info, control="vla_absolute", cameras=cams + (["viewer"] if record else []), num_envs=1)
    if LIVE:                                 # the streamed viewport looks where the video camera looks
        from irv import viewcam
        vc = getattr(env, "viewer_cfg", None) or viewcam.resolve(task, info)
        o = lc.T(env.scene.env_origins)[0].cpu().numpy()
        env.sim.set_camera_view([vc["eye"][i] + o[i] for i in range(3)], [vc["target"][i] + o[i] for i in range(3)])
    prompt = client.prompt(task["task_text"])
    D = len(env.act_ids)
    status.update(state="running", prompt=prompt, state_joints=env.vla_names, action_joints=env.act_names, cameras=cams,
                  state_dim=len(env.vla_ids), action_dim=D)
    write_json(out / "summary.json", status)
    print(f"state {len(env.vla_ids)}D, action {D}D, cameras {cams}, RTC {'on' if rc['enabled'] else 'off'} "
          f"({rc['timing']}), live view {'on' if LIVE else 'off'}", flush=True)
    try:
        import imageio.v2 as imageio
    except ImportError:
        imageio = None
    act_mode = vla.get("action", "absolute")
    pacer = rtc_mod.Pacer(hz if (LIVE or rc["timing"] == "realtime") else 0)
    obs, _ = env.reset()
    for ep in range(episodes):
        rec = {"teacher_obs": [], "rl_action": [], "ctrl_joint_pos": [], "vla_action": [], "vla_state": [], "act_pos": []}
        frames = []
        vision = []          # (step, {model image key: image}, masks): what the policy got at each inference
        cur = {}

        def observe():
            """Snapshot of what the server sees now (images, state); the request itself is made by infer()."""
            q = lc.T(env.robot.data.joint_pos)[0]
            cur["state"] = q[env.vla_ids].cpu().numpy()
            cur["act_state"] = q[env.act_ids].cpu().numpy()
            cur["imgs"] = {n: im[0].cpu().numpy().astype(np.uint8) for n, im in obs.get("images", {}).items() if n != "viewer"}

        def infer(prev, d, s):
            """prev: absolute joint targets [L, D] (or None) -> new chunk of absolute joint targets [H, D]."""
            snap = dict(cur)
            snap_step = steps
            r = None
            if prev is not None and rc["enabled"]:
                r = {"prev_actions": ob.targets_to_chunk(prev, snap["act_state"], act_mode), "inference_delay": d,
                     "start_index": s}
            chunk = client.infer(snap["imgs"], snap["state"], prompt, rtc=r, want_images=record)
            if record:
                last = getattr(client, "last", {}) or {}
                mi = last.get("model_images")
                vision.append((snap_step, mi if mi else getattr(client, "sent_images", {}),
                               last.get("model_image_mask") or {}, "model" if mi else "sent"))
            if chunk.shape[-1] < D:
                raise RuntimeError(f"서버 action 차원 {chunk.shape[-1]} < 로봇 action 관절 {D}개. vla.action_joints를 확인하세요.")
            return ob.chunk_to_targets(chunk, snap["act_state"], act_mode, dims=D)

        runner = rtc_mod.ChunkRunner(
            infer, mode="rtc" if rc["enabled"] else "naive", action_steps=int(vla.get("action_steps", 8)),
            min_exec=int(rc.get("min_exec") or vla.get("action_steps", 8)), delay_steps=rc["delay_steps"],
            timing=rc["timing"], control_hz=hz, delay_buffer=int(rc.get("delay_buffer", 10)))
        done = False
        steps = 0
        switches = []
        t0 = time.time()
        while not done and app.is_running():
            n_inf = len(runner.log)
            before = id(runner.chunk)
            a = runner.step(observe)
            if id(runner.chunk) != before and steps > 0:
                switches.append(steps)
            q = lc.T(env.robot.data.joint_pos)[0]
            tgt = torch.tensor(a, device=env.device, dtype=torch.float32).unsqueeze(0)
            rec["teacher_obs"].append(obs["teacher"][0].cpu().numpy())
            rec["ctrl_joint_pos"].append(q[env.ctrl_ids].cpu().numpy())
            rec["vla_state"].append(q[env.vla_ids].cpu().numpy())
            rec["act_pos"].append(q[env.act_ids].cpu().numpy())
            full = env.q_target.clone()
            full[:, env.act_ids] = tgt
            rec["rl_action"].append(env.rl_from_targets(full[:, env.ctrl_ids])[0].cpu().numpy())
            rec["vla_action"].append(tgt[0].cpu().numpy())
            if record and "images" in obs and "viewer" in obs["images"] and steps % 2 == 0:
                view = obs["images"]["viewer"][0].cpu().numpy().astype(np.uint8)
                robot_cam = next((obs["images"][c][0].cpu().numpy().astype(np.uint8) for c in cams if c in obs["images"]), None)
                frames.append(side_by_side(view, robot_cam))
            obs, r, term, trunc, _ = env.step(tgt)
            done = bool(term[0] or trunc[0])
            steps += 1
            pacer.wait()
            if len(runner.log) != n_inf and len(runner.log) % 5 == 0:
                last = runner.log[-1]
                print(f"  step {steps}: 추론 {len(runner.log)}회, 지연 {last['delay']} step, {last['latency_ms']:.0f} ms",
                      flush=True)
        runner.wait()
        succ = bool(env.last_success[0])
        np.savez_compressed(out / f"episode_{ep:03d}.npz", success=succ, chunk_switch=np.asarray(switches, np.int32),
                            **{k: np.stack(v) for k, v in rec.items()})
        vid = None
        if frames:
            from irv.video import write_video
            vid, how = write_video(out / f"episode_{ep:03d}.mp4", frames, fps=max(1, int(hz) // 2))
            print(f"영상: {vid or '저장 못 함'} ({how})", flush=True)
            if (vid is None or vid.endswith(".gif")) and imageio is not None:   # stills too, as before
                for i, fr in enumerate(frames[:: max(1, len(frames) // 6)]):
                    imageio.imwrite(out / f"episode_{ep:03d}_{i}.png", fr)
        vis_vid = None
        if vision:
            from irv.video import tile, write_video
            kind = "model input (after training transforms)" if vision[0][3] == "model" else "images sent to server"
            tiles = [t for t in (tile(im, mk, f"{kind} | step {st} | inference {i}") for i, (st, im, mk, _) in
                                 enumerate(vision)) if t is not None]
            if tiles:
                if imageio is not None:
                    imageio.imwrite(out / f"episode_{ep:03d}_vision.png", tiles[0])
                per_s = len(tiles) / max(steps / max(hz, 1), 1e-3)          # inferences per simulated second
                vis_vid, how = write_video(out / f"episode_{ep:03d}_vision.mp4", tiles, fps=max(1, round(per_s)))
                print(f"정책 입력 영상: {vis_vid or '저장 못 함'} ({kind}, {how})", flush=True)
        lat = [x["latency_ms"] for x in runner.log[1:]] or [x["latency_ms"] for x in runner.log]
        from irv import joint_report as jr
        kp = None
        for attr in ("joint_stiffness", "default_joint_stiffness"):
            v = getattr(env.robot.data, attr, None)
            if v is not None:
                kp = lc.T(v)[0][env.act_ids].cpu().numpy()
                break
        jrep = jr.report(env.act_names, np.stack(rec["vla_action"]), np.stack(rec["act_pos"]), kp)
        print("관절 부위별 움직임 (rad):\n  " + "\n  ".join(jr.lines(jrep)), flush=True)
        status["episodes"].append({
            "episode": ep, "success": succ, "steps": steps, "seconds": round(time.time() - t0, 1), "video": vid,
            "vision_video": vis_vid, "joints": jrep,
            "inferences": len(runner.log), "latency_ms": round(float(np.mean(lat)), 1) if lat else None,
            "delays": sorted({x["delay"] for x in runner.log}), "smoothness": jumps(rec["vla_action"], switches),
            "rtc_used": bool(getattr(client, "last", {}).get("rtc", {}).get("used")),
            "prefix_source": getattr(client, "last", {}).get("rtc", {}).get("prefix_source")})
        status["success_rate"] = sum(e["success"] for e in status["episodes"]) / len(status["episodes"])
        write_json(out / "summary.json", status)
        sm = status["episodes"][-1]["smoothness"] or {}
        print(f"episode {ep}: {'성공' if succ else '실패'} ({steps} steps, 추론 {len(runner.log)}회, "
              f"청크 경계 튐 x{sm.get('ratio') or 0:.2f})", flush=True)
        if ep + 1 < episodes:
            obs, _ = env.reset()
    status["state"] = "done"
except SystemExit as e:
    status.update(state="failed", error=str(e))
    raise
except Exception as e:  # noqa: BLE001
    status.update(state="failed", error=f"{type(e).__name__}: {e}")
    raise
finally:
    status["finished"] = time.time()
    write_json(out / "summary.json", status)
    app.close()
