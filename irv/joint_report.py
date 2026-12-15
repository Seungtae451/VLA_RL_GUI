"""Which body parts the policy moves, and which the simulator follows.

Per joint group (torso / right arm / left arm / right hand / left hand / other), from one episode:
  cmd   range of the joint targets the policy sent (rad, mean over the group's joints)
  moved range of the joint positions the simulator reached
  err   mean |target - position| (tracking error)
  kp    drive stiffness in the simulation (0 = the joint is not position-controlled)
and a verdict that tells "the policy does not ask for motion" (inference / joint mapping) apart from
"it asks but the robot does not follow" (drive, limits, fixed joint, collision)."""
import re

import numpy as np

GROUPS = (("torso", r"^torso_"), ("right_arm", r"^right_arm_"), ("left_arm", r"^left_arm_"),
          ("right_hand", r"^rj_dg_"), ("left_hand", r"^lj_dg_"))
STILL = 0.02        # rad: less than this over a whole episode counts as not moving


def group_of(name):
    return next((g for g, rx in GROUPS if re.search(rx, name)), "other")


def report(names, cmd, pos, kp=None):
    """names [D], cmd / pos [T, D] (targets / reached positions), kp [D] or None -> {group: {...}}."""
    cmd, pos = np.asarray(cmd, float), np.asarray(pos, float)
    out = {}
    for g in [g for g, _ in GROUPS] + ["other"]:
        idx = [i for i, n in enumerate(names) if group_of(n) == g]
        if not idx:
            continue
        c, p = cmd[:, idx], pos[:, idx]
        r = {"joints": len(idx), "cmd": float(np.ptp(c, 0).mean()), "moved": float(np.ptp(p, 0).mean()),
             "err": float(np.abs(c - p).mean())}
        if kp is not None:
            r["kp"] = float(np.asarray(kp, float)[idx].mean())
        if kp is not None and r["kp"] <= 1e-6:
            r["verdict"] = "위치 제어 안 됨 (stiffness 0: USD에 drive 없음)"
        elif r["cmd"] < STILL:
            r["verdict"] = "정책이 거의 안 움직임 (추론 출력 / 관절 매핑 확인)"
        elif r["moved"] < 0.3 * r["cmd"]:
            r["verdict"] = "명령은 있는데 로봇이 안 따라감 (drive 힘, 관절 한계, 고정, 충돌)"
        elif r["err"] > 0.5 * r["cmd"]:
            r["verdict"] = "따라가지만 오차가 큼 (drive 힘 부족)"
        else:
            r["verdict"] = "정상"
        r["still_joints"] = [names[i] for i in idx if np.ptp(cmd[:, i]) < STILL]
        out[g] = r
    return out


def lines(rep):
    yield f"{'부위':<11}{'관절':>4}{'명령 범위':>10}{'실제 범위':>10}{'오차':>8}{'kp':>10}  판단"
    for g, r in rep.items():
        kp = f"{r['kp']:.0f}" if "kp" in r else "?"
        yield f"{g:<11}{r['joints']:>4}{r['cmd']:>10.3f}{r['moved']:>10.3f}{r['err']:>8.3f}{kp:>10}  {r['verdict']}"


def main(argv=None):
    """python -m irv.joint_report <inference run folder>: the table for each episode already recorded."""
    import json
    import sys
    from pathlib import Path
    run = Path((argv or sys.argv[1:] or ["."])[0])
    s = json.loads((run / "summary.json").read_text("utf-8"))
    names = s.get("action_joints") or s.get("state_joints") or []
    for f in sorted(run.glob("episode_*.npz")):
        d = np.load(f)
        if "act_pos" in d:
            pos = d["act_pos"]
        elif list(s.get("state_joints") or []) == list(names):
            pos = d["vla_state"]
        else:
            print(f"{f.name}: 실제 위치가 기록되지 않음 (action 관절 ≠ state 관절, 새로 돌리면 나옵니다)")
            continue
        print(f.name)
        for ln in lines(report(names, d["vla_action"], pos)):
            print("  " + ln)


if __name__ == "__main__":
    main()
