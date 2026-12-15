"""Turn the training layout (irv/vla/openpi_load.py describe: config repack transform + LeRobot meta) into the
task settings the simulator uses, so nobody types joint orders by hand:

  state / action names  -> vla.state_joints / vla.action_joints (URDF joint names, same order as the dataset)
  repack transform      -> vla.state_key, vla.image_keys (policy key -> simulator camera)
  image shapes          -> camera width / height
  fps                   -> sim.control_hz (physics Hz adjusted so the control step is a whole number of physics steps)
  dataset task text     -> vla.prompt when it is empty
"""
import copy
import re

SUFFIXES = (".pos", "_pos", ".position", "_position", ".q", "_q", ".angle", "_angle", "_joint", ".joint")
PREFIXES = ("observation.state.", "observation.", "state.", "action.", "actions.", "joint.", "joints.")


def _norm(n):
    n = n.strip().lower()
    for p in PREFIXES:
        if n.startswith(p):
            n = n[len(p):]
    for s in SUFFIXES:
        if n.endswith(s):
            n = n[: -len(s)]
    return n


def match_names(names, urdf_names):
    """Dataset names -> URDF joint names. Returns (matched list or None, unmatched names)."""
    if not names:
        return None, []
    table = {}
    for u in urdf_names:
        table.setdefault(u.lower(), u)
        table.setdefault(_norm(u), u)
    out, missing = [], []
    for n in names:
        hit = table.get(n.lower()) or table.get(_norm(n))
        if hit is None:
            # "right_arm_joint_0" / "rarm_0" style: try removing "joint" and separators
            k = re.sub(r"[^a-z0-9]", "", _norm(n).replace("joint", ""))
            hit = next((u for u in urdf_names if re.sub(r"[^a-z0-9]", "", u.lower()) == k), None)
        if hit is None:
            missing.append(n)
        else:
            out.append(hit)
    return (out if not missing else None), missing


def from_sources(lists, dim, urdf_names):
    """A joint order from the fork's code / dataset files (openpi_load.joint_name_sources): the lists whose names all
    match URDF joints and whose length is the state / action dimension. Returns (names or None, source, other
    candidates). Several different matching lists: the first one is used and the report names the others."""
    hits, near = [], []
    for c in lists:
        m, missing = match_names(c["names"], urdf_names)
        if m is None:
            continue
        if dim and len(m) != int(dim):
            near.append(f"{c['source']} ({len(m)}개)")
            continue
        if not any(h[0] == m for h in hits):
            hits.append((m, c["source"]))
    if not hits:
        return None, "", near
    src = hits[0][1] + (f" (다른 후보 {len(hits) - 1}개: {', '.join(h[1] for h in hits[1:3])})" if len(hits) > 1 else "")
    return hits[0][0], src, near


def camera_for(dataset_key):
    """Simulator camera name for a dataset image key (head / wrist = right palm / wrist_left = left palm)."""
    k = dataset_key.lower()
    if "wrist" in k or "hand" in k or "palm" in k:
        if "left" in k or re.search(r"(^|[^a-z])l(_|$)", k):
            return "wrist_left"
        return "wrist"
    return "head"


# RB-Y1 + DG-5F mounts (camera frame: +X forward, +Z up, in the parent link's frame; see README "카메라 위치").
#  head: on the pan-tilt head (link_head_2, whose +X is the robot's front), pitched 20 deg down (the person's setting,
#        2026-12-15); the head joints (head_0 yaw, head_1 pitch) in the initial joint values add to it.
#  wrist: on the palm side of the wrist, looking forward along the fingers. In the DG-5F palm frame the fingers point
#        +Z and the palm faces +X (fingers flex towards +X, the thumb sits on +X). The wrist is ~7 cm below the palm
#        origin (rj_dg_palm: base +0.0698 z), the camera ~5 cm out on the palm side, tilted 20 deg towards the palm.
CAM_DEFAULTS = {
    "head": {"parent": "link_head_2", "pos": [0.06, 0.0, 0.03], "rpy_deg": [0.0, 20.0, 0.0], "focal_length": 18.0},
    "wrist": {"parent": "rl_dg_palm", "pos": [0.05, 0.0, -0.05], "rpy_deg": [0.0, -70.0, 0.0], "focal_length": 12.0},
    "wrist_left": {"parent": "ll_dg_palm", "pos": [0.05, 0.0, -0.05], "rpy_deg": [0.0, -70.0, 0.0], "focal_length": 12.0},
}


def physics_for(fps, physics_hz=120):
    """Smallest physics rate >= physics_hz that is a whole multiple of fps."""
    fps = int(round(fps))
    k = max(1, -(-int(physics_hz) // fps))
    return fps * k


def apply(task, desc, urdf_names):
    """(new task, report lines, ok). ok is False when the joint names could not be matched; then the joint lists
    are left as they were and the report says which names were not found."""
    t = copy.deepcopy(task)
    v = t["vla"]
    rep, ok = [], True
    st, ac = desc.get("state") or {}, desc.get("action") or {}
    rep.append(f"학습 config {desc.get('config')} · 데이터셋 {desc.get('dataset') or '못 찾음'} (repo_id {desc.get('repo_id')})")
    for what, d, key in (("state", st, "state_joints"), ("action", ac, "action_joints")):
        names = d.get("names")
        m, why = None, ""
        if not names:
            why = f"데이터셋 meta/info.json에 '{d.get('dataset_key')}' 이름 목록이 없습니다"
        else:
            m, missing = match_names(names, urdf_names)
            if m is None:
                why = f"meta/info.json 이름 중 URDF에 없는 것 {len(missing)}개: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}"
        src = f"{d.get('dataset_key')} (meta/info.json)"
        if m is None:
            m, src, others = from_sources(desc.get("name_lists") or [], d.get("dim"), urdf_names)
            if m is None:
                ok = False
                rep.append(f"{what}: {why}. 학습 코드 / 데이터셋 파일에서도 {d.get('dim')}개짜리 관절 이름 목록을 찾지 못했습니다"
                           f"{' (후보: ' + '; '.join(others[:4]) + ')' if others else ''}. 관절 순서를 직접 넣어 주세요.")
                continue
            rep.append(f"{what}: {why} → 학습 코드의 목록을 씁니다: {src}")
        v[key] = m
        rep.append(f"{what} {len(m)}차원 ← {src}: {' '.join(m[:6])} ... {m[-1]}")
    if v.get("action_joints") == v.get("state_joints"):
        v["action_joints"] = []
    if st.get("policy_key"):
        v["state_key"] = st["policy_key"]
    imgs = desc.get("images") or []
    if imgs:
        keys, used = {}, {}
        for im in imgs:
            cam = camera_for(im["dataset_key"])
            if cam in used:                          # two dataset cameras on one simulator camera: make another
                cam = f"{cam}_{len(used)}"
            used[cam] = im["dataset_key"]
            keys[im["policy_key"]] = cam
            c = t["cameras"].get(cam) or copy.deepcopy(CAM_DEFAULTS.get(cam.split("_")[0] if cam not in CAM_DEFAULTS else cam,
                                                                       CAM_DEFAULTS["head"]))
            c["enabled"] = True
            if im.get("hw"):
                c["height"], c["width"] = int(im["hw"][0]), int(im["hw"][1])
            c.setdefault("width", 224)
            c.setdefault("height", 224)
            t["cameras"][cam] = c
        v["image_keys"] = keys
        for name, c in t["cameras"].items():         # cameras the policy does not read stay off (viewer is separate)
            if isinstance(c, dict) and name != "viewer" and name not in used:
                c["enabled"] = False
        rep.append("카메라: " + ", ".join(f"{used[c]} → {c} ({t['cameras'][c]['width']}x{t['cameras'][c]['height']})" for c in used))
    if desc.get("fps"):
        fps = int(round(float(desc["fps"])))
        t["sim"]["control_hz"] = fps
        t["sim"]["physics_hz"] = physics_for(fps, t["sim"].get("physics_hz", 120))
        rep.append(f"제어 {fps} Hz (데이터셋 fps), 물리 {t['sim']['physics_hz']} Hz")
    v["action"] = "absolute"          # openpi's output transforms already turn delta actions back into absolute
    if desc.get("delta_actions"):
        rep.append("학습은 delta action: openpi 출력 변환이 절대값으로 되돌리므로 시뮬레이터는 absolute로 받습니다")
    if not (v.get("prompt") or "").strip() and desc.get("tasks"):
        v["prompt"] = desc["tasks"][0]
        rep.append(f"프롬프트: 데이터셋 task '{v['prompt']}'")
    nd = desc.get("norm_dims") or {}
    if nd and st.get("names") and nd.get("state") and nd["state"] != len(st["names"]):
        rep.append(f"주의: norm stats state {nd['state']}차원 ≠ 데이터셋 state {len(st['names'])}차원")
    v["layout_from_training"] = {"config": desc.get("config"), "dataset": desc.get("dataset"), "ok": ok}
    return t, rep, ok
