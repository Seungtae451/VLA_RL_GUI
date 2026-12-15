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


FINGERS = {"thumb": 1, "index": 2, "middle": 3, "ring": 4, "pinky": 5, "little": 5, "small": 5}
PART_WORDS = {
    "torso": ("torso", "waist", "trunk", "body", "spine", "lift", "chest"),
    "head": ("head", "neck"),
    "hand": ("hand", "finger", "fingers", "dg", "dg5f", "gripper", "palm") + tuple(FINGERS),
    "arm": ("arm", "shoulder", "elbow", "wrist", "forearm", "upperarm"),
    "wheel": ("wheel",),
}
RIGHT, LEFT = ("r", "right", "rt", "rgt"), ("l", "left", "lt", "lft")


def _tokens(name):
    """'observation.state.rightHand_thumb1' -> ['right', 'hand', 'thumb', '1']"""
    n = _norm(re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name.strip()))
    return re.findall(r"[a-z]+|\d+", n)


def _kind(name):
    """(side, part) of a joint name: side 'r' / 'l' / '' and part torso / head / hand / arm / wheel / ''."""
    side, part = "", ""
    for t in _tokens(name):
        if t in RIGHT or t.startswith("right"):
            side = side or "r"
            t = t[5:] if t.startswith("right") else ""
        elif t in LEFT or t.startswith("left"):
            side = side or "l"
            t = t[4:] if t.startswith("left") else ""
        elif t[:1] in "rl" and (t[1:] in ("h", "a", "j") or any(t[1:] in ws for ws in PART_WORDS.values())):
            side = side or t[0]                        # rarm / lhand / rh / la / rj (rj_dg_ ...)
            t = {"h": "hand", "a": "arm", "j": ""}.get(t[1:], t[1:])
        if not part:                                   # the first part word in the name decides
            part = next((p for p, ws in PART_WORDS.items() if t in ws), "")
    return side, part


def _group_of(name):
    side, part = _kind(name)
    if part in ("arm", "hand"):
        return f"{'right' if side == 'r' else 'left' if side == 'l' else '?'}_{part}"
    return part or "?"


def _order_key(name, i):
    toks = _tokens(name)
    finger = next((FINGERS[t] for t in toks if t in FINGERS), 0)
    nums = tuple(int(t) for t in toks if t.isdigit())
    return (finger,) + nums, i


def structural_match(names, urdf_names):
    """Dataset joint names that use another naming scheme (r_arm_1, left_hand_thumb_2, rightHandJoint12 ...) ->
    URDF joints, by body part: each name is put in a group (torso / head / right_arm / left_arm / right_hand /
    left_hand) from its words, names inside a group are ordered by their finger word (thumb..pinky = 1..5) and
    numbers (0- or 1-based both work), and the k-th name gets the k-th URDF joint of that group. Names that match a
    URDF joint directly keep it. Returns (list in dataset order or None, report lines)."""
    from irv import urdf as _u
    if not names:
        return None, []
    table = {}
    for u in urdf_names:
        table.setdefault(u.lower(), u)
        table.setdefault(_norm(u), u)
    out = [table.get(n.lower()) or table.get(_norm(n)) for n in names]
    used = {u for u in out if u}
    pools = {}
    for u in urdf_names:
        if u not in used:
            pools.setdefault(_u.group(u), []).append(u)
    for g in pools:                                   # URDF order inside a group, by its numbers (rj_dg_1_1 ...)
        pools[g] = [u for _, u in sorted((tuple(int(x) for x in re.findall(r"\d+", u)), u) for u in pools[g])]
    groups = {}
    for i, n in enumerate(names):
        if out[i] is None:
            groups.setdefault(_group_of(n), []).append(i)
    rep, bad = [], []
    if set(groups) == {"?"}:
        # names without any body-part word (joint_0 .. joint_59): the URDF order of the joints a policy drives
        # (torso, right arm, left arm, [head], right hand, left hand) when the count fits. A guess, and said so.
        idx = groups["?"]
        for parts in (("torso", "right_arm", "left_arm", "right_hand", "left_hand"),
                      ("torso", "right_arm", "left_arm", "head", "right_hand", "left_hand"),
                      ("right_arm", "left_arm", "right_hand", "left_hand")):
            pool = [u for g in parts for u in pools.get(g, [])]
            if len(pool) == len(idx):
                for k, i in enumerate(sorted(idx, key=lambda i: _order_key(names[i], i))):
                    out[i] = pool[k]
                rep.append(f"  이름에 부위 단어가 없어 URDF 순서({' → '.join(parts)})로 추정했습니다: "
                           f"{names[idx[0]]}→{out[idx[0]]} … {names[idx[-1]]}→{out[idx[-1]]}")
                groups = {}
                break
    for g, idx in groups.items():
        pool = pools.get(g, [])
        if g.startswith("?") or len(pool) != len(idx):
            bad.append(f"{g} {len(idx)}개 ↔ URDF {len(pool)}개 ({', '.join(names[i] for i in idx[:3])}{' ...' if len(idx) > 3 else ''})")
            continue
        ranked = sorted(idx, key=lambda i: _order_key(names[i], i))
        for k, i in enumerate(ranked):
            out[i] = pool[k]
        a, b = ranked[0], ranked[-1]
        rep.append(f"  {g} {len(idx)}개: {names[a]}→{out[a]} … {names[b]}→{out[b]}")
    direct = sum(1 for i, n in enumerate(names) if (table.get(n.lower()) or table.get(_norm(n))))
    if direct:
        rep.insert(0, f"  이름 그대로 일치 {direct}개")
    if bad:
        return None, rep + ["  변환 못 함: " + "; ".join(bad)]
    return out, rep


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


# RB-Y1 + DG-5F mounts (camera frame: +X forward, +Z up, in the parent link's frame; see docs/MANUAL.md 12).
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
        if m is None and names:
            sm, srep = structural_match(names, urdf_names)
            if sm is not None:
                m = sm
                rep.append(f"{what}: {why} → 이름 규칙을 읽어 부위별로 URDF 관절에 맞췄습니다:")
                rep += srep
                src = f"{d.get('dataset_key')} (meta/info.json, 이름 변환)"
            else:
                why += "\n  이름 변환 시도:\n" + "\n".join(srep)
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
