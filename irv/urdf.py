"""Joint names and limits from the robot URDF (stdlib), for the joint table in the GUI and for clamping."""
import re
import xml.etree.ElementTree as ET


def joints(urdf_path):
    root = ET.parse(urdf_path).getroot()
    out = []
    for j in root.findall("joint"):
        if j.get("type") in ("fixed", "floating", "planar"):
            continue
        lim = j.find("limit")
        lo = float(lim.get("lower")) if lim is not None and lim.get("lower") is not None else None
        hi = float(lim.get("upper")) if lim is not None and lim.get("upper") is not None else None
        if j.get("type") == "continuous":
            lo = hi = None
        out.append({"name": j.get("name"), "type": j.get("type"), "lower": lo, "upper": hi, "group": group(j.get("name"))})
    return out


def group(name):
    for pat, g in (("^torso_", "torso"), ("^right_arm_", "right_arm"), ("^left_arm_", "left_arm"), ("^head_", "head"),
                   ("^rj_dg_", "right_hand"), ("^lj_dg_", "left_hand"), ("wheel", "wheel")):
        if re.search(pat, name):
            return g
    return "other"


def expand(patterns, names):
    """Config joint lists may mix exact names and regexes (`^rj_dg_`): keep URDF order inside each pattern."""
    out = []
    for p in patterns:
        hits = [n for n in names if n == p] or [n for n in names if re.search(p, n)]
        if not hits:
            raise ValueError(f"관절을 찾지 못함: {p}")
        out += [h for h in hits if h not in out]
    return out


def clamp_init(joint_init, table):
    """Values outside the URDF limits are clamped; returns (values, warnings)."""
    lim = {j["name"]: j for j in table}
    out, warn = {}, []
    for k, v in joint_init.items():
        hits = [k] if k in lim else [n for n in lim if re.fullmatch(k, n)]
        if not hits:
            warn.append(f"URDF에 없는 관절: {k}")
            continue
        for n in hits:
            lo, hi = lim[n]["lower"], lim[n]["upper"]
            x = float(v)
            if lo is not None and x < lo:
                warn.append(f"{n}: {x:.4f} < 하한 {lo:.4f} → 하한으로")
                x = lo
            if hi is not None and x > hi:
                warn.append(f"{n}: {x:.4f} > 상한 {hi:.4f} → 상한으로")
                x = hi
            out[n] = x
    return out, warn
