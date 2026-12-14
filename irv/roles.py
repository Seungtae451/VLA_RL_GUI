"""Which prim is the green workbench and which is the black box: local scoring first, Claude only when unsure.

Input is `scene_edit.inspect()` output (names, world bounding boxes, colours). Pure Python, no pxr needed.
"""
import json

from . import claude_assist

NAMES = {
    "workbench": ("workbench", "bench", "table", "desk", "support", "counter", "worktable", "top"),
    "bin": ("bin", "box", "basket", "container", "tray", "crate", "tote", "bucket"),
}
MARGIN = 0.25   # a winner needs this lead over the second candidate (scores are ~0..3)


def _dims(bb):
    (x0, y0, z0), (x1, y1, z1) = bb
    return x1 - x0, y1 - y0, z1 - z0


def _greenness(c):
    if not c:
        return 0.0
    r, g, b = c
    return max(0.0, min(1.0, (g - max(r, b)) / max(g, 1e-3) * 1.5)) if g > 0.08 else 0.0


def _darkness(c):
    if not c:
        return 0.0
    m = max(c)
    return max(0.0, min(1.0, (0.25 - m) / 0.2))


def _name_hit(name, role):
    n = name.lower()
    return 1.0 if any(k in n for k in NAMES[role]) else 0.0


def score_workbench(p):
    dx, dy, dz = _dims(p["bbox"])
    top = p["bbox"][1][2]
    s = 1.2 * _greenness(p["color"]) + 0.8 * _name_hit(p["name"], "workbench")
    s += 0.6 if (min(dx, dy) >= 0.4 and 0.45 <= top <= 1.2) else 0.0
    s += 0.3 * min(1.0, dx * dy / 1.0)
    s -= 0.6 if p["rigid"] else 0.0            # a workbench is static
    s -= 1.0 if max(dx, dy) > 4.0 else 0.0      # the room / floor, not furniture
    return round(s, 3)


def score_bin(p, workbench=None):
    dx, dy, dz = _dims(p["bbox"])
    s = 1.2 * _darkness(p["color"]) + 0.8 * _name_hit(p["name"], "bin")
    s += 0.5 if (0.12 <= max(dx, dy) <= 0.9 and 0.04 <= dz <= 0.6) else -0.5
    if workbench is not None:
        (wx0, wy0, _), (wx1, wy1, wz1) = workbench["bbox"]
        cx, cy = (p["bbox"][0][0] + p["bbox"][1][0]) / 2, (p["bbox"][0][1] + p["bbox"][1][1]) / 2
        on_top = wx0 - 0.3 <= cx <= wx1 + 0.3 and wy0 - 0.3 <= cy <= wy1 + 0.3
        s += 0.4 if on_top else 0.0
        if p["path"] == workbench["path"]:
            s -= 5
    return round(s, 3)


def rank(info):
    prims = [p for p in info["prims"] if p.get("bbox")]
    wb = sorted(((score_workbench(p), p) for p in prims), key=lambda t: -t[0])
    best_wb = wb[0][1] if wb else None
    bn = sorted(((score_bin(p, best_wb), p) for p in prims), key=lambda t: -t[0])
    return wb, bn


def _sure(ranked):
    if not ranked or ranked[0][0] < 0.8:
        return False
    return len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= MARGIN


def local(info):
    wb, bn = rank(info)
    return {
        "workbench": wb[0][1]["path"] if wb else "", "bin": bn[0][1]["path"] if bn else "",
        "sure": {"workbench": _sure(wb), "bin": _sure(bn)},
        "candidates": {"workbench": [(s, p["path"]) for s, p in wb[:5]], "bin": [(s, p["path"]) for s, p in bn[:5]]},
    }


def compact(info, limit=40):
    """What Claude sees: names, sizes, centres, colours. No meshes, no images (cheap and enough for this question)."""
    rows = []
    for p in info["prims"][:limit]:
        (x0, y0, z0), (x1, y1, z1) = p["bbox"]
        rows.append({"path": p["path"], "center": [round((x0 + x1) / 2, 3), round((y0 + y1) / 2, 3), round((z0 + z1) / 2, 3)],
                     "size": [round(x1 - x0, 3), round(y1 - y0, 3), round(z1 - z0, 3)], "color": p["color"],
                     "rigid": p["rigid"]})
    return rows


def resolve(cfg, info, project="default", allow_claude=None):
    """Roles from the config win; then the local scores; Claude only for a role the scores are unsure about."""
    want = {k: (cfg.get("roles", {}).get(k) or "") for k in ("workbench", "bin")}
    loc = local(info)
    out = {"source": {}}
    unsure = []
    for k in ("workbench", "bin"):
        if want[k]:
            out[k], out["source"][k] = want[k], "config"
        elif loc["sure"][k]:
            out[k], out["source"][k] = loc[k], "local"
        else:
            out[k], out["source"][k] = loc[k], "local(unsure)"
            unsure.append(k)
    out["candidates"] = loc["candidates"]
    c = cfg.get("claude", {})
    allow = c.get("enabled", True) and c.get("auto_roles", True) if allow_claude is None else allow_claude
    if unsure and allow:
        prompt = (
            "A simulation scene (Z up, metres) holds these objects. Task: a robot picks an object on the GREEN WORKBENCH "
            "and puts it into the BLACK BOX. Which path is the workbench and which is the black box? The box may sit on "
            "or next to the workbench. Colours are mean RGB 0..1 (null = unknown).\n"
            f"Objects: {json.dumps(compact(info), ensure_ascii=False)}\n"
            'Answer only JSON: {"workbench": "<path>", "bin": "<path>", "confidence": 0..1, "why": "<one sentence>"}')
        try:
            ans = claude_assist.ask_json("scene_roles", prompt, project=project, model=c.get("model") or "",
                                         max_calls=c.get("max_calls_per_day", 5))
            paths = {p["path"] for p in info["prims"]}
            for k in unsure:
                if ans.get(k) in paths:
                    out[k], out["source"][k] = ans[k], "claude" + (" (cache)" if ans.get("_cached") else "")
            out["claude_why"] = ans.get("why", "")
        except claude_assist.ClaudeUnavailable as e:
            out["claude_error"] = str(e)
    return out


def bounds(info, roles):
    """Numbers the env and the reward use: workbench top height and the box's inner volume (its bbox, shrunk a bit)."""
    by = {p["path"]: p for p in info["prims"]}
    out = {}
    wb = by.get(roles.get("workbench"))
    if wb:
        out["table_top_z"] = wb["bbox"][1][2]
        out["workbench_bbox"] = wb["bbox"]
    bn = by.get(roles.get("bin"))
    if bn:
        (x0, y0, z0), (x1, y1, z1) = bn["bbox"]
        wall = min(0.02, (x1 - x0) / 6, (y1 - y0) / 6)
        out["bin_bbox"] = bn["bbox"]
        out["bin_inner"] = [[x0 + wall, y0 + wall, z0], [x1 - wall, y1 - wall, z1]]
        out["bin_center"] = [(x0 + x1) / 2, (y0 + y1) / 2, z0]
        out["bin_top_z"] = z1
    return out
