"""The third-person "viewer" camera used for inference videos and the live (WebRTC) view.

Not given to Pi0.5: it only films the run. Config `cameras.viewer`:
    {"eye": [x, y, z] | null, "target": [x, y, z] | null, "width": 960, "height": 540, "focal_length": 18}
null = automatic: looks at the middle between the target object and the black box, from the robot's side.
All in the scene frame (Z up, metres), like the rest of the task config.
"""
import math

DEFAULT = {"eye": None, "target": None, "width": 960, "height": 540, "focal_length": 18.0}


def look_at_rpy_deg(eye, target):
    """Roll/pitch/yaw (deg) of a camera at `eye` looking at `target` in the world convention (forward +X, up +Z)."""
    dx, dy, dz = (target[i] - eye[i] for i in range(3))
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))
    return [0.0, math.degrees(pitch), math.degrees(yaw)]


def auto_view(info, task=None):
    """(eye, target) from the built scene: robot base, target object, black box."""
    b = info.get("bounds", {})
    build = info.get("build", {})
    objs = build.get("objects", {})
    tname = None
    if task:
        tname = next((o["name"] for o in task.get("objects", []) if o.get("role") == "target"), None)
    opos = (objs.get(tname) or next(iter(objs.values()), {})).get("pos") if objs else None
    pts = []
    if opos:
        pts.append(list(opos))
    if "bin_inner" in b:
        lo, hi = b["bin_inner"]
        pts.append([(lo[i] + hi[i]) / 2 for i in range(3)])
    rob = (build.get("robot") or {}).get("xyz") or (info.get("inspect", {}).get("robot") or {}).get("xyz") or [0, 0, 0]
    if not pts:
        pts = [[rob[0] + 0.6, rob[1], float(b.get("table_top_z", 0.8))]]
    target = [sum(p[i] for p in pts) / len(pts) for i in range(3)]
    vx, vy = target[0] - rob[0], target[1] - rob[1]
    n = math.hypot(vx, vy) or 1.0
    vx, vy = vx / n, vy / n
    # beside the robot-to-table line, a bit in front of the table, above it
    eye = [target[0] + 1.4 * (-vy) + 0.5 * vx, target[1] + 1.4 * vx + 0.5 * vy, target[2] + 0.9]
    return eye, target


def resolve(task, info):
    """Viewer camera config with eye/target/rpy filled in."""
    c = dict(DEFAULT)
    c.update((task.get("cameras") or {}).get("viewer") or {})
    if not c.get("eye") or not c.get("target"):
        eye, target = auto_view(info, task)
        c["eye"] = c.get("eye") or eye
        c["target"] = c.get("target") or target
    c["rpy_deg"] = look_at_rpy_deg(c["eye"], c["target"])
    return c
