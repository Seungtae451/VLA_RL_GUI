"""Read a Real_to_sim scene and write the edited scene next to it, without touching the original usdz.

    data/projects/<p>/scene/scene_edit.usda   sublayers the usdz; robot pose + fixed base + initial joints + new objects
    data/projects/<p>/scene/scene_lab.usda    sublayers scene_edit.usda; physics scene prims off (Isaac Lab adds its own)
    data/projects/<p>/scene/scene_info.json   what was found (robot links, joints, candidate workbench / box, bounds)

Runs with any Python that has `pxr` (Isaac Sim's python, or usd-core in this repository's .venv):

    python -m irv.scene_edit inspect <scene.usdz>
    python -m irv.scene_edit build --project default
"""
import argparse
import io
import json
import math
import os
import re
import sys
import zipfile
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROBOT_DEFAULT = "/World/Robot"
OBJECTS_ROOT = "/World/Objects"


# ---------------------------------------------------------------- math

def rpy_to_quat(rpy_deg):
    """Roll, pitch, yaw in degrees (extrinsic X, Y, Z = intrinsic Z-Y-X) -> Gf.Quatd (w, x, y, z)."""
    r, p, y = (math.radians(a) for a in rpy_deg)
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return Gf.Quatd(cr * cp * cy + sr * sp * sy, Gf.Vec3d(sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                                                          cr * cp * sy - sr * sp * cy))


def quat_to_rpy(q):
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


def pose_matrix(xyz, rpy_deg):
    m = Gf.Matrix4d(1.0)
    m.SetRotateOnly(Gf.Rotation(rpy_to_quat(rpy_deg)))
    m.SetTranslateOnly(Gf.Vec3d(*xyz))
    return m


def matrix_pose(m):
    m = Gf.Matrix4d(m)
    t = m.ExtractTranslation()
    q = m.RemoveScaleShear().ExtractRotationQuat()
    return [t[0], t[1], t[2]], quat_to_rpy(Gf.Quatd(q.GetReal(), Gf.Vec3d(q.GetImaginary())))


def world_of(prim, time=Usd.TimeCode.Default()):
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time) if prim.IsA(UsdGeom.Xformable) else Gf.Matrix4d(1)


# ---------------------------------------------------------------- inspect

def _color_of(prim, usdz):
    """Display colour, else the bound preview material's diffuse colour, else the mean colour of its diffuse texture."""
    if prim.IsA(UsdGeom.Gprim):
        c = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
        if c and len(c):
            return [round(float(v), 3) for v in c[0]], "displayColor"
    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not mat:
        return None, None
    for sh in Usd.PrimRange(mat.GetPrim()):
        if not sh.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(sh)
        inp = shader.GetInput("diffuseColor") or shader.GetInput("diffuse_color_constant") or shader.GetInput("base_color")
        if inp:
            src = inp.GetConnectedSources()[0] if inp.HasConnectedSource() else []
            if src:
                tex = UsdShade.Shader(src[0].source.GetPrim())
                f = tex.GetInput("file")
                if f and f.Get():
                    col = _texture_mean(f.Get(), usdz)
                    if col:
                        return col, "texture"
            elif inp.Get() is not None:
                v = inp.Get()
                return [round(float(x), 3) for x in v][:3], "material"
    return None, None


_tex_cache = {}


def _texture_mean(asset, usdz):
    """Mean sRGB colour (0..1) of a texture, read from inside the usdz package or from disk. Needs Pillow."""
    path = asset.resolvedPath or asset.path
    if path in _tex_cache:
        return _tex_cache[path]
    col = None
    try:
        from PIL import Image
        data = None
        m = re.search(r"\.usdz\[(.+)\]$", path)
        if m and usdz and str(usdz).lower().endswith(".usdz"):
            with zipfile.ZipFile(usdz) as z:
                data = z.read(m.group(1))
        elif usdz and str(usdz).lower().endswith(".usdz") and not os.path.isfile(path):
            with zipfile.ZipFile(usdz) as z:
                name = asset.path.lstrip("./")
                if name in z.namelist():
                    data = z.read(name)
        elif os.path.isfile(path):
            data = Path(path).read_bytes()
        if data:
            im = Image.open(io.BytesIO(data)).convert("RGB").resize((32, 32))
            px = list(im.getdata())
            col = [round(sum(p[i] for p in px) / len(px) / 255.0, 3) for i in range(3)]
    except Exception:  # noqa: BLE001 - a texture we cannot read just gives no colour
        col = None
    _tex_cache[path] = col
    return col


def _bbox(cache, prim):
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if r.IsEmpty():
        return None
    return [list(map(float, r.GetMin())), list(map(float, r.GetMax()))]


def robot_info(stage, robot_path):
    prim = stage.GetPrimAtPath(robot_path)
    if not prim or not prim.IsValid():
        # some exports put the robot elsewhere: the first prim with an ArticulationRootAPI
        prim = next((p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)), None)
        if prim is None:
            return {"found": False, "path": robot_path}
        while prim.GetParent() and prim.GetParent().GetPath() != Sdf.Path("/World") and prim.GetParent().GetPath() != Sdf.Path("/"):
            if prim.GetParent().HasAPI(UsdPhysics.ArticulationRootAPI):
                prim = prim.GetParent()
            else:
                break
    xyz, rpy = matrix_pose(world_of(prim))
    links, joints, anchored = {}, {}, []
    for p in Usd.PrimRange(prim):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            links[p.GetName()] = str(p.GetPath())
        if p.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(p)
            b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
            kind = ("revolute" if p.IsA(UsdPhysics.RevoluteJoint) else "prismatic" if p.IsA(UsdPhysics.PrismaticJoint)
                    else "fixed" if p.IsA(UsdPhysics.FixedJoint) else "other")
            if not b0 and b1:
                anchored.append(str(p.GetPath()))
            if kind in ("revolute", "prismatic"):
                joints[p.GetName()] = {"path": str(p.GetPath()), "kind": kind}
    art = next((str(p.GetPath()) for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.ArticulationRootAPI)), None)
    return {"found": True, "path": str(prim.GetPath()), "xyz": xyz, "rpy_deg": rpy, "links": links, "joints": joints,
            "world_anchored_joints": anchored, "articulation_root": art}


def inspect(usd, robot_path=ROBOT_DEFAULT, max_items=400):
    stage = Usd.Stage.Open(str(usd))
    if stage is None:
        raise RuntimeError(f"열 수 없는 USD: {usd}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rob = robot_info(stage, robot_path)
    rpath = rob.get("path", robot_path)
    items = []
    # One entry per "object": children of /World/{Objects,Support,Room,Static} and other top-level prims, not every mesh.
    world = stage.GetDefaultPrim() or stage.GetPrimAtPath("/World")
    groups = []
    for top in (world.GetChildren() if world else stage.GetPseudoRoot().GetChildren()):
        if str(top.GetPath()) == rpath or top.IsA(UsdPhysics.Scene) or top.GetTypeName() in ("Scope",) and top.GetName() == "Looks":
            continue
        kids = [c for c in top.GetChildren() if c.IsA(UsdGeom.Imageable) and not c.IsA(UsdShade.Material)]
        if top.GetName() in ("Objects", "Support", "Room", "Static", "Furniture") and kids:
            groups += kids
        elif top.IsA(UsdGeom.Imageable):
            groups.append(top)
    for p in groups[:max_items]:
        if str(p.GetPath()).startswith(rpath):
            continue
        bb = _bbox(cache, p)
        if not bb:
            continue
        color, src = None, None
        for q in Usd.PrimRange(p):
            if q.IsA(UsdGeom.Gprim):
                color, src = _color_of(q, usd)
                if color:
                    break
        rigid = any(q.HasAPI(UsdPhysics.RigidBodyAPI) for q in Usd.PrimRange(p))
        coll = any(q.HasAPI(UsdPhysics.CollisionAPI) for q in Usd.PrimRange(p))
        meshes = sum(1 for q in Usd.PrimRange(p) if q.IsA(UsdGeom.Gprim))
        items.append({"path": str(p.GetPath()), "name": p.GetName(), "bbox": bb, "color": color, "color_src": src,
                      "rigid": rigid, "collision": coll, "meshes": meshes})
    return {"usd": str(usd), "up_axis": UsdGeom.GetStageUpAxis(stage), "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
            "default_prim": str(world.GetPath()) if world else "", "robot": rob, "prims": items}


# ---------------------------------------------------------------- build

def _set_pose(prim, m):
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(Gf.Matrix4d(m))


def _gf_quatf(q):
    return Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*[float(v) for v in q.GetImaginary()]))


def move_robot(stage, robot_path, xyz, rpy_deg, fixed_base=True):
    """Put the robot frame at (xyz, rpy) in the world. World-anchored joints (fixed base) follow, so the base stays
    exactly there in every simulator; without one and with fixed_base, a fixed joint to the world is added."""
    prim = stage.GetPrimAtPath(robot_path)
    old_w = world_of(prim)
    parent_w = world_of(prim.GetParent()) if prim.GetParent() else Gf.Matrix4d(1)
    cur_xyz, cur_rpy = matrix_pose(old_w)
    xyz = cur_xyz if xyz is None else xyz
    rpy_deg = cur_rpy if rpy_deg is None else rpy_deg
    new_w = pose_matrix(xyz, rpy_deg)
    delta = old_w.GetInverse() * new_w       # row-vector convention: p_new = p_old * old^-1 * new
    anchored = []
    for p in Usd.PrimRange(prim):
        if not p.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(p)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if b0 or not b1:
            continue
        anchored.append(p)
        body = stage.GetPrimAtPath(b1[0])
        lp1 = j.GetLocalPos1Attr().Get() or Gf.Vec3f(0)
        lr1 = j.GetLocalRot1Attr().Get() or Gf.Quatf(1)
        frame_local = Gf.Matrix4d(1)
        frame_local.SetRotateOnly(Gf.Rotation(Gf.Quatd(lr1.GetReal(), Gf.Vec3d(lr1.GetImaginary()))))
        frame_local.SetTranslateOnly(Gf.Vec3d(lp1))
        frame_w = frame_local * world_of(body) * delta
        t = frame_w.ExtractTranslation()
        q = frame_w.RemoveScaleShear().ExtractRotationQuat()
        j.CreateLocalPos0Attr().Set(Gf.Vec3f(*t))
        j.CreateLocalRot0Attr().Set(Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*q.GetImaginary())))
        if not fixed_base:
            p.SetActive(False)
    _set_pose(prim, new_w * parent_w.GetInverse())
    added = None
    if fixed_base and not anchored:
        root_link = _root_link(stage, prim)
        if root_link is not None:
            jp = prim.GetPath().AppendChild("irv_fixed_base")
            fj = UsdPhysics.FixedJoint.Define(stage, jp)
            fj.CreateBody1Rel().SetTargets([root_link.GetPath()])
            bw = world_of(root_link) * delta
            t = bw.ExtractTranslation()
            q = bw.RemoveScaleShear().ExtractRotationQuat()
            fj.CreateLocalPos0Attr().Set(Gf.Vec3f(*t))
            fj.CreateLocalRot0Attr().Set(Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*q.GetImaginary())))
            fj.CreateLocalPos1Attr().Set(Gf.Vec3f(0))
            fj.CreateLocalRot1Attr().Set(Gf.Quatf(1))
            added = str(jp)
    return {"xyz": list(xyz), "rpy_deg": list(rpy_deg), "anchored_joints": [str(p.GetPath()) for p in anchored],
            "added_fixed_joint": added}


def _root_link(stage, robot):
    bodies = [p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    children = set()
    for p in Usd.PrimRange(robot):
        if p.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(p)
            if j.GetBody0Rel().GetTargets():
                children.update(str(t) for t in j.GetBody1Rel().GetTargets())
    roots = [b for b in bodies if str(b.GetPath()) not in children]
    return roots[0] if roots else (bodies[0] if bodies else None)


def set_joint_init(stage, robot_path, joint_init_rad):
    """Initial joint positions (radians in the config, degrees / metres in USD): drive target and joint state."""
    done, missing = {}, []
    joints = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(robot_path))
              if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)}
    for name, val in joint_init_rad.items():
        p = joints.get(name)
        if p is None:
            missing.append(name)
            continue
        ang = p.IsA(UsdPhysics.RevoluteJoint)
        kind = "angular" if ang else "linear"
        v = math.degrees(val) if ang else float(val)
        drive = UsdPhysics.DriveAPI.Apply(p, kind)
        drive.CreateTargetPositionAttr().Set(float(v))
        p.AddAppliedSchema(f"PhysicsJointStateAPI:{kind}")
        p.CreateAttribute(f"state:{kind}:physics:position", Sdf.ValueTypeNames.Float).Set(float(v))
        p.CreateAttribute(f"state:{kind}:physics:velocity", Sdf.ValueTypeNames.Float).Set(0.0)
        done[name] = val
    return done, missing


def _material(stage, name, rgb):
    path = Sdf.Path(f"/World/Looks/irv_{name}")
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path.AppendChild("Shader"))
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _physics_material(stage, name, friction):
    path = Sdf.Path(f"/World/Looks/irv_{name}_physics")
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr().Set(float(friction))
    api.CreateDynamicFrictionAttr().Set(float(friction))
    api.CreateRestitutionAttr().Set(0.0)
    return mat


def add_object(stage, o, pos):
    """A rigid primitive at /World/Objects/<name>: Xform (rigid body, mass) + child geometry (collider, colour)."""
    root = Sdf.Path(OBJECTS_ROOT).AppendChild(o["name"])
    if not stage.GetPrimAtPath(OBJECTS_ROOT):
        UsdGeom.Scope.Define(stage, OBJECTS_ROOT)
    x = UsdGeom.Xform.Define(stage, root)
    _set_pose(x.GetPrim(), pose_matrix(pos, o.get("rpy_deg") or [0, 0, 0]))
    sx, sy, sz = o["size"]
    shape = o.get("shape", "box")
    if shape == "box":
        g = UsdGeom.Cube.Define(stage, root.AppendChild("geom"))
        g.CreateSizeAttr(1.0)
        UsdGeom.Xformable(g).AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
    elif shape == "cylinder":
        g = UsdGeom.Cylinder.Define(stage, root.AppendChild("geom"))
        g.CreateRadiusAttr(sx / 2)
        g.CreateHeightAttr(sz)
        g.CreateAxisAttr("Z")
    elif shape == "sphere":
        g = UsdGeom.Sphere.Define(stage, root.AppendChild("geom"))
        g.CreateRadiusAttr(sx / 2)
    else:
        raise ValueError(f"지원하지 않는 모양: {shape} (box, cylinder, sphere)")
    g.CreateDisplayColorAttr([Gf.Vec3f(*o.get("color", [1, 0.45, 0]))])
    UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
    UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr().Set(float(o.get("mass", 0.2)))
    UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(_material(stage, o["name"], o.get("color", [1, 0.45, 0])))
    UsdShade.MaterialBindingAPI(g.GetPrim()).Bind(_physics_material(stage, o["name"], o.get("friction", 0.8)),
                                                  UsdShade.Tokens.weakerThanDescendants, "physics")
    return str(root)


def table_spot(bbox, anchor, yaw_deg=0.0, half=0.0, margin=0.01):
    """A point on the workbench top, seen from the robot (head camera): anchor = [front/back, left/right], each in
    -1..1. [0, 0] = centre; front -1 = the edge nearest the robot (bottom of the head-camera image), +1 = far edge;
    left +1 = the robot's left edge. [-0.5, 0.5] = halfway from the centre to the near-left corner. The robot's
    facing is snapped to the nearest bbox axis; the object (half-size `half`) stays `margin` inside the edges."""
    (x0, y0, _), (x1, y1, _) = bbox
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    fwd = (math.copysign(1, c), 0.0) if abs(c) >= abs(s) else (0.0, math.copysign(1, s))
    left = (-fwd[1], fwd[0])
    a_f, a_l = (float(v) for v in (list(anchor or [0, 0]) + [0, 0])[:2])
    x = cx + (a_f * fwd[0] + a_l * left[0]) * hx
    y = cy + (a_f * fwd[1] + a_l * left[1]) * hy
    lim_x, lim_y = max(0.0, hx - half - margin), max(0.0, hy - half - margin)
    return [min(max(x, cx - lim_x), cx + lim_x), min(max(y, cy - lim_y), cy + lim_y)]


def default_object_pos(o, roles, info, robot_yaw_deg=None):
    """No position given: on the workbench top, at the object's table_anchor (default the centre), resting on it."""
    wb = next((p for p in info["prims"] if p["path"] == roles.get("workbench")), None)
    if not wb:
        raise ValueError(f"{o['name']}: 위치가 없고 작업대도 정해지지 않았습니다. 위치를 직접 넣어 주세요.")
    if robot_yaw_deg is None:
        robot_yaw_deg = ((info.get("robot") or {}).get("rpy_deg") or [0, 0, 0])[2]
    z1 = wb["bbox"][1][2]
    half = max(o["size"][0], o["size"][1]) / 2
    x, y = table_spot(wb["bbox"], o.get("table_anchor"), robot_yaw_deg, half)
    return [x, y, z1 + o["size"][2] / 2 + 0.002]


def build(cfg, usd, out_dir, info, roles, joint_init):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    edit = out_dir / "scene_edit.usda"
    lab = out_dir / "scene_lab.usda"
    for f in (edit, lab):
        if f.exists():
            f.unlink()
    layer = Sdf.Layer.CreateNew(str(edit))
    layer.subLayerPaths.append(os.path.relpath(usd, out_dir))
    layer.Save()
    stage = Usd.Stage.Open(str(edit))
    stage.SetEditTarget(stage.GetRootLayer())
    src = Usd.Stage.Open(str(usd))
    if src.GetDefaultPrim():
        stage.SetDefaultPrim(stage.GetPrimAtPath(src.GetDefaultPrim().GetPath()))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(src))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(src))
    report = {"usd": str(usd), "edit": str(edit), "lab": str(lab)}
    rp = info["robot"]["path"]
    pose = cfg["robot"]["pose"]
    report["robot"] = move_robot(stage, rp, pose.get("xyz"), pose.get("rpy_deg"), cfg["robot"].get("fixed_base", True))
    done, missing = set_joint_init(stage, rp, joint_init)
    report["joint_init"] = done
    report["joint_missing"] = missing
    report["objects"] = {}
    for o in cfg.get("objects", []):
        pos = o.get("pos") or default_object_pos(o, roles, info, report["robot"]["rpy_deg"][2])
        report["objects"][o["name"]] = {"path": add_object(stage, o, pos), "pos": pos}
    stage.GetRootLayer().Save()
    lay2 = Sdf.Layer.CreateNew(str(lab))
    lay2.subLayerPaths.append(edit.name)
    lay2.Save()
    st2 = Usd.Stage.Open(str(lab))
    st2.SetEditTarget(st2.GetRootLayer())
    if stage.GetDefaultPrim():
        st2.SetDefaultPrim(st2.GetPrimAtPath(stage.GetDefaultPrim().GetPath()))
    off = []
    for p in st2.Traverse():
        if p.IsA(UsdPhysics.Scene):
            p.SetActive(False)
            off.append(str(p.GetPath()))
    st2.GetRootLayer().Save()
    report["lab_disabled"] = off
    return report


# ---------------------------------------------------------------- CLI

def _cmd_build(project, cfg_path=None):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from irv import config, paths, roles as roles_mod, urdf
    cfg = config.load(project, cfg_path)
    usd = paths.resolve(cfg["scene"]["usdz"])
    if not usd.is_file():
        raise SystemExit(f"장면 파일이 없습니다: {usd}")
    info = inspect(usd, cfg["scene"]["robot_prim"])
    if not info["robot"]["found"]:
        raise SystemExit(f"장면에서 로봇({cfg['scene']['robot_prim']})을 찾지 못했습니다.")
    roles = roles_mod.resolve(cfg, info, project)
    r2s = paths.real_to_sim_dir(cfg["scene"]["real_to_sim_dir"])
    table = urdf.joints(r2s / cfg["scene"]["robot_urdf"]) if r2s and (r2s / cfg["scene"]["robot_urdf"]).is_file() else []
    joint_init, warn = (urdf.clamp_init(cfg["robot"]["joint_init"], table) if table
                        else (dict(cfg["robot"]["joint_init"]), ["URDF를 찾지 못해 범위 검사를 건너뜀"]))
    out = paths.project_dir(project) / "scene"
    rep = build(cfg, usd, out, info, roles, joint_init)
    rep["warnings"] = warn
    rep["roles"] = roles
    info_out = {"inspect": info, "build": rep, "roles": roles,
                "bounds": roles_mod.bounds(info, roles)}
    (out / "scene_info.json").write_text(json.dumps(info_out, indent=2, ensure_ascii=False), "utf-8")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inspect")
    a.add_argument("usd")
    a.add_argument("--robot", default=ROBOT_DEFAULT)
    b = sub.add_parser("build")
    b.add_argument("--project", default="default")
    b.add_argument("--config")
    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        print(json.dumps(inspect(args.usd, args.robot), indent=1, ensure_ascii=False))
    else:
        print(json.dumps(_cmd_build(args.project, args.config), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
