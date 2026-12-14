"""A tiny stand-in for a Real_to_sim scene.usdz: same prim layout (/World/Robot, /World/Support, /World/Objects, /World/Room)."""
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils


def _box(stage, path, lo, hi, rgb=None):
    x = UsdGeom.Xform.Define(stage, path)
    c = UsdGeom.Cube.Define(stage, path + "/mesh")
    c.CreateSizeAttr(1.0)
    ctr = [(a + b) / 2 for a, b in zip(lo, hi)]
    c.AddTranslateOp().Set(Gf.Vec3d(*ctr))
    c.AddScaleOp().Set(Gf.Vec3f(*[b - a for a, b in zip(lo, hi)]))
    if rgb:
        c.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return x


def make_scene(folder, robot_xyz=(0.5, -1.0, 0.0), names=True):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    usda = folder / "scene.usda"
    st = Usd.Stage.CreateNew(str(usda))
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    w = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(w.GetPrim())
    UsdPhysics.Scene.Define(st, "/World/physicsScene")
    _box(st, "/World/Room/floor", (-5, -5, -0.05), (5, 5, 0), (0.5, 0.5, 0.5))
    _box(st, "/World/Support/" + ("green_table" if names else "obj_a"), (-0.4, -0.3, 0), (0.4, 0.3, 0.75), (0.1, 0.6, 0.2))
    _box(st, "/World/Objects/" + ("black_box" if names else "obj_b"), (0.15, 0.0, 0.75), (0.35, 0.2, 0.9), (0.03, 0.03, 0.03))
    _box(st, "/World/Objects/" + ("mug" if names else "obj_c"), (-0.2, -0.1, 0.75), (-0.12, -0.02, 0.85), (0.9, 0.9, 0.9))
    r = UsdGeom.Xform.Define(st, "/World/Robot")
    r.AddTranslateOp().Set(Gf.Vec3d(*robot_xyz))
    UsdPhysics.ArticulationRootAPI.Apply(r.GetPrim())
    for name, z in (("base", 0.1), ("link_right_arm_3", 1.0)):
        l = UsdGeom.Xform.Define(st, f"/World/Robot/{name}")
        l.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
        UsdPhysics.RigidBodyAPI.Apply(l.GetPrim())
    j = UsdPhysics.FixedJoint.Define(st, "/World/Robot/root_joint")
    j.CreateBody1Rel().SetTargets(["/World/Robot/base"])
    j.CreateLocalPos0Attr().Set(Gf.Vec3f(robot_xyz[0], robot_xyz[1], robot_xyz[2] + 0.1))
    j.CreateLocalRot0Attr().Set(Gf.Quatf(1))
    j.CreateLocalPos1Attr().Set(Gf.Vec3f(0))
    j.CreateLocalRot1Attr().Set(Gf.Quatf(1))
    for jn in ("right_arm_3", "rj_dg_2_2"):
        rj = UsdPhysics.RevoluteJoint.Define(st, f"/World/Robot/joints/{jn}")
        rj.CreateBody0Rel().SetTargets(["/World/Robot/base"])
        rj.CreateBody1Rel().SetTargets(["/World/Robot/link_right_arm_3"])
        rj.CreateAxisAttr("Y")
        UsdPhysics.DriveAPI.Apply(rj.GetPrim(), "angular").CreateTargetPositionAttr().Set(0.0)
    st.GetRootLayer().Save()
    usdz = folder / "scene.usdz"
    assert UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(usda)), str(usdz))
    usda.unlink()
    return usdz
