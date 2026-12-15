import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

import fakes  # noqa: E402
from irv import config, roles, scene_edit  # noqa: E402


class SceneEdit(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.usdz = fakes.make_scene(self.tmp / "r2s/runs/job1/output")

    def test_inspect_finds_robot_and_prims(self):
        info = scene_edit.inspect(self.usdz)
        self.assertTrue(info["robot"]["found"])
        self.assertAlmostEqual(info["robot"]["xyz"][0], 0.5)
        self.assertIn("/World/Robot/root_joint", info["robot"]["world_anchored_joints"])
        self.assertIn("right_arm_3", info["robot"]["joints"])
        paths = [p["path"] for p in info["prims"]]
        self.assertIn("/World/Support/green_table", paths)
        self.assertNotIn("/World/Robot", paths)

    def test_roles_local(self):
        info = scene_edit.inspect(self.usdz)
        r = roles.local(info)
        self.assertEqual(r["workbench"], "/World/Support/green_table")
        self.assertEqual(r["bin"], "/World/Objects/black_box")
        self.assertTrue(r["sure"]["workbench"] and r["sure"]["bin"])

    def test_roles_without_names_still_by_colour(self):
        usdz = fakes.make_scene(self.tmp / "noname", names=False)
        r = roles.local(scene_edit.inspect(usdz))
        self.assertEqual(r["workbench"], "/World/Support/obj_a")
        self.assertEqual(r["bin"], "/World/Objects/obj_b")

    def test_build(self):
        cfg = config.default()
        cfg["robot"]["pose"] = {"xyz": [1.0, -1.2, 0.0], "rpy_deg": [0, 0, 90]}
        cfg["robot"]["joint_init"] = {"right_arm_3": -1.0, "rj_dg_2_2": 0.5, "nope": 1.0}
        info = scene_edit.inspect(self.usdz)
        rl = roles.resolve(cfg, info, allow_claude=False)
        rep = scene_edit.build(cfg, self.usdz, self.tmp / "out", info, rl, {"right_arm_3": -1.0, "rj_dg_2_2": 0.5, "nope": 1})
        self.assertEqual(rep["joint_missing"], ["nope"])
        st = Usd.Stage.Open(rep["edit"])
        rob = st.GetPrimAtPath("/World/Robot")
        xyz, rpy = scene_edit.matrix_pose(scene_edit.world_of(rob))
        self.assertAlmostEqual(xyz[0], 1.0, 5)
        self.assertAlmostEqual(xyz[1], -1.2, 5)
        self.assertAlmostEqual(rpy[2], 90, 4)
        j = UsdPhysics.Joint(st.GetPrimAtPath("/World/Robot/root_joint"))
        lp0 = j.GetLocalPos0Attr().Get()
        base_w = scene_edit.world_of(st.GetPrimAtPath("/World/Robot/base")).ExtractTranslation()
        for a, b in zip(lp0, base_w):
            self.assertAlmostEqual(a, b, 4)        # the world anchor follows the base
        jp = st.GetPrimAtPath("/World/Robot/joints/right_arm_3")
        self.assertAlmostEqual(jp.GetAttribute("drive:angular:physics:targetPosition").Get(), math.degrees(-1.0), 3)
        self.assertAlmostEqual(jp.GetAttribute("state:angular:physics:position").Get(), math.degrees(-1.0), 3)
        box = st.GetPrimAtPath("/World/Objects/orange_box")
        self.assertTrue(box.HasAPI(UsdPhysics.RigidBodyAPI))
        bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(box).ComputeAlignedRange()
        size = bb.GetSize()
        for s in size:
            self.assertAlmostEqual(s, 0.1, 5)
        self.assertAlmostEqual(bb.GetMin()[2], 0.752, 3)   # resting on the 0.75 m workbench
        lab = Usd.Stage.Open(rep["lab"])
        self.assertFalse(lab.GetPrimAtPath("/World/physicsScene").IsActive())
        # the original package is untouched
        orig = Usd.Stage.Open(str(self.usdz))
        self.assertTrue(orig.GetPrimAtPath("/World/physicsScene").IsActive())
        b = roles.bounds(info, rl)
        self.assertAlmostEqual(b["table_top_z"], 0.75)
        json.dumps(rep)

    def test_explicit_object_pos_and_rotation(self):
        cfg = config.default()
        cfg["objects"][0]["pos"] = [0.0, 0.1, 0.8]
        cfg["objects"][0]["rpy_deg"] = [0, 0, 45]
        info = scene_edit.inspect(self.usdz)
        rep = scene_edit.build(cfg, self.usdz, self.tmp / "o2", info, {"workbench": "", "bin": ""}, {})
        st = Usd.Stage.Open(rep["edit"])
        xyz, rpy = scene_edit.matrix_pose(scene_edit.world_of(st.GetPrimAtPath("/World/Objects/orange_box")))
        self.assertAlmostEqual(xyz[2], 0.8)
        self.assertAlmostEqual(rpy[2], 45, 4)

    def test_rpy_roundtrip(self):
        for rpy in ([10, -20, 30], [0, 0, -170], [5, 80, 0]):
            m = scene_edit.pose_matrix([0, 0, 0], rpy)
            _, back = scene_edit.matrix_pose(m)
            for a, b in zip(rpy, back):
                self.assertAlmostEqual(a, b, 4)


if __name__ == "__main__":
    unittest.main()


class TableSpot(unittest.TestCase):
    """Object spot on the workbench top, seen from the robot: [front/back, left/right] in -1..1."""

    BB = [[1.0, -0.5, 0.0], [2.0, 0.5, 0.75]]          # 1 m x 1 m table in front of a robot facing +X

    def test_robot_facing_x(self):
        self.assertEqual(scene_edit.table_spot(self.BB, [0, 0]), [1.5, 0.0])
        # halfway from the centre to the near-left corner (near = small x, robot's left = +y)
        x, y = scene_edit.table_spot(self.BB, [-0.5, 0.5], 0.0)
        self.assertAlmostEqual(x, 1.25)
        self.assertAlmostEqual(y, 0.25)

    def test_robot_facing_y_and_object_stays_on_table(self):
        x, y = scene_edit.table_spot(self.BB, [-0.5, 0.5], 90.0)   # facing +Y: near = -y, left = -x
        self.assertAlmostEqual(x, 1.25)
        self.assertAlmostEqual(y, -0.25)
        x, y = scene_edit.table_spot(self.BB, [-1, 1], 0.0, half=0.05)
        self.assertAlmostEqual(x, 1.06)
        self.assertAlmostEqual(y, 0.44)

    def test_saved_orange_box_gets_new_default(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "task.json"
            f.write_text(json.dumps({"objects": [{"name": "orange_box", "shape": "box", "size": [0.1, 0.1, 0.1],
                                                  "color": [1, 0.45, 0], "pos": None, "role": "target"}]}))
            cfg = config.load(path=f)
            self.assertEqual(cfg["objects"][0]["table_anchor"], [-0.5, 0.5])
            self.assertTrue(config.validate(cfg))
