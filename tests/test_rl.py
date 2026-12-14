import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import torch  # noqa: E402
except ImportError:  # the GUI .venv has no torch; training runs in Isaac Sim's python
    raise unittest.SkipTest("torch not installed")

from irv import config, reward  # noqa: E402
from irv.rl import teacher_student as ts  # noqa: E402
from toy_env import ToyReach  # noqa: E402


def _cfg(it_t=40, it_s=30):
    c = config.default()
    c["rl"]["teacher"].update(iterations=it_t, rollout_steps=24, hidden=[64, 64], bc_pretrain_epochs=30)
    c["rl"]["student"].update(iterations=it_s, rollout_steps=24, hidden=[64, 64], dagger_iters=15)
    c["rl"]["ppo"]["init_std"] = 0.2
    return c


class TeacherStudent(unittest.TestCase):
    def test_teacher_then_student(self):
        out = Path(tempfile.mkdtemp())
        env = ToyReach()
        cfg = _cfg()
        tp = ts.train_teacher(env, cfg, out / "t")
        teacher, ck = ts.load_policy(tp)
        sr_t = ts.evaluate(ToyReach(), teacher, "teacher", 100)
        self.assertGreater(sr_t, 0.8, sr_t)
        sp = ts.train_student(ToyReach(), tp, cfg, out / "s")
        student, _ = ts.load_policy(sp)
        sr_s = ts.evaluate(ToyReach(), student, "student", 100)
        self.assertGreater(sr_s, 0.6, sr_s)
        self.assertTrue((out / "t/metrics.jsonl").read_text().count("teacher") > 10)

    def test_stop_file(self):
        out = Path(tempfile.mkdtemp())
        (out / "STOP").touch()
        p = ts.train_teacher(ToyReach(n=8), _cfg(it_t=500), out)
        self.assertTrue(p.exists())


class Rewards(unittest.TestCase):
    def state(self, obj, palm, closure=0.0, vel=0.0):
        n = len(obj)
        return {"obj_pos": torch.tensor(obj, dtype=torch.float32), "palm_pos": torch.tensor(palm, dtype=torch.float32),
                "obj_vel": torch.full((n, 3), vel), "closure": torch.full((n,), closure), "table_z": 0.75, "obj_half_h": 0.05,
                "bin_lo": [0.17, 0.02, 0.75], "bin_hi": [0.33, 0.18, 0.9], "joint_pos": torch.zeros(n, 3),
                "joint_vel": torch.zeros(n, 3), "action": torch.zeros(n, 2), "prev_action": torch.zeros(n, 2),
                "ref_joint_pos": None}

    def test_preset_ordering(self):
        R = reward.from_config(config.default())
        on_table = self.state([[0, 0, 0.8]], [[0, 0, 1.2]])
        held = self.state([[0, 0, 0.95]], [[0, 0, 0.97]], closure=1.0)
        placed = self.state([[0.25, 0.1, 0.8]], [[0.25, 0.1, 1.0]], closure=0.0)
        r0, r1, r2 = (float(R(s)[0]) for s in (on_table, held, placed))
        self.assertLess(r0, r1)
        self.assertLess(r1, r2)
        succ, drop = R.done(placed)
        self.assertTrue(bool(succ[0]))
        self.assertFalse(bool(drop[0]))
        fallen = self.state([[1.0, 1.0, 0.3]], [[0, 0, 1.2]])
        self.assertTrue(bool(R.done(fallen)[1][0]))

    def test_custom_and_unknown(self):
        R = reward.Reward({"terms": [{"term": "reach", "weight": 2, "params": {"std": 0.2}}, {"term": "drop", "weight": 0}]})
        self.assertEqual([t[0] for t in R.terms], ["reach"])
        with self.assertRaises(ValueError):
            reward.Reward({"terms": [{"term": "nope", "weight": 1}]})
        self.assertIn("pick_place_box", reward.presets())
        names = {d["term"] for d in reward.describe()}
        self.assertTrue({"reach", "imitation", "success"} <= names)

    def test_imitation(self):
        s = self.state([[0, 0, 0.8]] * 2, [[0, 0, 1]] * 2)
        s["joint_pos"] = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]])
        s["ref_joint_pos"] = torch.zeros(2, 3)
        v = reward.imitation(s, sigma=0.5)
        self.assertAlmostEqual(float(v[0]), 1.0)
        self.assertLess(float(v[1]), 0.1)


if __name__ == "__main__":
    unittest.main()
