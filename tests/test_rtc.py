"""Real-time chunking client logic, viewer camera, config migration (numpy only, no Isaac / openpi)."""
import math
import os
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from irv import config, viewcam  # noqa: E402
from irv.vla import openpi_bridge as ob  # noqa: E402
from irv.vla.rtc import ChunkRunner, guidance_weight, prefix_weights  # noqa: E402


class Weights(unittest.TestCase):
    def test_shape_and_regions(self):
        w = prefix_weights(3, 8, 10, "exp")
        self.assertEqual(w.shape, (10,))
        np.testing.assert_allclose(w[:3], 1.0)
        self.assertTrue(np.all(np.diff(w[2:8]) <= 0))
        np.testing.assert_allclose(w[8:], 0.0)
        self.assertTrue(0 < w[3] < 1)

    def test_schedules(self):
        np.testing.assert_allclose(prefix_weights(2, 6, 8, "zeros"), [1, 1, 0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(prefix_weights(2, 6, 8, "ones"), [1, 1, 1, 1, 1, 1, 0, 0])
        lin = prefix_weights(2, 6, 8, "linear")
        self.assertTrue(np.all(lin >= prefix_weights(2, 6, 8, "exp") - 1e-6))
        with self.assertRaises(ValueError):
            prefix_weights(1, 2, 3, "nope")

    def test_delay_larger_than_overlap(self):
        w = prefix_weights(9, 4, 10, "exp")
        np.testing.assert_allclose(w, [1, 1, 1, 1, 0, 0, 0, 0, 0, 0])

    def test_guidance_weight(self):
        self.assertEqual(guidance_weight(1.0, 5.0), 5.0)              # pure noise: clipped
        self.assertLess(guidance_weight(0.1, 100.0), guidance_weight(0.9, 100.0))
        t = 0.5
        self.assertAlmostEqual(guidance_weight(t, 100.0), (t / (1 - t)) * ((1 - t) ** 2 + t ** 2) / t ** 2)


def make_server(H=10, D=2):
    """Fake policy: chunk k = rows [1000k + j], remembers every (prev, d, s) it was given."""
    calls = []

    def infer(prev, d, s):
        k = len(calls)
        calls.append((None if prev is None else np.array(prev), d, s))
        return np.stack([np.full(D, 1000 * k + j, np.float32) for j in range(H)])
    return infer, calls


class Runner(unittest.TestCase):
    def test_naive(self):
        infer, calls = make_server()
        r = ChunkRunner(infer, mode="naive", action_steps=4)
        acts = [r.step(lambda: None)[0] for _ in range(10)]
        self.assertEqual(acts, [0, 1, 2, 3, 1000, 1001, 1002, 1003, 2000, 2001])
        self.assertTrue(all(c[0] is None for c in calls))

    def test_rtc_simulated_alignment(self):
        infer, calls = make_server(H=10)
        r = ChunkRunner(infer, mode="rtc", min_exec=4, delay_steps=2, timing="simulated")
        acts = [r.step(lambda: None)[0] for _ in range(12)]
        # chunk 0: 0..3 executed, inference at s=4 with d=2, old 4,5 run during the delay, then new chunk from index 2
        self.assertEqual(acts[:8], [0, 1, 2, 3, 4, 5, 1002, 1003])
        prev, d, s = calls[1]
        self.assertEqual((d, s), (2, 4))
        np.testing.assert_allclose(prev[:, 0], np.arange(4, 10))   # prev[i] <-> new[i]
        # next: s_max(d, s_min)=4 steps into chunk 1 counted from its own index 0 -> idx 4 -> after 2 more steps
        self.assertEqual(calls[2][2], 4)
        self.assertEqual(acts[8:12], [1004, 1005, 2002, 2003])

    def test_rtc_auto_delay(self):
        H = 10

        def slow(prev, d, s):
            time.sleep(0.05)
            return np.zeros((H, 1), np.float32)
        r = ChunkRunner(slow, mode="rtc", min_exec=3, delay_steps="auto", timing="simulated", control_hz=60)
        for _ in range(8):
            r.step(lambda: None)
        self.assertGreaterEqual(r.delay, 3)                       # 50 ms x 60 Hz = 3 steps
        self.assertTrue(any(x["rtc"] and x["delay"] >= 3 for x in r.log))

    def test_rtc_realtime(self):
        infer, calls = make_server(H=12)

        def slow(prev, d, s):
            time.sleep(0.03)
            return infer(prev, d, s)
        r = ChunkRunner(slow, mode="rtc", min_exec=3, delay_steps=1, timing="realtime", initial_delay=1)
        acts = []
        for _ in range(30):
            acts.append(r.step(lambda: None)[0])
            time.sleep(0.01)
        r.wait()
        self.assertGreaterEqual(len(calls), 3)
        # monotone inside a chunk, switches land at index = real delay of the new chunk
        for x in r.log[1:]:
            self.assertGreaterEqual(x["delay"], 1)
        self.assertTrue(any(a >= 1000 for a in acts))

    def test_exec_horizon_bounds(self):
        infer, _ = make_server(H=6)
        r = ChunkRunner(infer, mode="rtc", min_exec=5, delay_steps=4, timing="simulated")
        r.step(lambda: None)
        self.assertLessEqual(r._exec_horizon(6) + min(r.delay, 6), 6 + r.delay)
        self.assertGreaterEqual(r._exec_horizon(6), 1)


class Targets(unittest.TestCase):
    def test_roundtrip_delta(self):
        state = np.array([1.0, 2.0, 3.0], np.float32)
        chunk = np.arange(12, dtype=np.float32).reshape(4, 3)
        t = ob.chunk_to_targets(chunk, state, "delta")
        np.testing.assert_allclose(ob.targets_to_chunk(t, state, "delta"), chunk)
        np.testing.assert_allclose(ob.chunk_to_targets(chunk, state, "absolute"), chunk)

    def test_dims(self):
        state = np.zeros(60, np.float32)
        chunk = np.ones((5, 64), np.float32)
        self.assertEqual(ob.chunk_to_targets(chunk, state, dims=60).shape, (5, 60))

    def test_launch_command_builtin(self):
        import tempfile
        d = Path(tempfile.mkdtemp())
        (d / ".venv/bin").mkdir(parents=True)
        (d / ".venv/bin/python").write_text("")
        vla = {"openpi_dir": str(d), "train_config": "pi05_rby1_60", "launch_cmd": "",
               "rtc": {"num_steps": 8, "beta": 4.0, "schedule": "linear"}}
        argv = ob.launch_command(vla, "/ck/1000", 8001)
        self.assertEqual(argv[0], str(d / ".venv/bin/python"))
        self.assertTrue(argv[1].endswith("rtc_server.py"))
        self.assertIn("pi05_rby1_60", argv)
        self.assertEqual(argv[argv.index("--schedule") + 1], "linear")
        vla["launch_cmd"] = "echo {train_config} {port}"
        self.assertEqual(ob.launch_command(vla, "/ck", 1)[:2], ["bash", "-lc"])


class ViewCam(unittest.TestCase):
    def test_look_at(self):
        r, p, y = viewcam.look_at_rpy_deg([0, 0, 1], [1, 0, 0])
        self.assertAlmostEqual(p, 45.0)
        self.assertAlmostEqual(y, 0.0)
        self.assertAlmostEqual(viewcam.look_at_rpy_deg([0, 0, 0], [0, 1, 0])[2], 90.0)

    def test_auto(self):
        info = {"bounds": {"table_top_z": 0.8, "bin_inner": [[1.0, 0.4, 0.8], [1.2, 0.6, 1.0]]},
                "build": {"robot": {"xyz": [0, 0, 0]}, "objects": {"orange_box": {"pos": [1.0, -0.2, 0.85]}}}}
        c = viewcam.resolve({"objects": [{"name": "orange_box", "role": "target"}], "cameras": {}}, info)
        self.assertEqual(len(c["eye"]), 3)
        self.assertGreater(c["eye"][2], c["target"][2])
        self.assertGreater(c["rpy_deg"][1], 0)                   # looks down
        d = [c["target"][i] - c["eye"][i] for i in range(3)]
        yaw = math.radians(c["rpy_deg"][2])
        self.assertGreater(d[0] * math.cos(yaw) + d[1] * math.sin(yaw), 0)


URDF = Path(__file__).resolve().parents[2] / "Real_to_sim/robots/rby1_dg5f/rby1_dg5f.urdf"


@unittest.skipUnless(URDF.is_file(), "Real_to_sim URDF not next to this repository")
class Layout(unittest.TestCase):
    """Joint order / cameras / fps from the training layout (openpi_load.describe output)."""

    def setUp(self):
        from irv import urdf
        self.names = [j["name"] for j in urdf.joints(URDF)]
        order = [n for n in self.names if re.match(r"^(torso_|right_arm_|left_arm_|rj_dg_|lj_dg_)", n)]
        self.order60 = order
        self.desc = {
            "config": "pi05_rby1_60", "repo_id": "me/rby1", "dataset": "/data/rby1", "fps": 30,
            "tasks": ["put the orange box in the black box"],
            "state": {"dataset_key": "observation.state", "policy_key": "observation/state",
                      "names": [f"{n}.pos" for n in order], "dim": 60},
            "action": {"dataset_key": "action", "names": list(order), "dim": 60},
            "images": [{"policy_key": "images::cam_high", "dataset_key": "observation.images.head", "hw": [240, 320]},
                       {"policy_key": "images::cam_left_wrist", "dataset_key": "observation.images.left_wrist", "hw": [240, 320]},
                       {"policy_key": "images::cam_right_wrist", "dataset_key": "observation.images.right_wrist", "hw": [240, 320]}],
            "delta_actions": True, "norm_dims": {"state": 60, "actions": 60}}

    def test_60d(self):
        from irv.vla import layout
        t, rep, ok = layout.apply(config.default(), self.desc, self.names)
        self.assertTrue(ok, rep)
        self.assertEqual(len(t["vla"]["state_joints"]), 60)
        self.assertEqual(t["vla"]["state_joints"], self.order60)
        self.assertEqual(t["vla"]["action_joints"], [])               # same as state
        self.assertEqual(t["vla"]["image_keys"], {"images::cam_high": "head", "images::cam_left_wrist": "wrist_left",
                                                  "images::cam_right_wrist": "wrist"})
        self.assertEqual((t["cameras"]["wrist_left"]["parent"], t["cameras"]["head"]["width"]), ("ll_dg_palm", 320))
        self.assertTrue(t["cameras"]["wrist"]["enabled"])
        self.assertEqual((t["sim"]["control_hz"], t["sim"]["physics_hz"] % 30), (30, 0))
        self.assertEqual(t["vla"]["action"], "absolute")
        self.assertEqual(t["vla"]["prompt"], "put the orange box in the black box")

    def test_unknown_names_keep_settings(self):
        from irv.vla import layout
        d = dict(self.desc, state={"dataset_key": "observation.state", "policy_key": "state", "names": None, "dim": 60})
        base = config.default()
        t, rep, ok = layout.apply(base, d, self.names)
        self.assertFalse(ok)
        self.assertEqual(t["vla"]["state_joints"], base["vla"]["state_joints"])
        self.assertTrue(any("이름 목록이 없습니다" in r for r in rep))

    def test_other_naming_schemes(self):
        """Dataset names in another naming scheme are put on URDF joints by body part and number (any base)."""
        from irv.vla import layout
        fingers = ["thumb", "index", "middle", "ring", "pinky"]
        schemes = [
            [f"torso_{i}" for i in range(6)] + [f"r_arm_{i}" for i in range(1, 8)] + [f"l_arm_{i}" for i in range(1, 8)]
            + [f"r_hand_{f}_{j}" for f in fingers for j in range(1, 5)] + [f"l_hand_{f}_{j}" for f in fingers for j in range(1, 5)],
            [f"waist_{i}" for i in range(6)] + [f"rightArmJoint{i}" for i in range(7)] + [f"leftArmJoint{i}" for i in range(7)]
            + [f"rightHandJoint{i}" for i in range(20)] + [f"leftHandJoint{i}" for i in range(20)],
            [f"torso_{i}" for i in range(6)] + [f"right_arm_joint{i}" for i in range(1, 8)] + [f"left_arm_joint{i}" for i in range(1, 8)]
            + [f"rh_f{f}_j{j}" for f in range(1, 6) for j in range(1, 5)] + [f"lh_f{f}_j{j}" for f in range(1, 6) for j in range(1, 5)],
            [f"joint_{i}" for i in range(60)],
        ]
        for names in schemes:
            m, rep = layout.structural_match(names, self.names)
            self.assertEqual(m, self.order60, (names[6], rep))
            d = dict(self.desc, state=dict(self.desc["state"], names=[f"{n}.pos" for n in names]),
                     action=dict(self.desc["action"], names=names))
            t, rep, ok = layout.apply(config.default(), d, self.names)
            self.assertTrue(ok, rep)
            self.assertEqual(t["vla"]["state_joints"], self.order60)
            self.assertTrue(any("→" in r for r in rep))
        # dataset order is kept: names listed left side first map left side first
        names = [f"l_arm_{i}" for i in range(7)] + [f"r_arm_{i}" for i in range(7)]
        m, _ = layout.structural_match(names, self.names)
        self.assertEqual(m[:2], ["left_arm_0", "left_arm_1"])
        self.assertEqual(m[7], "right_arm_0")
        # a group whose size does not fit is reported, not guessed
        m, rep = layout.structural_match([f"r_arm_{i}" for i in range(6)], self.names)
        self.assertIsNone(m)
        self.assertTrue(any("right_arm 6개" in r for r in rep), rep)

    def test_nested_keys(self):
        obs = {}
        ob.put(obs, "images::cam_high", 1)
        ob.put(obs, "observation/image", 2)
        self.assertEqual(obs, {"images": {"cam_high": 1}, "observation/image": 2})

    def test_real_describe_output(self):
        """Output of openpi_load.py describe on the real pi05_libero config with a small LeRobot meta (see PR)."""
        import json
        from irv.vla import layout
        desc = {"config": "pi05_libero", "dataset": "/tmp/ds", "fps": 30, "tasks": ["t"],
                "state": {"dataset_key": "state", "policy_key": "observation/state",
                          "names": ["right_arm_0.pos", "rj_dg_1_1.pos"], "dim": 2},
                "action": {"dataset_key": "actions", "names": ["right_arm_0", "rj_dg_1_1"], "dim": 2},
                "images": [{"policy_key": "observation/image", "dataset_key": "image", "hw": [256, 256]},
                           {"policy_key": "observation/wrist_image", "dataset_key": "wrist_image", "hw": [256, 256]}]}
        t, rep, ok = layout.apply(config.default(), json.loads(json.dumps(desc)), self.names)
        self.assertTrue(ok)
        self.assertEqual(t["vla"]["image_keys"], {"observation/image": "head", "observation/wrist_image": "wrist"})
        self.assertEqual(t["vla"]["state_joints"], ["right_arm_0", "rj_dg_1_1"])


class OpenpiRunner(unittest.TestCase):
    """Fallbacks when the openpi environment does not start the way pi0.5_analyzer does."""

    def make(self, body):
        import os
        import tempfile
        op = Path(tempfile.mkdtemp())
        (op / ".venv/bin").mkdir(parents=True)
        os.symlink(sys.executable, op / ".venv/bin/python")
        cfg = op / "src/openpi/training"
        cfg.mkdir(parents=True)
        (op / "src/openpi/__init__.py").write_text("")
        (cfg / "__init__.py").write_text("")
        (cfg / "config.py").write_text(body)
        return op

    def test_cwd_src_and_gpu_retry(self):
        op = self.make("import os\nif os.environ.get('JAX_PLATFORMS') == 'cpu':\n    raise RuntimeError('needs gpu')\n"
                       "class M: action_horizon = 50; action_dim = 60; pi05 = True\n"
                       "class D: repo_id = 'me/rby1'\n"
                       "class C: model = M(); data = D()\n_CONFIGS_DICT = {'pi05_rby1': C()}\n")
        vla = {"openpi_dir": str(op)}
        r = ob.list_configs(vla)
        self.assertEqual(r["configs"][0]["name"], "pi05_rby1")
        self.assertEqual(ob.WORKING[str(op.resolve())], "venv_gpu")

    def test_all_fail_reports_hint(self):
        op = self.make("import wuji_missing_module\n")
        with self.assertRaises(RuntimeError) as e:
            ob.list_configs({"openpi_dir": str(op)})
        msg = str(e.exception)
        self.assertIn("wuji_missing_module", msg)
        self.assertIn("→", msg)


class OtherVenv(unittest.TestCase):
    """Code copied from the training server (no venv) runs on an openpi venv that already exists on this server."""

    def test_copied_code_uses_existing_venv(self):
        import subprocess
        import tempfile
        home = Path(tempfile.mkdtemp())
        plain, wuji = home / "openpi", home / "openpi_wuji"
        for root, name in ((plain, "plain_cfg"), (wuji, "wuji_60d")):
            cfg = root / "src/openpi/training"
            cfg.mkdir(parents=True)
            (root / "src/openpi/__init__.py").write_text("")
            (cfg / "__init__.py").write_text("")
            (cfg / "config.py").write_text("class M: action_horizon = 50; action_dim = 60; pi05 = True\n"
                                           "class D: repo_id = 'x'\nclass C: model = M(); data = D()\n"
                                           f"_CONFIGS_DICT = {{'{name}': C()}}\n")
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(plain / ".venv")], check=True)
        site = next((plain / ".venv/lib").glob("python*/site-packages"))
        (site / "_openpi.pth").write_text(str(plain / "src") + "\n")     # editable install of the plain checkout
        old = os.environ.get("HOME")
        os.environ["HOME"] = str(home)
        try:
            r = ob.list_configs({"openpi_dir": str(wuji)})
        finally:
            os.environ["HOME"] = old
        self.assertEqual([c["name"] for c in r["configs"]], ["wuji_60d"])      # the copied code, not the venv's own
        self.assertTrue(ob.WORKING[str(wuji.resolve())].startswith("other:"))
        argv = ob.launch_command({"openpi_dir": str(wuji), "train_config": "wuji_60d"}, "/ck", 8000)
        self.assertEqual(argv[0], str(plain / ".venv/bin/python"))


FAKE_SSH = """#!/usr/bin/env python3
import os, subprocess, sys
a = sys.argv[1:]
while a and a[0].startswith("-"):
    flag = a.pop(0)
    if flag in ("-o", "-L", "-p", "-i", "-J"):
        a.pop(0)
host, cmd = a[0], " ".join(a[1:])
if host == "bad":
    sys.stderr.write("me@bad: Permission denied (publickey).\\n"); sys.exit(255)
env = dict(os.environ, HOME=os.environ["FAKE_REMOTE_HOME"])
sys.exit(subprocess.run(["bash", "-c", cmd], env=env, stdin=sys.stdin).returncode)
"""


class Remote(unittest.TestCase):
    """Training-server mode over SSH (a fake ssh that runs the command in another HOME)."""

    def setUp(self):
        import tempfile
        self.tmp = Path(tempfile.mkdtemp())
        bin_ = self.tmp / "bin"
        bin_.mkdir()
        (bin_ / "ssh").write_text(FAKE_SSH)
        (bin_ / "ssh").chmod(0o755)
        self.home = self.tmp / "remote_home"
        op = self.home / "openpi_wuji"
        cfg = op / "src/openpi/training"
        cfg.mkdir(parents=True)
        (op / "src/openpi/__init__.py").write_text("")
        (cfg / "__init__.py").write_text("")
        (cfg / "config.py").write_text("class M: action_horizon = 50; action_dim = 60; pi05 = True\n"
                                       "class D: repo_id = 'x'\nclass C: model = M(); data = D()\n"
                                       "_CONFIGS_DICT = {'wuji_60d': C()}\n")
        ck = op / "checkpoints/wuji_60d/exp/30000"
        (ck / "params").mkdir(parents=True)
        (ck / "assets/rby1").mkdir(parents=True)
        (ck / "assets/rby1/norm_stats.json").write_text('{"norm_stats": {"state": {"mean": [0, 0]}, "actions": {"mean": [0, 0]}}}')
        os.symlink(sys.executable, self.home / "py")
        self.old = {k: os.environ.get(k) for k in ("PATH", "FAKE_REMOTE_HOME")}
        os.environ["PATH"] = f"{bin_}:{os.environ['PATH']}"
        os.environ["FAKE_REMOTE_HOME"] = str(self.home)
        self.vla = {"openpi_dir": "/nonexistent/local", "train_config": "wuji_60d",
                    "remote": {"enabled": True, "ssh": "me@train", "openpi_dir": "~/openpi_wuji", "python": "~/py", "port": 8123}}

    def tearDown(self):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_configs_ckpts_check(self):
        from irv.vla import remote
        r = ob.list_configs(self.vla)
        self.assertEqual([c["name"] for c in r["configs"]], ["wuji_60d"])
        self.assertTrue((self.home / ".vla_rl_gui_remote/irv/vla/rtc_server.py").is_file())     # pushed, not installed
        ck = ob.run_openpi(self.vla, ["ckpts", "checkpoints"], "x")["checkpoints"]
        self.assertEqual((ck[0]["step"], ck[0]["format"], ck[0]["norm_dims"]["actions"]), ("30000", "jax", 2))
        info = remote.check(remote.cfg(self.vla))
        self.assertTrue(any(x.startswith("python:") for x in info["lines"]))

    def test_tokenizer_travels(self):
        """Like pi0.5_analyzer: a local paligemma_tokenizer.model is found and copied next to the remote code."""
        from irv.vla import openpi_bridge, remote
        tok = self.tmp / "paligemma_tokenizer.model"
        tok.write_bytes(b"tok")
        vla = dict(self.vla, tokenizer=str(tok))
        r = remote.cfg(vla)
        self.assertEqual(remote.tokenizer_arg(r), "")          # a local file is not passed as a remote path
        remote.push_code(r)
        sent = self.home / remote.REMOTE_DIR / remote.TOKENIZER_ARC
        self.assertEqual(sent.read_bytes(), b"tok")
        self.assertEqual(remote.tokenizer_arg(remote.cfg(dict(self.vla, tokenizer="~/t.model"))), "~/t.model")
        out = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                              "from irv.vla import openpi_load as o; print(o.find_tokenizer())",
                              str(self.home / remote.REMOTE_DIR)], capture_output=True, text=True,
                             env=dict(os.environ, HOME=str(self.home), OPENPI_DATA_HOME=""))
        self.assertEqual(out.stdout.strip(), str(sent.resolve()), out.stderr)
        self.assertTrue(openpi_bridge)

    def test_bad_login_hint(self):
        from irv.vla import remote
        v = dict(self.vla, remote=dict(self.vla["remote"], ssh="bad"))
        with self.assertRaises(RuntimeError) as e:
            remote.push_code(remote.cfg(v))
        self.assertIn("ssh-copy-id", str(e.exception))

    def test_server_command(self):
        from irv.vla import remote
        argv = remote.server_command(remote.cfg(self.vla), ob.server_args(self.vla, "~/openpi_wuji/checkpoints/x/1"), 8000)
        self.assertEqual(argv[0], "ssh")
        self.assertIn("8000:127.0.0.1:8123", argv)
        self.assertIn("-tt", argv)
        self.assertIn('"$HOME"/openpi_wuji/checkpoints/x/1', argv[-1])
        self.assertIn("--host 127.0.0.1 --port 8123", argv[-1])

    def test_wait_ready(self):
        import subprocess
        from irv.vla import remote
        log = self.tmp / "s.log"
        with open(log, "wb") as f:
            p = subprocess.Popen(["bash", "-c", "sleep 0.3; echo 'RTC SERVER READY on 127.0.0.1:1'; sleep 5"], stdout=f)
        try:
            self.assertIs(remote.wait_ready(p, log, wait_s=10), p)
        finally:
            p.kill()
            p.wait()
        with open(log, "wb") as f:
            p = subprocess.Popen(["bash", "-c", "echo boom; exit 3"], stdout=f)
        with self.assertRaises(RuntimeError) as e:
            remote.wait_ready(p, log, wait_s=10)
        self.assertIn("boom", str(e.exception))


class ConfigMigration(unittest.TestCase):
    def test_old_launch_cmd_becomes_builtin(self):
        import json
        import tempfile
        f = Path(tempfile.mkdtemp()) / "task.json"
        f.write_text(json.dumps({"vla": {"launch_cmd": config.OLD_LAUNCH}}))
        t = config.load(path=f)
        self.assertEqual(t["vla"]["launch_cmd"], "")
        self.assertTrue(t["vla"]["rtc"]["enabled"])
        self.assertIn("viewer", t["cameras"])


class LauncherArgs(unittest.TestCase):
    """Isaac Lab 3.0's launcher has no --headless / --enable_cameras; the GUI passes --headless anyway."""

    def _fake(self, with_headless):
        import types
        def add(parser):
            parser.add_argument("--livestream", type=int, default=-1)
            if with_headless:
                parser.add_argument("--headless", action="store_true")
                parser.add_argument("--enable_cameras", action="store_true")
        app = types.ModuleType("isaaclab.app")
        app.AppLauncher = type("AppLauncher", (), {"add_app_launcher_args": staticmethod(add)})
        pkg = types.ModuleType("isaaclab")
        pkg.app = app
        return {"isaaclab": pkg, "isaaclab.app": app}

    def test_headless_accepted_on_both(self):
        from unittest import mock
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "irv_isaac"))
        import common
        for with_headless in (False, True):
            with mock.patch.dict(sys.modules, self._fake(with_headless)):
                ap = common.parser("t")
                common.add_launcher_args(ap)
                a = ap.parse_args(["--out", "x", "--headless", "--livestream", "2"])
                self.assertTrue(a.headless)
                self.assertEqual(a.livestream, 2)


class Uninstance(unittest.TestCase):
    """Cameras under an instanceable robot link: instancing must be off first."""

    def test_camera_under_instanced_link(self):
        try:
            from pxr import Usd, UsdGeom
        except ImportError:
            self.skipTest("no pxr")
        import importlib.util
        import types
        from unittest import mock
        spec = importlib.util.spec_from_file_location(
            "labcompat_t", Path(__file__).resolve().parents[1] / "irv_isaac" / "labcompat.py")
        lc = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"torch": sys.modules.get("torch") or types.ModuleType("torch")}):
            spec.loader.exec_module(lc)
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/Proto/link/visuals")
        rob = UsdGeom.Xform.Define(stage, "/World/Scene/Robot").GetPrim()
        rob.GetReferences().AddInternalReference("/Proto")
        rob.SetInstanceable(True)
        with self.assertRaises(Exception):
            UsdGeom.Camera.Define(stage, "/World/Scene/Robot/link/cam")
        self.assertEqual(lc.make_uninstanceable(stage, "/World/Scene"), 1)
        self.assertTrue(UsdGeom.Camera.Define(stage, "/World/Scene/Robot/link/cam").GetPrim().IsValid())


class PrefixFallback(unittest.TestCase):
    """Training transforms that reject output-space actions: RTC uses the previous raw chunk instead of failing."""

    def test_transform_error_falls_back_to_last_raw(self):
        try:
            import jax  # noqa: F401
        except ImportError:
            self.skipTest("no jax")
        from irv.vla import rtc_server
        rp = object.__new__(rtc_server.RTCPolicy)
        H, A = 10, 32

        def transform(d):
            if "actions" in d:
                raise ValueError("operands could not be broadcast together with shapes (60,) (27,)")
            return {"state": np.zeros(A, np.float32)}
        rp.p = type("P", (), {"_input_transform": staticmethod(transform)})()
        rp.H, rp.A, rp.schedule, rp.prefix_source = H, A, "exp", "?"
        rp.chain, rp.delta_mask = [], None
        rp.last_raw = np.arange(H * A, dtype=np.float32).reshape(H, A)
        seen = {}

        def run(inputs, y=None, w=None):
            seen["y"] = y
            return {"actions": np.zeros((H, 60))}
        rp._run = run
        out = rp.infer({"state": np.zeros(60), "rtc": {"prev_actions": np.zeros((6, 60)), "inference_delay": 2,
                                                       "start_index": 4}})
        self.assertTrue(out["rtc"]["used"])
        self.assertEqual(out["rtc"]["prefix_source"], "last_raw")
        self.assertIn("broadcast", out["rtc"]["transform_error"])
        np.testing.assert_array_equal(seen["y"][0], rp.last_raw[4])


class NormStatsFromDataset(unittest.TestCase):
    """No norm stats in the checkpoint or the config: computed from the training dataset once, then reused."""

    def test_compute_and_cache(self):
        op = Path(__file__).resolve().parents[2] / "openpi" / "src"
        if not (op / "openpi" / "shared" / "normalize.py").is_file():
            self.skipTest("no openpi source")
        from unittest import mock as _m
        try:
            sys.path.insert(0, str(op))
            sys.path.insert(0, str(op.parent / "packages" / "openpi-client" / "src"))
            if "transformers" not in sys.modules:
                try:
                    import transformers  # noqa: F401
                except ImportError:
                    sys.modules["transformers"] = _m.MagicMock()
            from openpi import transforms  # noqa: F401
            from openpi.shared import normalize  # noqa: F401
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"openpi import: {e}")
        import tempfile
        import types
        from unittest import mock
        from irv.vla import openpi_load as ol
        tmp = Path(tempfile.mkdtemp())
        root = tmp / "ds"
        (root / "meta").mkdir(parents=True)
        (root / "meta" / "info.json").write_text("{}")
        rng = np.random.default_rng(0)
        frames = [{"observation.state": rng.normal(3.0, 2.0, 60).astype(np.float32),
                   "action": rng.normal(-1.0, 0.5, (5, 60)).astype(np.float32)} for _ in range(300)]

        class Meta:
            def __init__(self, repo_id, root=None):
                self.fps, self.tasks = 30, {}

        class DS:
            def __init__(self, repo_id, root=None, delta_timestamps=None):
                pass

            def __len__(self):
                return len(frames)

            def __getitem__(self, i):
                return frames[i]
        lr = types.ModuleType("lerobot.common.datasets.lerobot_dataset")
        lr.LeRobotDataset, lr.LeRobotDatasetMetadata = DS, Meta
        mods = {"lerobot": types.ModuleType("lerobot"), "lerobot.common": types.ModuleType("lerobot.common"),
                "lerobot.common.datasets": types.ModuleType("lerobot.common.datasets"),
                "lerobot.common.datasets.lerobot_dataset": lr}
        repack = lambda d: {"state": d["observation.state"], "actions": d["action"]}  # noqa: E731
        dc = types.SimpleNamespace(asset_id="wuji", norm_stats=None, repo_id="me/wuji", action_sequence_keys=["action"],
                                   repack_transforms=types.SimpleNamespace(inputs=[repack]),
                                   data_transforms=types.SimpleNamespace(inputs=[]), prompt_from_task=False)
        cfg = types.SimpleNamespace(name="wuji_60d", assets_dirs=str(tmp / "assets"),
                                    model=types.SimpleNamespace(action_horizon=5))
        ckpt = tmp / "ckpt"
        ckpt.mkdir()
        with mock.patch.dict(sys.modules, mods), mock.patch.object(ol, "NORM_CACHE", tmp / "cache"):
            with self.assertRaises(SystemExit):
                ol.resolve_norm_stats(cfg, dc, ckpt, "")
            ns, src = ol.resolve_norm_stats(cfg, dc, ckpt, str(root))
            self.assertTrue(src.startswith("computed:"))
            self.assertEqual(len(ns["state"].mean), 60)
            self.assertAlmostEqual(float(np.mean(ns["state"].mean)), 3.0, delta=0.3)
            self.assertAlmostEqual(float(np.mean(ns["actions"].mean)), -1.0, delta=0.1)
            ns2, src2 = ol.resolve_norm_stats(cfg, dc, ckpt, str(root))       # cached: no dataset read
            self.assertEqual(src2, src)


class Video(unittest.TestCase):
    """Episode videos: real H.264 mp4 when an ffmpeg exists, else a GIF; never a broken 1 kB mp4."""

    def _frames(self):
        return [np.full((121, 161, 3), i * 8, np.uint8) for i in range(30)]   # odd size like side-by-side

    def test_mp4_or_gif(self):
        import tempfile
        from irv import video
        d = Path(tempfile.mkdtemp())
        name, how = video.write_video(d / "e.mp4", self._frames(), 15)
        if video.ffmpeg_exe():
            self.assertEqual((name, how), ("e.mp4", "ffmpeg"))
            probe = subprocess.run([video.ffmpeg_exe(), "-v", "error", "-i", str(d / "e.mp4"), "-f", "null", "-"],
                                   capture_output=True, text=True)
            self.assertEqual(probe.returncode, 0, probe.stderr)
        else:
            self.assertEqual(name, "e.gif")

    def test_no_encoder_gives_gif_and_no_broken_mp4(self):
        import tempfile
        from unittest import mock
        from irv import video
        d = Path(tempfile.mkdtemp())

        def broken(path, frames, fps):
            Path(path).write_bytes(b"x" * 900)
            raise RuntimeError("no plugin")
        with mock.patch.object(video, "_ffmpeg", broken), mock.patch.object(video, "_pyav", broken), \
                mock.patch.object(video, "_opencv", broken):
            name, how = video.write_video(d / "e.mp4", self._frames(), 15)
        self.assertEqual(name, "e.gif")
        self.assertFalse((d / "e.mp4").exists())
        self.assertIn("no plugin", how)


class DeltaPrefix(unittest.TestCase):
    """Delta-action training configs: when a transform rejects the actions, the prefix is rebuilt against the
    CURRENT state with the real DeltaActions / Normalize / PadStatesAndActions."""

    def test_action_steps_match_direct_math(self):
        try:
            from openpi import transforms as T
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"openpi: {e}")
        from irv.vla import rtc_server as rs

        class Inputs:
            def __call__(self, d):
                if "actions" in d:
                    raise ValueError("operands could not be broadcast together with shapes (60,) (27,)")
                return {"state": np.asarray(d["observation/state"], np.float32)}
        mask = [True] * 3 + [False] * 3
        ns = {"state": T.NormStats(mean=np.zeros(6), std=np.ones(6) * 2),
              "actions": T.NormStats(mean=np.ones(6) * 0.5, std=np.ones(6) * 4)}
        chain = rs.flat_transforms(T.compose([Inputs(), T.compose([T.DeltaActions(mask), T.Normalize(ns)]),
                                              T.PadStatesAndActions(8)]))
        self.assertEqual([type(t).__name__ for t in chain], ["Inputs", "DeltaActions", "Normalize", "PadStatesAndActions"])
        state = np.arange(6, dtype=np.float32)
        prev = np.ones((4, 6), np.float32) * 3
        y = rs.action_steps(chain, {"observation/state": state}, prev)
        want = (prev - np.where(mask, state, 0)[None] - 0.5) / (4 + 1e-6)
        self.assertEqual(y.shape, (4, 8))
        np.testing.assert_allclose(y[:, :6], want, rtol=1e-5)
        np.testing.assert_allclose(y[:, 6:], 0)

        rp = object.__new__(rs.RTCPolicy)          # infer(): picks this path, not the stale raw chunk
        rp.p = type("P", (), {"_input_transform": staticmethod(T.compose(chain))})()
        rp.H, rp.A, rp.schedule, rp.prefix_source = 4, 8, "exp", "?"
        rp.chain, rp.delta_mask, rp.last_raw = chain, mask, np.full((4, 8), 9.0, np.float32)
        seen = {}
        rp._run = lambda inputs, y=None, w=None: seen.update(y=y) or {"actions": np.zeros((4, 6))}
        out = rp.infer({"observation/state": state, "rtc": {"prev_actions": prev, "inference_delay": 1, "start_index": 2}})
        self.assertEqual(out["rtc"]["prefix_source"], "delta-manual")
        np.testing.assert_allclose(seen["y"][:, :6], want, rtol=1e-5)


class VisionView(unittest.TestCase):
    """What the policy saw: the server returns the transformed images; the client tiles them into a video."""

    def test_model_images_and_tile(self):
        from irv import video
        from irv.vla import rtc_server as rs
        inputs = {"image": {"base_0_rgb": np.full((224, 224, 3), 200, np.uint8),
                            "left_wrist_0_rgb": np.zeros((224, 224, 3), np.float32) - 1.0,
                            "right_wrist_0_rgb": np.ones((3, 224, 224), np.float32)},
                  "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.False_}}
        imgs, masks = rs.model_images(inputs)
        self.assertEqual(imgs["left_wrist_0_rgb"].dtype, np.uint8)
        self.assertEqual(int(imgs["left_wrist_0_rgb"].max()), 0)
        self.assertEqual(imgs["right_wrist_0_rgb"].shape, (224, 224, 3))
        self.assertFalse(masks["right_wrist_0_rgb"])
        fr = video.tile(imgs, masks, "model input | step 0")
        self.assertEqual(fr.dtype, np.uint8)
        self.assertGreaterEqual(fr.shape[1], 3 * 224)

    def test_server_returns_images_on_request(self):
        from irv.vla import rtc_server as rs
        rp = object.__new__(rs.RTCPolicy)
        rp.p = type("P", (), {"_input_transform": staticmethod(
            lambda d: {"image": {"cam": np.full((8, 8, 3), 7, np.uint8)}, "image_mask": {"cam": True}})})()

        def run(inputs, y=None, w=None):
            rp._last_inputs = inputs
            return {"actions": np.zeros((4, 2))}
        rp._run = run
        out = rp.infer({"state": np.zeros(2), "return_model_images": True})
        self.assertEqual(int(out["model_images"]["cam"][0, 0, 0]), 7)
        self.assertNotIn("model_images", rp.infer({"state": np.zeros(2)}))


class CameraMounts(unittest.TestCase):
    """RB-Y1 / DG-5F camera defaults: head looks forward, wrist cams look along the fingers, tilted to the palm."""

    def test_directions(self):
        import importlib.util
        import types
        from unittest import mock
        from irv.vla import layout
        spec = importlib.util.spec_from_file_location(
            "labcompat_c", Path(__file__).resolve().parents[1] / "irv_isaac" / "labcompat.py")
        lc = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"torch": sys.modules.get("torch") or types.ModuleType("torch")}):
            spec.loader.exec_module(lc)

        def fwd(rpy):                       # +X of the camera, in the parent link frame (the quaternion the env uses)
            w, x, y, z = lc.quat_from_rpy_wxyz(rpy)
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            return R[:, 0]
        h = fwd(layout.CAM_DEFAULTS["head"]["rpy_deg"])          # forward, 20 deg down
        np.testing.assert_allclose(h, [np.cos(np.radians(20)), 0, -np.sin(np.radians(20))], atol=1e-6)
        for n in ("wrist", "wrist_left"):
            f = fwd(layout.CAM_DEFAULTS[n]["rpy_deg"])
            self.assertGreater(f[2], 0.9)        # along the fingers (+Z of the palm frame)
            self.assertGreater(f[0], 0.2)        # towards the palm (+X)
            self.assertGreater(layout.CAM_DEFAULTS[n]["pos"][0], 0)    # mounted on the palm side

    def test_old_saved_mounts_are_replaced(self):
        import json
        import tempfile
        f = Path(tempfile.mkdtemp()) / "task.json"
        f.write_text(json.dumps({"cameras": {
            "head": {"parent": "link_head_2", "pos": [0.08, 0.0, 0.05], "rpy_deg": [0.0, 30.0, 0.0], "width": 320},
            "wrist": {"parent": "rl_dg_palm", "pos": [0.01, 0.0, 0.0], "rpy_deg": [0, 0, 0]}}}))
        t = config.load(path=f)
        self.assertEqual(t["cameras"]["head"]["pos"], [0.06, 0.0, 0.03])
        self.assertEqual(t["cameras"]["head"]["width"], 320)              # the person's other settings stay
        self.assertEqual(t["cameras"]["head"]["rpy_deg"], [0.0, 20.0, 0.0])
        self.assertEqual(t["cameras"]["wrist"]["pos"], [0.01, 0.0, 0.0])  # a mount they changed stays
        f.write_text(json.dumps({"cameras": {"head": {"parent": "link_head_2", "pos": [0.06, 0.0, 0.03],
                                                      "rpy_deg": [0.0, 0.0, 0.0]}}}))   # PR 16's level default
        self.assertEqual(config.load(path=f)["cameras"]["head"]["rpy_deg"], [0.0, 20.0, 0.0])


class JointReport(unittest.TestCase):
    """Tells 'the policy does not move it' from 'the robot does not follow'."""

    def test_verdicts(self):
        from irv import joint_report as jr
        names = ["torso_0", "torso_1", "right_arm_0", "left_arm_0", "rj_dg_1_1", "lj_dg_1_1"]
        t = np.linspace(0, 1, 50)[:, None]
        cmd = np.hstack([t * 0.5, t * 0.5, t * 0.8, t * 0.005, t * 1.0, t * 0.6])
        pos = np.hstack([t * 0.01, t * 0.01, t * 0.78, t * 0.005, t * 0.95, t * 0.6])
        kp = np.array([1e4, 1e4, 1e4, 1e4, 1e3, 0.0])
        r = jr.report(names, cmd, pos, kp)
        self.assertIn("안 따라감", r["torso"]["verdict"])
        self.assertEqual(r["right_arm"]["verdict"], "정상")
        self.assertIn("정책이 거의 안 움직임", r["left_arm"]["verdict"])
        self.assertEqual(r["left_arm"]["still_joints"], ["left_arm_0"])
        self.assertIn("stiffness 0", r["left_hand"]["verdict"])
        self.assertEqual(len(list(jr.lines(r))), 6)


class JointOrderFromCode(unittest.TestCase):
    """No usable names in meta/info.json: the joint order is read from the fork's own source / dataset files."""

    SRC = """
TORSO = [f"torso_{i}" for i in range(6)]
RIGHT_ARM = ["right_arm_%d" % i for i in range(7)]
LEFT_ARM = ["left_arm_{}".format(i) for i in range(7)]
RH = [f"rj_dg_{f}_{j}" for f in range(1, 6) for j in range(1, 5)]
class WujiInputs:
    JOINTS: list = TORSO + LEFT_ARM + RIGHT_ARM
    CAMS = ["cam_high", "cam_left_wrist", "cam_right_wrist", "x"]
"""

    def test_parse_and_pick(self):
        import tempfile
        from irv.vla import layout, openpi_load as ol
        f = Path(tempfile.mkdtemp()) / "wuji_policy.py"
        f.write_text(self.SRC)
        found = dict((w.split(" ", 1)[1], n) for w, n in ol.name_lists_in(f))
        self.assertEqual(found["TORSO"], [f"torso_{i}" for i in range(6)])
        self.assertEqual(found["RIGHT_ARM"][-1], "right_arm_6")
        self.assertEqual(found["LEFT_ARM"][0], "left_arm_0")
        self.assertEqual(found["RH"][:2], ["rj_dg_1_1", "rj_dg_1_2"])     # nested generators, outer first
        self.assertEqual(len(found["RH"]), 20)
        self.assertEqual(len(found["JOINTS"]), 20)
        urdf = [f"torso_{i}" for i in range(6)] + [f"right_arm_{i}" for i in range(7)] + [f"left_arm_{i}" for i in range(7)]
        lists = [{"source": w, "names": n} for w, n in ol.name_lists_in(f)]
        desc = {"config": "wuji", "state": {"dataset_key": "observation.state", "names": None, "dim": 20},
                "action": {"dataset_key": "action", "names": ["motor_%d" % i for i in range(20)], "dim": 20},
                "name_lists": lists}
        t = {"vla": {"state_joints": ["x"], "action_joints": []}, "cameras": {}, "sim": {}}
        t2, rep, ok = layout.apply(t, desc, urdf)
        self.assertTrue(ok, rep)
        self.assertEqual(t2["vla"]["state_joints"][6], "left_arm_0")     # TORSO + LEFT_ARM + RIGHT_ARM order
        self.assertTrue(any("JOINTS" in r for r in rep), rep)


if __name__ == "__main__":
    unittest.main()
