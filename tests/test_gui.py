"""GUI end to end without Isaac Sim: fake Real_to_sim folder, fake claude CLI, real HTTP server."""
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TMP = Path(tempfile.mkdtemp())
os.environ["IRV_DATA"] = str(TMP / "data")
os.environ["IRV_CACHE"] = str(TMP / "cache")
os.environ["REAL_TO_SIM_DIR"] = str(TMP / "Real_to_sim")
os.environ.pop("ANTHROPIC_API_KEY", None)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

FAKE_CLAUDE = TMP / "claude"
FAKE_CLAUDE.write_text("""#!/usr/bin/env python3
import json, sys, os
p = sys.argv[sys.argv.index('-p') + 1]
open(os.environ['FAKE_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')
if 'workbench' in p:
    ans = {"workbench": "/World/Support/obj_a", "bin": "/World/Objects/obj_b", "confidence": 0.9, "why": "green big top; dark small box"}
else:
    ans = {"diagnosis": "ok", "reward_changes": [], "hyperparams": {}, "confidence": 0.5}
print(json.dumps({"type": "result", "is_error": False, "result": "```json\\n" + json.dumps(ans) + "\\n```", "total_cost_usd": 0.01}))
""")
FAKE_CLAUDE.chmod(0o755)
os.environ["CLAUDE_BIN"] = str(FAKE_CLAUDE)
os.environ["FAKE_LOG"] = str(TMP / "claude_calls.log")

import fakes  # noqa: E402
from irv import paths as _paths  # noqa: E402

_paths.DATA, _paths.CACHE = Path(os.environ["IRV_DATA"]), Path(os.environ["IRV_CACHE"])   # irv may be imported already

r2s = TMP / "Real_to_sim"
real_urdf = ROOT.parent / "Real_to_sim/robots/rby1_dg5f"
(r2s / "robots").mkdir(parents=True)
if real_urdf.is_dir():
    shutil.copytree(real_urdf, r2s / "robots/rby1_dg5f", ignore=shutil.ignore_patterns("meshes"))
fakes.make_scene(r2s / "runs/job_names/output", names=True)
fakes.make_scene(r2s / "runs/job_plain/output", names=False)

from gui import server  # noqa: E402


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class GUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.APP["settings"] = server.load_settings()
        server.APP["settings"]["isaac_runtime"] = "local"
        server.APP["settings"]["isaaclab_root"] = str(TMP / "no_isaaclab")
        server.APP["mgr"] = server.jobs.Manager("default")
        cls.port = free_port()
        cls.srv = server.ThreadingHTTPServer(("127.0.0.1", cls.port), server.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def call(self, path, body=None, host="127.0.0.1"):
        url = f"http://127.0.0.1:{self.port}{path}"
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "Host": f"{host}:{self.port}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def wait_job(self, jid, t=120):
        t0 = time.time()
        while time.time() - t0 < t:
            st = self.call("/api/state")[1]
            j = next(x for x in st["jobs"] if x["id"] == jid)
            if j["status"] not in ("running", "queued"):
                return j
            time.sleep(0.3)
        self.fail("job did not finish")

    def test_flow(self):
        code, st = self.call("/api/state")
        self.assertEqual(code, 200)
        self.assertEqual(len(st["scenes"]), 2)
        self.assertTrue(any(j["name"] == "rby1_dg5f" or j["name"].startswith("right_arm") for j in st["joints"]) or not real_urdf.is_dir())
        scene = next(s for s in st["scenes"] if s["job"] == "job_names")
        code, ins = self.call("/api/scene/inspect", {"usd": scene["path"]})
        self.assertEqual(code, 200, ins)
        self.assertTrue(ins["robot"]["found"])
        self.assertEqual(ins["roles_local"]["workbench"], "/World/Support/green_table")
        # 2. robot pose + joints, 3. object
        code, r = self.call("/api/task", {"task": {"robot": {"pose": {"xyz": [0.9, -1.1, 0.0], "rpy_deg": [0, 0, 90]},
                                                            "joint_init": {"right_arm_3": -1.2, "rj_dg_2_2": 0.4}}}})
        self.assertEqual(code, 200, r)
        code, r = self.call("/api/task", {"task": {"objects": [{"name": "orange_box", "shape": "box", "size": [0.1, 0.1, 0.1],
                                                               "color": [1, 0.45, 0], "mass": 0.2, "pos": [0.0, 0.0, 0.8], "role": "target"}]}})
        self.assertEqual(code, 200, r)
        code, bad = self.call("/api/task", {"task": {"objects": [{"name": "a b", "size": [0.1, 0.1, 0.1]}]}})
        self.assertEqual(code, 400)
        code, r = self.call("/api/scene/build", {})
        self.assertEqual(code, 200, r)
        j = self.wait_job(r["job"]["id"])
        self.assertEqual(j["status"], "done", self.call(f"/api/log?id={j['id']}")[1]["text"])
        st = self.call("/api/state")[1]
        si = st["scene_info"]
        self.assertAlmostEqual(si["build"]["robot"]["xyz"][0], 0.9)
        self.assertIn("right_arm_3", si["build"]["joint_init"])
        self.assertEqual(si["roles"]["source"]["bin"], "local")
        self.assertIn("bin_inner", si["bounds"])
        # 4. inference without Isaac Lab: fails cleanly with a message
        code, r = self.call("/api/task", {"task": {"vla": {"mode": "connect", "server": "127.0.0.1:1"}}})
        code, r = self.call("/api/vla/run", {"checkpoint": ""})
        self.assertEqual(code, 200, r)
        j = self.wait_job(r["job"]["id"])
        self.assertEqual(j["status"], "failed")
        self.assertIn("연결할 수 없습니다", j["error"])
        # 60-D layout check (torso + arms + hands), regexes expanded in URDF order
        if real_urdf.is_dir():
            code, r = self.call("/api/task", {"task": {"vla": {"state_joints": ["^torso_", "^right_arm_", "^left_arm_", "^rj_dg_", "^lj_dg_"],
                                                                "action_joints": []}}})
            code, jc = self.call("/api/vla/joints", {})
            self.assertEqual(code, 200, jc)
            self.assertEqual(jc["state_joints"]["dim"], 60)
            self.assertEqual(jc["action_joints"]["names"], jc["state_joints"]["names"])
            hand = [n for n in jc["state_joints"]["names"] if n.startswith("rj_dg_")]
            self.assertEqual(hand[:5], ["rj_dg_1_1", "rj_dg_1_2", "rj_dg_1_3", "rj_dg_1_4", "rj_dg_2_1"])
        # checkpoint facts (norm stats dims) for the 4th step
        ck = TMP / "ck/pi05_x/exp/100"
        (ck / "params").mkdir(parents=True)
        (ck / "assets/rby1").mkdir(parents=True)
        (ck / "assets/rby1/norm_stats.json").write_text(json.dumps({"norm_stats": {"state": {"mean": [0] * 60}, "actions": {"mean": [0] * 60}}}))
        code, info = self.call("/api/vla/ckpt_info", {"path": str(ck)})
        self.assertEqual(code, 200, info)
        self.assertEqual((info["format"], info["norm_dims"]["actions"], info["asset_ids"]), ("jax", 60, ["rby1"]))
        # viewer camera from the built scene
        from irv import viewcam
        vc = viewcam.resolve(st["task"], si)
        self.assertGreater(vc["eye"][2], vc["target"][2])
        # host check
        code, _ = self.call("/api/state", host="evil.example")
        self.assertEqual(code, 403)

    def test_claude_only_when_unsure_and_cached(self):
        log = Path(os.environ["FAKE_LOG"])
        before = len(log.read_text().splitlines()) if log.exists() else 0
        scene = r2s / "runs/job_plain/output/scene.usdz"
        from irv import config, roles, scene_edit
        info = scene_edit.inspect(scene)
        cfg = config.default()
        loc = roles.local(info)
        r = roles.resolve(cfg, info)
        n1 = len(log.read_text().splitlines()) if log.exists() else 0
        if loc["sure"]["workbench"] and loc["sure"]["bin"]:
            self.assertEqual(n1, before)        # local scoring was sure: Claude never called
        else:
            self.assertEqual(n1, before + 1)
            r2 = roles.resolve(cfg, info)
            self.assertEqual(len(log.read_text().splitlines()), n1)   # cached
            self.assertEqual(r2["workbench"], "/World/Support/obj_a")
        # forced unsure: config with nothing sure -> exactly one call, then cache
        from irv import claude_assist
        ans = claude_assist.ask_json("t", "workbench? x", max_calls=1)
        ans2 = claude_assist.ask_json("t", "workbench? x", max_calls=1)
        self.assertTrue(ans2.get("_cached"))
        with self.assertRaises(claude_assist.ClaudeUnavailable):
            claude_assist.ask_json("t", "workbench? y", max_calls=0)
        argv = json.loads(log.read_text().splitlines()[-1])
        self.assertIn("--tools", argv)
        self.assertIn("--no-session-persistence", argv)
        self.assertEqual(ans["bin"], "/World/Objects/obj_b")


if __name__ == "__main__":
    unittest.main()


class JobQueue(unittest.TestCase):
    """Jobs run one at a time, in order; a queued job can be cancelled."""

    def test_one_at_a_time(self):
        import threading as th
        mgr = server.jobs.Manager("queue_test")
        gates = [th.Event() for _ in range(3)]
        order = []

        def make(i):
            j = mgr._new("play", f"job {i}")
            def fn(job):
                order.append(("start", i))
                gates[i].wait(10)
                order.append(("end", i))
            return mgr._thread(j, fn)
        a, b, c = make(0), make(1), make(2)
        time.sleep(0.3)
        st = {m["id"]: m for m in mgr.list()}
        self.assertEqual(st[a.id]["status"], "running")
        self.assertEqual((st[b.id]["status"], st[b.id]["ahead"]), ("queued", 1))
        self.assertEqual((st[c.id]["status"], st[c.id]["ahead"]), ("queued", 2))
        self.assertTrue(mgr.stop(c.id))                  # cancel the last one while it waits
        gates[0].set()
        time.sleep(0.5)
        self.assertEqual(b.meta["status"], "running")
        gates[1].set()
        b.thread.join(5)
        c.thread.join(5)
        self.assertEqual(order, [("start", 0), ("end", 0), ("start", 1), ("end", 1)])
        self.assertEqual((a.meta["status"], b.meta["status"], c.meta["status"]), ("done", "done", "stopped"))
        self.assertEqual(mgr.queue, [])
