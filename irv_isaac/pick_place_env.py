"""Isaac Lab DirectRLEnv: the edited Real_to_sim scene, the RB-Y1 + DG-5F-M already in it, the target object.

Import only after `isaaclab.app.AppLauncher` has started Isaac Sim (irv_isaac/run_inference.py, irv_isaac/train.py do that).

Each env is a copy of data/projects/<p>/scene/scene_lab.usda at /World/envs/env_<i>/Scene. The robot and the object are
taken from that file (spawn=None): its pose, fixed base, drives and initial joints are what the GUI wrote. So the
robot sits where you put it, never where the original usdz had it.

control = "rl"            action [-1, 1]^A: arm joint deltas (x action_scale_arm) + hand (1 synergy value, or 20 deltas)
control = "vla_absolute"  action = absolute joint targets of the VLA's action joints (vla.action_joints, default
                          vla.state_joints, order kept)
"""
import glob
import math
import random
from pathlib import Path

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from irv import reward as reward_mod
from irv import urdf as urdf_mod
from irv import viewcam
from irv_isaac import labcompat as lc

try:
    from isaaclab.sensors import TiledCamera, TiledCameraCfg
except ImportError:  # Isaac Lab 3 folds the tiled renderer into Camera
    from isaaclab.sensors import Camera as TiledCamera, CameraCfg as TiledCameraCfg

SCENE_NS = "/World/envs/env_.*/Scene"


@configclass
class PickPlaceEnvCfg(DirectRLEnvCfg):
    decimation: int = 8
    episode_length_s: float = 20.0
    action_space: int = 8
    observation_space: int = 64
    state_space: int = 0
    sim: SimulationCfg = SimulationCfg(dt=1 / 120)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=6.0, replicate_physics=True)


def _in_scene(path, default_prim):
    rel = path[len(default_prim):] if default_prim and path.startswith(default_prim) else path
    return SCENE_NS + rel


class PickPlaceEnv(DirectRLEnv):
    cfg: PickPlaceEnvCfg

    def __init__(self, cfg, task, info, control="rl", cameras=(), demo_dirs=(), render_mode=None, **kw):
        self.task, self.info, self.control, self.camera_names = task, info, control, tuple(cameras)
        self.bounds = info["bounds"]
        if "table_top_z" not in self.bounds or "bin_inner" not in self.bounds:
            raise RuntimeError("작업대/검은 상자 위치가 없습니다. GUI의 '장면' 단계에서 역할을 정하고 다시 만들어 주세요.")
        self._demo_dirs = list(demo_dirs)
        super().__init__(cfg, render_mode, **kw)
        self._post_init()

    # ------------------------------------------------------------ scene
    def _setup_scene(self):
        t, info = self.task, self.info
        dp = info["inspect"]["default_prim"] or "/World"
        lab_usd = info["build"]["lab"]
        sim_utils.UsdFileCfg(usd_path=lab_usd).func("/World/envs/env_0/Scene", sim_utils.UsdFileCfg(usd_path=lab_usd))
        import omni.usd
        n = lc.make_uninstanceable(omni.usd.get_context().get_stage(), "/World/envs/env_0/Scene")
        if n:
            print(f"[scene] USD instancing off for {n} prims (cameras are added under robot links)", flush=True)
        rob = info["inspect"]["robot"]
        joint_init = info["build"].get("joint_init", {})
        rc = t["robot"]
        act = {
            "torso": ImplicitActuatorCfg(joint_names_expr=["torso_.*"], stiffness=None, damping=None),
            "arms": ImplicitActuatorCfg(joint_names_expr=["(right|left)_arm_.*"], stiffness=None, damping=None),
            "hands": ImplicitActuatorCfg(joint_names_expr=["[rl]j_dg_.*"], stiffness=None, damping=None),
            "rest": ImplicitActuatorCfg(joint_names_expr=["head_.*", ".*wheel.*"], stiffness=None, damping=None),
        }
        for k, v in (rc.get("actuators") or {}).items():   # optional overrides: {"arms": {"stiffness": 4000, "damping": 200}}
            if k in act:
                act[k] = ImplicitActuatorCfg(joint_names_expr=act[k].joint_names_expr, **v)
        self.robot = Articulation(ArticulationCfg(
            prim_path=_in_scene(rob["path"], dp), spawn=None,
            init_state=ArticulationCfg.InitialStateCfg(joint_pos=dict(joint_init) or {".*": 0.0}), actuators=act))
        tgt = next((o for o in t["objects"] if o.get("role") == "target"), t["objects"][0])
        self.target_cfg = tgt
        self.obj = RigidObject(RigidObjectCfg(prim_path=_in_scene(info["build"]["objects"][tgt["name"]]["path"], dp), spawn=None))
        self.cams = {}
        for name in self.camera_names:
            if name == "viewer":            # third-person camera for videos / live view, fixed in the scene
                c = viewcam.resolve(t, info)
                q = lc.quat_wxyz_to_lab(lc.quat_from_rpy_wxyz(c["rpy_deg"]))
                self.cams[name] = TiledCamera(TiledCameraCfg(
                    prim_path=SCENE_NS + "/irv_viewer_cam",
                    offset=TiledCameraCfg.OffsetCfg(pos=tuple(c["eye"]), rot=tuple(q), convention="world"),
                    data_types=["rgb"], width=int(c["width"]), height=int(c["height"]),
                    spawn=sim_utils.PinholeCameraCfg(focal_length=float(c.get("focal_length", 18.0)),
                                                     clipping_range=(0.05, 50.0))))
                self.viewer_cfg = c
                continue
            c = t["cameras"][name]
            link = rob["links"].get(c["parent"])
            if not link:
                raise RuntimeError(f"카메라 {name}: 로봇 링크 {c['parent']}를 장면에서 찾지 못했습니다.")
            q = lc.quat_wxyz_to_lab(lc.quat_from_rpy_wxyz(c.get("rpy_deg", [0, 0, 0])))
            self.cams[name] = TiledCamera(TiledCameraCfg(
                prim_path=_in_scene(link, dp) + f"/irv_{name}_cam",
                offset=TiledCameraCfg.OffsetCfg(pos=tuple(c.get("pos", (0, 0, 0))), rot=tuple(q), convention="world"),
                data_types=["rgb"], width=int(c["width"]), height=int(c["height"]),
                spawn=sim_utils.PinholeCameraCfg(focal_length=float(c.get("focal_length", 18.0)), clipping_range=(0.02, 20.0))))
        if hasattr(self.scene, "clone_environments"):
            self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["target"] = self.obj
        for n, cam in self.cams.items():
            self.scene.sensors[f"cam_{n}"] = cam

    # ------------------------------------------------------------ indices, demos
    def _post_init(self):
        t = self.task
        names = list(self.robot.joint_names)
        arm = t["robot"].get("arm", "right")
        pre, hpre = (f"{arm}_arm_", "rj_dg_" if arm == "right" else "lj_dg_")
        self.arm_ids = [i for i, n in enumerate(names) if n.startswith(pre)]
        self.hand_ids = [i for i, n in enumerate(names) if n.startswith(hpre)]
        if len(self.arm_ids) != 7 or not self.hand_ids:
            raise RuntimeError(f"팔/손 관절을 찾지 못했습니다 (arm {len(self.arm_ids)}, hand {len(self.hand_ids)}): {names}")
        self.ctrl_ids = self.arm_ids + self.hand_ids
        # regex entries expand in URDF order (Isaac's own joint order is breadth-first: fingers interleaved), so
        # `^rj_dg_` gives rj_dg_1_1, rj_dg_1_2, ... as in the dataset; then mapped to Isaac's indices by name
        order = [j["name"] for j in t.get("_joint_table", []) if j["name"] in names] or names
        self.vla_names = urdf_mod.expand(t["vla"]["state_joints"], order)
        self.vla_ids = [names.index(n) for n in self.vla_names]
        # action dims -> joints: vla.action_joints (default: the same joints as the state)
        self.act_names = urdf_mod.expand(t["vla"].get("action_joints") or t["vla"]["state_joints"], order)
        self.act_ids = [names.index(n) for n in self.act_names]
        dev = self.device
        hn = [names[i] for i in self.hand_ids]
        lo = lc.T(self.robot.data.soft_joint_pos_limits)[0, :, 0]
        hi = lc.T(self.robot.data.soft_joint_pos_limits)[0, :, 1]
        self.q_lo, self.q_hi = lo.to(dev), hi.to(dev)
        self.hand_open = torch.tensor([t["robot"].get("hand_open", {}).get(n, 0.0) for n in hn], device=dev)
        self.hand_close = torch.tensor([t["robot"].get("hand_close", {}).get(n, 0.0) for n in hn], device=dev)
        span = self.hand_close - self.hand_open
        self.hand_span2 = (span ** 2).sum().clamp_min(1e-6)
        self.palm_id = self.robot.find_bodies("rl_dg_palm" if arm == "right" else "ll_dg_palm")[0][0]
        self.tcp_off = torch.tensor([0.0, 0.0, 0.08], device=dev)
        b = self.bounds
        self.table_z = float(b["table_top_z"])
        self.bin_lo, self.bin_hi = list(b["bin_inner"][0]), list(b["bin_inner"][1])
        self.bin_ctr = torch.tensor([(self.bin_lo[i] + self.bin_hi[i]) / 2 for i in range(3)], device=dev)
        self.obj_half_h = float(self.target_cfg["size"][2]) / 2
        self.obj_home = torch.tensor(self.info["build"]["objects"][self.target_cfg["name"]]["pos"], device=dev)
        self.reward = reward_mod.from_config(t)
        self.scale_arm = float(t["rl"].get("action_scale_arm", 0.05))
        self.synergy = t["robot"].get("hand_action", "synergy") == "synergy"
        self.rl_act_dim = 7 + (1 if self.synergy else len(self.hand_ids))
        self.prev_action = torch.zeros(self.num_envs, self.rl_act_dim, device=dev)
        self.q_target = lc.T(self.robot.data.default_joint_pos).clone()
        self.noise = float(t["rl"]["student"].get("object_noise_m", 0.01))
        self.obs_noise = torch.zeros(self.num_envs, 3, device=dev)
        self.last_success = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self.last_parts = {}
        self._load_demos()
        self.ref_idx = torch.zeros(self.num_envs, dtype=torch.long, device=dev)

    def _load_demos(self):
        """Pi0.5 rollouts from irv_isaac/run_inference.py: imitation reference (joints over time) and BC pairs."""
        files = []
        for d in self._demo_dirs:
            files += sorted(glob.glob(str(Path(d) / "episode_*.npz")))
        eps = [dict(np.load(f)) for f in files]
        keep = [e for e in eps if bool(e.get("success", False))] or eps
        self.demo_eps = keep
        if keep:
            T = max(len(e["ctrl_joint_pos"]) for e in keep)
            ref = np.stack([np.concatenate([e["ctrl_joint_pos"], np.repeat(e["ctrl_joint_pos"][-1:], T - len(e["ctrl_joint_pos"]), 0)])
                            for e in keep])
            self.ref = torch.tensor(ref, dtype=torch.float32, device=self.device)
        else:
            self.ref = None

    def demos(self):
        if not self.demo_eps:
            return None
        o = np.concatenate([e["teacher_obs"] for e in self.demo_eps])
        a = np.concatenate([e["rl_action"] for e in self.demo_eps])
        return torch.tensor(o, dtype=torch.float32, device=self.device), torch.tensor(a, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------ actions
    def closure(self):
        q = lc.T(self.robot.data.joint_pos)[:, self.hand_ids]
        return (((q - self.hand_open) * (self.hand_close - self.hand_open)).sum(-1) / self.hand_span2).clamp(0, 1)

    def rl_from_targets(self, q_ctrl_target):
        """The RL-space action that would produce these arm+hand targets (to store Pi0.5 rollouts as demos)."""
        q = lc.T(self.robot.data.joint_pos)[:, self.ctrl_ids]
        arm = ((q_ctrl_target[:, :7] - q[:, :7]) / self.scale_arm).clamp(-1, 1)
        h = q_ctrl_target[:, 7:]
        if self.synergy:
            c = (((h - self.hand_open) * (self.hand_close - self.hand_open)).sum(-1) / self.hand_span2).clamp(0, 1)
            return torch.cat([arm, (2 * c - 1).unsqueeze(-1)], -1)
        return torch.cat([arm, ((h - q[:, 7:]) / self.scale_arm).clamp(-1, 1)], -1)

    def _pre_physics_step(self, actions):
        a = actions.clone()
        if self.control == "vla_absolute":
            full = self.q_target.clone()
            full[:, self.act_ids] = a
            self.prev_action = self.rl_from_targets(full[:, self.ctrl_ids])
            self.q_target = torch.max(torch.min(full, self.q_hi), self.q_lo)
            return
        a = a.clamp(-1, 1)
        self.prev_action_step = self.prev_action
        q = lc.T(self.robot.data.joint_pos)
        tgt = self.q_target.clone()
        tgt[:, self.arm_ids] = q[:, self.arm_ids] + a[:, :7] * self.scale_arm
        if self.synergy:
            c = ((a[:, 7] + 1) / 2).unsqueeze(-1)
            tgt[:, self.hand_ids] = self.hand_open + c * (self.hand_close - self.hand_open)
        else:
            tgt[:, self.hand_ids] = q[:, self.hand_ids] + a[:, 7:] * self.scale_arm
        self.q_target = torch.max(torch.min(tgt, self.q_hi), self.q_lo)
        self._cur_action = a

    def _apply_action(self):
        lc.set_joint_targets(self.robot, self.q_target)

    # ------------------------------------------------------------ state
    def _state(self):
        origins = self.scene.env_origins
        ppos, pquat = lc.body_pose_wxyz(self.robot, self.palm_id)
        palm = ppos + lc.quat_apply_wxyz(pquat, self.tcp_off.expand_as(ppos)) - origins
        obj = lc.T(self.obj.data.root_pos_w) - origins
        oq = lc.quat_lab_to_wxyz(lc.T(self.obj.data.root_quat_w))
        ov = lc.T(self.obj.data.root_lin_vel_w)
        q = lc.T(self.robot.data.joint_pos)
        qd = lc.T(self.robot.data.joint_vel)
        return palm, obj, oq, ov, q, qd

    def _get_observations(self):
        palm, obj, oq, ov, q, qd = self._state()
        phase = (self.episode_length_buf.float() / self.max_episode_length).unsqueeze(-1)
        clo = self.closure().unsqueeze(-1)
        ctr = self.bin_ctr.expand(self.num_envs, 3)
        prop = [q[:, self.ctrl_ids], qd[:, self.arm_ids] * 0.1, palm, clo, self.prev_action, phase]
        teacher = torch.cat(prop + [obj, oq, ov, obj - palm, ctr - obj, ctr], -1)
        noisy = obj + self.obs_noise + torch.randn_like(obj) * self.noise * 0.3
        student = torch.cat(prop + [noisy, noisy - palm, ctr - noisy], -1)
        out = {"policy": teacher, "teacher": teacher, "student": student, "critic": teacher}
        if self.cams:
            out["images"] = {n: lc.T(c.data.output["rgb"])[..., :3] for n, c in self.cams.items()}
        return out

    def reward_state(self):
        palm, obj, _, ov, q, qd = self._state()
        ref = None
        if self.ref is not None:
            t = self.episode_length_buf.clamp(max=self.ref.shape[1] - 1)
            ref = self.ref[self.ref_idx, t]
        act = self._cur_action if hasattr(self, "_cur_action") else self.prev_action
        return {"palm_pos": palm, "obj_pos": obj, "obj_vel": ov, "closure": self.closure(), "table_z": self.table_z,
                "obj_half_h": self.obj_half_h, "bin_lo": self.bin_lo, "bin_hi": self.bin_hi,
                "joint_pos": q[:, self.ctrl_ids], "joint_vel": qd[:, self.arm_ids], "action": act,
                "prev_action": getattr(self, "prev_action_step", self.prev_action), "ref_joint_pos": ref}

    def _get_rewards(self):
        r, parts = self.reward(self.reward_state())
        self.last_parts = parts
        if self.control == "rl" and hasattr(self, "_cur_action"):
            self.prev_action = self._cur_action
        return r

    def _get_dones(self):
        s = self.reward_state()
        succ, drop = self.reward.done(s)
        self.last_success = succ.clone()
        self.extras["success"] = self.last_success
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        return succ | drop, timeout

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        n = len(env_ids)
        dq = lc.T(self.robot.data.default_joint_pos)[env_ids].clone()
        lc.write_joint_state(self.robot, dq, torch.zeros_like(dq), env_ids)
        self.q_target[env_ids] = dq
        o = self.target_cfg
        pos = self.obj_home.expand(n, 3).clone()
        r = float(o.get("randomize_xy", 0.0))
        if r:
            pos[:, :2] += (torch.rand(n, 2, device=self.device) * 2 - 1) * r
        yaw = torch.full((n,), math.radians((o.get("rpy_deg") or [0, 0, 0])[2]), device=self.device)
        ry = math.radians(float(o.get("randomize_yaw_deg", 0.0)))
        if ry:
            yaw += (torch.rand(n, device=self.device) * 2 - 1) * ry
        pose = torch.cat([pos + self.scene.env_origins[env_ids], lc.quat_from_yaw_wxyz(yaw)], -1)
        lc.write_root_pose(self.obj, pose, env_ids)
        lc.write_root_velocity(self.obj, torch.zeros(n, 6, device=self.device), env_ids)
        self.prev_action[env_ids] = 0
        self.obs_noise[env_ids] = torch.randn(n, 3, device=self.device) * self.noise
        if self.ref is not None:
            self.ref_idx[env_ids] = torch.randint(0, self.ref.shape[0], (n,), device=self.device)


def obs_dims(task):
    """Teacher/student/critic sizes without building the env (for configs and checkpoints)."""
    hand = 20
    A = 7 + (1 if task["robot"].get("hand_action", "synergy") == "synergy" else hand)
    prop = 7 + hand + 7 + 3 + 1 + A + 1
    return {"teacher": prop + 3 + 4 + 3 + 3 + 3 + 3, "student": prop + 9, "critic": prop + 19}, A


def make_env(task, info, control="rl", cameras=(), num_envs=None, demo_dirs=(), device=None):
    s = task["sim"]
    cfg = PickPlaceEnvCfg()
    cfg.sim = SimulationCfg(dt=1.0 / s["physics_hz"], render_interval=s["physics_hz"] // s["control_hz"],
                            device=device or s.get("device", "cuda:0"))
    cfg.decimation = s["physics_hz"] // s["control_hz"]
    cfg.episode_length_s = float(s["episode_s"])
    cfg.scene = InteractiveSceneCfg(num_envs=int(num_envs or s["num_envs"]), env_spacing=float(s["env_spacing"]),
                                    replicate_physics=True)
    dims, A = obs_dims(task)
    cfg.observation_space = dims["teacher"]
    if control == "vla_absolute":
        names = [j["name"] for j in task.get("_joint_table", [])]
        spec = task["vla"].get("action_joints") or task["vla"]["state_joints"]
        cfg.action_space = len(urdf_mod.expand(spec, names)) if names else 27
    else:
        cfg.action_space = A
    return PickPlaceEnv(cfg, task, info, control=control, cameras=cameras, demo_dirs=demo_dirs)


class VecEnv:
    """irv.rl.teacher_student's interface on top of the Isaac Lab env."""

    def __init__(self, env):
        self.env = env
        self.num_envs, self.device = env.num_envs, env.device
        self.act_dim = env.rl_act_dim
        o = env._get_observations()
        self.obs_dims = {k: int(o[k].shape[-1]) for k in ("teacher", "student", "critic")}

    def reset(self):
        o, _ = self.env.reset()
        return o

    def step(self, a):
        o, r, term, trunc, extras = self.env.step(a)
        done = term | trunc
        return o, r, done, {"success": self.env.last_success, "parts": self.env.last_parts}

    def demos(self):
        return self.env.demos()
