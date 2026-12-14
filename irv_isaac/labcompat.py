"""Isaac Lab 2.x (Isaac Sim 5.1, Real_to_sim's default) and 3.x (Isaac Sim 6.2, Real_to_sim's envs/isaac62) differ in:
  - data accessors: 2.x torch tensors, 3.x ProxyArray (`.torch`)
  - quaternion order: 2.x (w, x, y, z), 3.x (x, y, z, w)
  - writes: 2.x write_*_to_sim(data, env_ids), 3.x write_*_to_sim_index(...)
Everything in this repository goes through these helpers so both versions run the same env.
"""
import math

import torch

_V3 = None


def is_v3():
    global _V3
    if _V3 is None:
        try:
            from isaaclab.assets import Articulation
            _V3 = hasattr(Articulation, "write_root_pose_to_sim_index")
        except Exception:  # noqa: BLE001
            _V3 = False
    return _V3


def T(x):
    """A torch tensor from an Isaac Lab data field of either version."""
    return x.torch if hasattr(x, "torch") else x


def quat_wxyz_to_lab(q):
    """(w, x, y, z) -> this Isaac Lab's order. q: tuple or tensor [..., 4]."""
    if isinstance(q, torch.Tensor):
        return q[..., [1, 2, 3, 0]] if is_v3() else q
    w, x, y, z = q
    return (x, y, z, w) if is_v3() else (w, x, y, z)


def quat_lab_to_wxyz(q):
    if isinstance(q, torch.Tensor):
        return q[..., [3, 0, 1, 2]] if is_v3() else q
    if is_v3():
        x, y, z, w = q
        return (w, x, y, z)
    return tuple(q)


def quat_from_rpy_wxyz(rpy_deg):
    r, p, y = (math.radians(a) for a in rpy_deg)
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def quat_from_yaw_wxyz(yaw):
    """yaw: tensor [N] (rad) -> [N, 4] (w, x, y, z)."""
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], -1)


def quat_mul_wxyz(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_apply_wxyz(q, v):
    """Rotate vectors v [N,3] by quaternions q [N,4] (w, x, y, z)."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def write_root_pose(asset, pose_wxyz, env_ids):
    """pose [n, 7] = pos + quat (w, x, y, z), world frame."""
    pose = torch.cat([pose_wxyz[:, :3], quat_wxyz_to_lab(pose_wxyz[:, 3:])], -1)
    if hasattr(asset, "write_root_pose_to_sim_index"):
        asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    else:
        asset.write_root_pose_to_sim(pose, env_ids=env_ids)


def write_root_velocity(asset, vel, env_ids):
    if hasattr(asset, "write_root_velocity_to_sim_index"):
        asset.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
    else:
        asset.write_root_velocity_to_sim(vel, env_ids=env_ids)


def write_joint_state(robot, pos, vel, env_ids):
    if hasattr(robot, "write_joint_position_to_sim_index"):
        robot.write_joint_position_to_sim_index(position=pos, env_ids=env_ids)
        robot.write_joint_velocity_to_sim_index(velocity=vel, env_ids=env_ids)
    else:
        robot.write_joint_state_to_sim(pos, vel, env_ids=env_ids)


def set_joint_targets(robot, target, joint_ids=None, env_ids=None):
    if hasattr(robot, "set_joint_position_target_index"):
        kw = {"target": target}
        if joint_ids is not None:
            kw["joint_ids"] = joint_ids
        if env_ids is not None:
            kw["env_ids"] = env_ids
        robot.set_joint_position_target_index(**kw)
    else:
        robot.set_joint_position_target(target, joint_ids=joint_ids, env_ids=env_ids)


def body_pose_wxyz(asset, body_idx):
    pos = T(asset.data.body_pos_w)[:, body_idx]
    quat = quat_lab_to_wxyz(T(asset.data.body_quat_w)[:, body_idx])
    return pos, quat


def make_uninstanceable(stage, path):
    """Turn USD instancing off at and below `path` (both Isaac Lab versions).

    Real_to_sim's scene (the URDF importer's robot, often also the objects) uses instanceable prims, and everything
    below an instance is a read-only instance proxy: creating the cameras under robot links then fails with
    "Cannot create prim at path ... Authoring to an instance proxy is not allowed". One environment, so the memory
    instancing saves does not matter. Returns how many prims were changed."""
    prim = stage.GetPrimAtPath(str(path))
    if not prim.IsValid():
        return 0
    n, todo = 0, [prim]
    while todo:
        p = todo.pop()
        if p.IsInstance():
            p.SetInstanceable(False)       # its children become real prims of this stage, walked next
            n += 1
        todo.extend(p.GetChildren())
    return n
