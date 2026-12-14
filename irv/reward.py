"""Configurable reward: a weighted sum of named terms, each a function of the env's state tensors.

Config (configs/rewards/<preset>.json or rl.reward in the task config):

    {"terms": [{"term": "reach", "weight": 1.0, "params": {"std": 0.1}}, ...],
     "success": {"max_speed": 0.05, "max_closure": 0.3}, "drop_margin": 0.10}

State (dict of torch tensors, N envs): palm_pos [N,3], obj_pos [N,3], obj_vel [N,3], closure [N] (hand 0 open..1 closed),
table_z, obj_half_h (floats), bin_lo / bin_hi [3] (the box's inner volume), joint_pos [N,J], joint_vel [N,J],
action / prev_action [N,A], and for imitation ref_joint_pos [N,J] (the Pi0.5 trajectory at this time step).
Terms are dimensionless in roughly [0, 1] (penalties [-x, 0]) so weights compare across terms.
"""
import json

from .paths import CONFIGS

TERMS = {}


def term(fn):
    TERMS[fn.__name__] = fn
    return fn


def _t():
    import torch
    return torch


def _inside(p, lo, hi):
    torch = _t()
    lo, hi = torch.as_tensor(lo, device=p.device, dtype=p.dtype), torch.as_tensor(hi, device=p.device, dtype=p.dtype)
    return ((p >= lo) & (p <= hi)).all(-1)


def _xy_inside(p, lo, hi):
    return _inside(p[..., :2], lo[:2], hi[:2])


def _lift(s):
    return s["obj_pos"][:, 2] - (s["table_z"] + s["obj_half_h"])


@term
def reach(s, std=0.1):
    """Palm towards the object."""
    d = (s["palm_pos"] - s["obj_pos"]).norm(dim=-1)
    return 1 - _t().tanh(d / std)


@term
def grasp(s, near=0.08):
    """Hand closing while the palm is at the object."""
    d = (s["palm_pos"] - s["obj_pos"]).norm(dim=-1)
    return s["closure"] * (d < near).float()


@term
def lift(s, height=0.15, near=0.10):
    """Object raised above the table while in the hand."""
    d = (s["palm_pos"] - s["obj_pos"]).norm(dim=-1)
    return (_lift(s) / height).clamp(0, 1) * (d < near).float()


@term
def transport(s, std=0.15, min_lift=0.03):
    """Lifted object moving over the box."""
    torch = _t()
    lo, hi = torch.as_tensor(s["bin_lo"], device=s["obj_pos"].device), torch.as_tensor(s["bin_hi"], device=s["obj_pos"].device)
    ctr = (lo + hi)[:2] / 2
    d = (s["obj_pos"][:, :2] - ctr).norm(dim=-1)
    up = (_lift(s) > min_lift) | _xy_inside(s["obj_pos"], s["bin_lo"], s["bin_hi"])
    return (1 - torch.tanh(d / std)) * up.float()


@term
def above_bin(s):
    """Object over the box opening and higher than its rim."""
    return (_xy_inside(s["obj_pos"], s["bin_lo"], s["bin_hi"]) & (s["obj_pos"][:, 2] > s["bin_hi"][2])).float()


def in_bin_mask(s):
    hi = list(s["bin_hi"])
    hi[2] = hi[2] + s["obj_half_h"]           # a box standing on the floor of a shallow bin still counts
    return _inside(s["obj_pos"], s["bin_lo"], hi)


@term
def in_bin(s):
    """Object inside the box's inner volume."""
    return in_bin_mask(s).float()


@term
def release(s):
    """Hand opened while the object is in the box."""
    return in_bin_mask(s).float() * (1 - s["closure"])


def success_mask(s, max_speed=0.05, max_closure=0.3):
    return in_bin_mask(s) & (s["obj_vel"].norm(dim=-1) < max_speed) & (s["closure"] < max_closure)


@term
def success(s, max_speed=0.05, max_closure=0.3):
    """One-off bonus: in the box, at rest, hand open (also ends the episode)."""
    return success_mask(s, max_speed, max_closure).float()


@term
def imitation(s, sigma=0.25):
    """Close to the Pi0.5 trajectory's joints at this time step (teacher training). 0 when no reference."""
    if s.get("ref_joint_pos") is None:
        return _t().zeros(s["obj_pos"].shape[0], device=s["obj_pos"].device)
    err = ((s["joint_pos"] - s["ref_joint_pos"]) ** 2).sum(-1)
    return _t().exp(-err / (sigma ** 2))


@term
def action_rate(s):
    """Penalty: change of action between control steps."""
    return -((s["action"] - s["prev_action"]) ** 2).sum(-1)


@term
def joint_vel(s):
    """Penalty: joint speed."""
    return -(s["joint_vel"] ** 2).sum(-1)


def drop_mask(s, margin=0.10):
    return (s["obj_pos"][:, 2] < s["table_z"] - margin) & ~in_bin_mask(s)


@term
def drop(s, margin=0.10):
    """Penalty: object fell off the table outside the box (also ends the episode)."""
    return -drop_mask(s, margin).float()


def load_preset(name):
    return json.loads((CONFIGS / "rewards" / f"{name}.json").read_text("utf-8"))


def presets():
    return sorted(p.stem for p in (CONFIGS / "rewards").glob("*.json"))


def describe():
    return [{"term": k, "doc": (f.__doc__ or "").strip(), "params": _params(f)} for k, f in TERMS.items()]


def _params(f):
    import inspect
    return {k: v.default for k, v in inspect.signature(f).parameters.items() if v.default is not inspect.Parameter.empty}


class Reward:
    def __init__(self, spec):
        self.spec = spec
        self.terms = []
        for t in spec["terms"]:
            if t["term"] not in TERMS:
                raise ValueError(f"모르는 보상 항목: {t['term']} (가능: {', '.join(TERMS)})")
            if t.get("enabled", True) and float(t.get("weight", 0)) != 0:
                self.terms.append((t["term"], float(t["weight"]), dict(t.get("params", {}))))
        self.succ = dict(spec.get("success", {}))
        self.drop_margin = float(spec.get("drop_margin", 0.10))

    def __call__(self, s):
        torch = _t()
        total = torch.zeros(s["obj_pos"].shape[0], device=s["obj_pos"].device)
        parts = {}
        for name, w, p in self.terms:
            v = TERMS[name](s, **p) * w
            parts[name] = v
            total = total + v
        return total, parts

    def done(self, s):
        return success_mask(s, **self.succ), drop_mask(s, self.drop_margin)


def from_config(cfg):
    rl = cfg["rl"]
    spec = rl.get("reward") or load_preset(rl.get("reward_preset", "pick_place_box"))
    return Reward(spec)
