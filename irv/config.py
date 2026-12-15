"""Task config: configs/task_default.json merged with the person's saved copy (data/projects/<name>/task.json)."""
import copy
import json
from pathlib import Path

from .paths import CONFIGS, project_dir

DEFAULT_FILE = CONFIGS / "task_default.json"
REPLACE = {"joint_init", "hand_open", "hand_close", "image_keys", "reward", "actuators"}   # dicts saved whole, not merged


def merge(base, over):
    """Dicts merge key by key; lists and values from `over` replace."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in REPLACE:
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def default():
    return json.loads(DEFAULT_FILE.read_text("utf-8"))


OLD_LAUNCH = ("cd {openpi_dir} && uv run --no-sync scripts/serve_policy.py --port {port} policy:checkpoint "
              "--policy.config={train_config} --policy.dir={checkpoint}")

# camera mounts before the RB-Y1 / DG-5F ones (irv/vla/layout.py CAM_DEFAULTS): a saved copy of these is replaced
OLD_CAMS = {
    "head": [{"parent": "link_head_2", "pos": [0.08, 0.0, 0.05], "rpy_deg": [0.0, 30.0, 0.0]},
             {"parent": "link_head_2", "pos": [0.06, 0.0, 0.03], "rpy_deg": [0.0, 0.0, 0.0]}],   # PR 16, level
    "wrist": [{"parent": "rl_dg_palm", "pos": [0.0, -0.06, 0.04], "rpy_deg": [0.0, 0.0, 0.0]}],
    "wrist_left": [{"parent": "ll_dg_palm", "pos": [0.0, 0.06, 0.04], "rpy_deg": [0.0, 0.0, 0.0]}],
}


def _migrate_cams(saved):
    cams = saved.get("cameras") or {}
    for name, olds in OLD_CAMS.items():
        c = cams.get(name)
        for old in olds:
            if isinstance(c, dict) and all(c.get(k) == v for k, v in old.items()):
                for k in old:
                    c.pop(k)      # the default's new mount fills in (merge)
                break


def _migrate_objects(saved):
    """Saved orange box with no position from before table_anchor: put it where the default now puts it (halfway from
    the workbench centre to the near-left corner, the person's choice 2026-12-15)."""
    for o in saved.get("objects") or []:
        if isinstance(o, dict) and o.get("name") == "orange_box" and o.get("pos") is None and "table_anchor" not in o:
            o["table_anchor"] = [-0.5, 0.5]


def load(project="default", path=None):
    f = Path(path) if path else project_dir(project) / "task.json"
    saved = json.loads(f.read_text("utf-8")) if f.is_file() else {}
    if (saved.get("vla") or {}).get("launch_cmd") == OLD_LAUNCH:   # the old default: now the built-in RTC server
        saved["vla"]["launch_cmd"] = ""
    _migrate_cams(saved)
    _migrate_objects(saved)
    return merge(default(), saved)


def save(cfg, project="default"):
    validate(cfg)
    f = project_dir(project) / "task.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), "utf-8")
    tmp.replace(f)
    return f


def _vec(v, n, what):
    if v is None:
        return
    if not (isinstance(v, (list, tuple)) and len(v) == n and all(isinstance(x, (int, float)) for x in v)):
        raise ValueError(f"{what}: 숫자 {n}개가 필요합니다 (받은 값: {v!r})")


def validate(cfg):
    """Catch the mistakes a form can make before Isaac Sim is started for minutes."""
    _vec(cfg["robot"]["pose"].get("xyz"), 3, "로봇 위치 xyz")
    _vec(cfg["robot"]["pose"].get("rpy_deg"), 3, "로봇 회전 rpy")
    for k, v in cfg["robot"].get("joint_init", {}).items():
        if not isinstance(v, (int, float)):
            raise ValueError(f"관절 초기값 {k}: 숫자가 아닙니다 ({v!r})")
    names = set()
    for o in cfg.get("objects", []):
        if not o.get("name") or not o["name"].replace("_", "").isalnum():
            raise ValueError(f"물체 이름은 영문/숫자/_ 만: {o.get('name')!r}")
        if o["name"] in names:
            raise ValueError(f"물체 이름이 겹칩니다: {o['name']}")
        names.add(o["name"])
        _vec(o.get("size"), 3, f"{o['name']} 크기")
        _vec(o.get("pos"), 3, f"{o['name']} 위치")
        _vec(o.get("table_anchor"), 2, f"{o['name']} 작업대 위 위치")
        if o.get("table_anchor") and any(abs(v) > 1 for v in o["table_anchor"]):
            raise ValueError(f"{o['name']} 작업대 위 위치는 -1 ~ 1 사이입니다")
        _vec(o.get("color"), 3, f"{o['name']} 색")
        if any(s <= 0 for s in o["size"]):
            raise ValueError(f"{o['name']} 크기는 0보다 커야 합니다")
        if o.get("mass", 1) <= 0:
            raise ValueError(f"{o['name']} 질량은 0보다 커야 합니다")
    if sum(1 for o in cfg.get("objects", []) if o.get("role") == "target") > 1:
        raise ValueError("role=target 물체는 하나만 둘 수 있습니다")
    s = cfg["sim"]
    if s["physics_hz"] % s["control_hz"]:
        raise ValueError("physics_hz는 control_hz의 배수여야 합니다")
    return True


def target_object(cfg):
    objs = cfg.get("objects", [])
    return next((o for o in objs if o.get("role") == "target"), objs[0] if objs else None)
