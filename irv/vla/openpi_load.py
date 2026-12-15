"""Load the person's openpi code + checkpoint the same way Seungtae451/pi0.5_analyzer does.

Runs inside the person's openpi virtualenv (<openpi>/.venv/bin/python, cwd = openpi folder), so their own (e.g. the
60-D wuji) configs, transforms and model code are used. Nothing here imports openpi at module level.

  load_train_config("pi05_my_robot")             openpi's registered config (training.config.get_config)
  load_train_config("path/to/file.py:VAR")       a TrainConfig defined in a file (default variable CONFIG)
  resolve_norm_stats(cfg, data_config, ckpt, ds) norm stats in the order openpi itself would find them, else computed
  install_offline_guard(tokenizer, roots)        no internet needed (PaliGemma tokenizer / gs:// assets)
  create_policy(config, checkpoint, ...)         policy_config.create_trained_policy with the above
"""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
if sys.path and sys.path[0] and pathlib.Path(sys.path[0]).resolve() == pathlib.Path(__file__).resolve().parent:
    sys.path.pop(0)     # run as a script: do not let this folder's modules shadow openpi's imports
# cwd = the openpi folder chosen in the GUI. Its own code comes first, so a python whose venv was made for another
# openpi checkout (e.g. plain openpi on this server, wuji-modified code copied from the training server) runs this code.
_cwd = pathlib.Path.cwd()
for _p in (_cwd / "packages" / "openpi-client" / "src", _cwd / "src"):
    if (_p / "openpi").is_dir() or (_p / "openpi_client").is_dir():
        if str(_p) in sys.path:
            sys.path.remove(str(_p))
        sys.path.insert(0, str(_p))
if _cwd.is_dir() and str(_cwd) not in sys.path:
    sys.path.append(str(_cwd))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_train_config(spec: str):
    """`pi05_my_robot` -> openpi's registered config; `path/to/file.py:VAR` -> a TrainConfig defined in a file."""
    spec = spec.strip()
    if ".py:" in spec or spec.endswith(".py"):
        path, _, var = spec.partition(":")
        p = pathlib.Path(path).expanduser().resolve()
        mod_spec = importlib.util.spec_from_file_location(f"_pi05_cfg_{abs(hash(p))}", p)
        mod = importlib.util.module_from_spec(mod_spec)
        sys.path.insert(0, str(p.parent))
        mod_spec.loader.exec_module(mod)
        return getattr(mod, var or "CONFIG")
    from openpi.training import config as _config

    return _config.get_config(spec)


def list_configs() -> dict:
    """Registered TrainConfig names (+ model / repo_id / horizon / action_dim), like pi0.5_analyzer's info.py."""
    from openpi.training import config as _config

    out = []
    for name, c in getattr(_config, "_CONFIGS_DICT", {}).items():
        m = c.model
        repo = getattr(c.data, "repo_id", None)
        out.append({"name": name, "model": type(m).__name__, "pi05": bool(getattr(m, "pi05", False)),
                    "action_horizon": getattr(m, "action_horizon", None), "action_dim": getattr(m, "action_dim", None),
                    "repo_id": repo if isinstance(repo, str) else None})
    return {"python": sys.executable, "configs": out}


def resolve_norm_stats(cfg, data_config, ckpt: pathlib.Path, dataset: str = ""):
    """1. <ckpt>/assets/<asset_id>/norm_stats.json (what serve_policy uses)  2. the only norm_stats.json under
    <ckpt>/assets/ (asset_id in the config differs)  3. the config's own assets (openpi/assets/<config>/<asset_id>)
    4. computed from the training dataset (the given folder, else the config's repo_id in the LeRobot cache) like
    openpi's scripts/compute_norm_stats.py, saved once under NORM_CACHE and reused."""
    from openpi.shared import normalize

    asset_id = data_config.asset_id
    tried = []
    if asset_id:
        p = ckpt / "assets" / asset_id
        tried.append(str(p / "norm_stats.json"))
        if (p / "norm_stats.json").is_file():
            log(f"norm stats: 체크포인트 {p}/norm_stats.json")
            return normalize.load(p), f"checkpoint:{asset_id}"
    found = sorted((ckpt / "assets").glob("**/norm_stats.json")) if (ckpt / "assets").is_dir() else []
    if len(found) == 1:
        rel = found[0].parent.relative_to(ckpt / "assets")
        log(f"norm stats: 체크포인트 assets/{rel} 사용 (config 의 asset_id '{asset_id}' 와 이름이 다름)")
        return normalize.load(found[0].parent), f"checkpoint:{rel}"
    if len(found) > 1:
        names = ", ".join(str(f.parent.relative_to(ckpt / "assets")) for f in found)
        raise SystemExit(f"NORMSTATS: 체크포인트 assets/ 에 norm stats 가 여러 개({names})인데 config 의 asset_id "
                         f"'{asset_id}' 와 맞는 것이 없습니다. config 를 확인하세요.")
    if data_config.norm_stats:
        src = pathlib.Path(cfg.assets_dirs) / (asset_id or "")
        log(f"norm stats: 체크포인트에 없어서 openpi assets 폴더의 것을 씁니다 ({src})")
        return data_config.norm_stats, f"openpi-assets:{src}"
    tried.append(str(pathlib.Path(cfg.assets_dirs) / (asset_id or "?") / "norm_stats.json"))
    repo_id = data_config.repo_id if isinstance(data_config.repo_id, str) else ""
    root = lerobot_root(repo_id, dataset)
    cache = norm_cache_dir(cfg, data_config, root)
    if (cache / "norm_stats.json").is_file():
        log(f"norm stats: 체크포인트/config 에 없어서 전에 데이터셋으로 계산한 것을 씁니다 ({cache}/norm_stats.json)")
        return normalize.load(cache), f"computed:{cache}"
    if root is None:
        raise SystemExit("NORMSTATS: norm stats 를 찾지 못했고, 다시 계산할 학습 데이터셋도 찾지 못했습니다. 찾아본 곳: "
                         + " , ".join(tried) + f" . GUI 4단계의 '데이터셋 폴더'에 LeRobot 데이터셋(meta/info.json 이 있는 "
                         f"폴더, repo_id={repo_id or '?'})을 넣으면 그 데이터로 계산합니다.")
    return compute_norm_stats(cfg, data_config, root, repo_id, cache), f"computed:{cache}"


NORM_CACHE = REPO / "computed_norm_stats"


def norm_cache_dir(cfg, data_config, root):
    import hashlib
    key = f"{getattr(cfg, 'name', '')}|{data_config.asset_id}|{root}"
    tag = hashlib.sha1(key.encode()).hexdigest()[:10]
    name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(getattr(cfg, "name", "config")))
    return NORM_CACHE / f"{name}_{tag}"


def _lerobot_classes():
    try:  # lerobot pinned by openpi (v2.1 datasets)
        from lerobot.common.datasets import lerobot_dataset as m
    except ImportError:  # newer lerobot
        from lerobot.datasets import lerobot_dataset as m
    return m.LeRobotDataset, m.LeRobotDatasetMetadata


def _to_numpy(tree):
    if isinstance(tree, dict):
        return {k: _to_numpy(v) for k, v in tree.items()}
    if hasattr(tree, "detach"):
        return tree.detach().cpu().numpy()
    return tree


def compute_norm_stats(cfg, data_config, root, repo_id, out_dir, max_frames=None):
    """openpi scripts/compute_norm_stats.py on the training dataset: repack + data input transforms, RunningStats on
    state / action chunks. Like pi0.5_analyzer, up to IRV_NORM_FRAMES (default 20000) evenly spaced frames."""
    import numpy as np
    from openpi import transforms as _transforms
    from openpi.shared import normalize

    max_frames = int(max_frames or os.environ.get("IRV_NORM_FRAMES", 20000))
    LeRobotDataset, LeRobotDatasetMetadata = _lerobot_classes()
    repo_id = repo_id or root.name
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    H = int(cfg.model.action_horizon)
    keys = list(data_config.action_sequence_keys)
    ds = LeRobotDataset(repo_id, root=root, delta_timestamps={k: [t / meta.fps for t in range(H)] for k in keys})
    tf = _transforms.compose([*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs])
    prompt_tf = _transforms.PromptFromLeRobotTask(meta.tasks) if getattr(data_config, "prompt_from_task", False) else None
    n = len(ds)
    idx = np.unique(np.linspace(0, n - 1, min(n, max_frames)).astype(int))
    log(f"norm stats 가 없어서 데이터셋으로 계산합니다: {root} ({len(idx)} / {n} 프레임, 처음 한 번만)")
    stats = {"state": normalize.RunningStats(), "actions": normalize.RunningStats()}
    buf = {k: [] for k in stats}
    for i, j in enumerate(idx):
        item = _to_numpy(ds[int(j)])
        if prompt_tf is not None:
            item = prompt_tf(item)
        item = tf(item)
        for k in stats:
            buf[k].append(np.asarray(item[k], np.float32))
        if len(buf["state"]) >= 256 or i == len(idx) - 1:
            for k in stats:
                stats[k].update(np.stack(buf[k]))
                buf[k] = []
        if i % 1000 == 0:
            log(f"  norm stats {i}/{len(idx)}")
    ns = {k: s.get_statistics() for k, s in stats.items()}
    normalize.save(out_dir, ns)
    log(f"계산한 norm stats 저장: {out_dir}/norm_stats.json (다음부터 이 파일을 씁니다)")
    return ns


TOKENIZER_URL = "gs://big_vision/paligemma_tokenizer.model"


def find_tokenizer(extra_roots=()) -> pathlib.Path | None:
    """paligemma_tokenizer.model: openpi's cache, folders near the checkpoint, the pi0.5_analyzer copy next to us."""
    roots = [os.environ.get("OPENPI_DATA_HOME", ""), "~/.cache/openpi", *extra_roots,
             str(REPO / "third_party" / "paligemma"),          # remote mode: the copy pushed with the code
             str(REPO.parent / "pi0.5_analyzer" / "third_party" / "paligemma"),
             str(REPO.parent / "pi05_analyzer" / "third_party" / "paligemma")]
    for r in roots:
        if not r:
            continue
        base = pathlib.Path(r).expanduser()
        for cand in (base / "big_vision" / "paligemma_tokenizer.model", base / "paligemma_tokenizer.model"):
            if cand.is_file():
                return cand.resolve()
    return None


def install_offline_guard(tokenizer: str = "", search_roots=()) -> None:
    """openpi without internet: tokenizer from a local file, gs://openpi-assets norm stats skipped (the checkpoint's
    own are used), any other missing gs:// file stops with a clear message instead of a network error."""
    from openpi.shared import download

    orig = download.maybe_download
    tok = pathlib.Path(tokenizer).expanduser().resolve() if tokenizer else find_tokenizer(search_roots)

    def cached(url: str) -> pathlib.Path | None:
        from urllib.parse import urlparse

        u = urlparse(url)
        p = download.get_cache_dir() / u.netloc / u.path.strip("/")
        return p if p.exists() else None

    def guarded(url, *args, **kwargs):
        url_s = str(url)
        if not url_s.startswith(("gs://", "s3://", "http://", "https://")):
            return orig(url, *args, **kwargs)
        if url_s == TOKENIZER_URL:
            if tok is not None and tok.is_file():
                return tok
            hit = cached(url_s)
            if hit is not None:
                return hit
            raise SystemExit("OFFLINE: PaliGemma 토크나이저(paligemma_tokenizer.model)가 없습니다. 학습한 PC 의 "
                             "~/.cache/openpi/big_vision/paligemma_tokenizer.model 을 같은 경로에 복사하거나 GUI 의 "
                             "'토크나이저 파일' 칸에 그 파일 경로를 넣으세요.")
        hit = cached(url_s)
        if hit is not None:
            return hit
        if "/assets/" in url_s or url_s.rstrip("/").endswith("/assets"):
            log(f"(참고) config 가 가리키는 {url_s} 는 받지 않습니다. norm stats 는 체크포인트 안에서 찾습니다.")
            raise FileNotFoundError(url_s)
        raise SystemExit(f"OFFLINE: openpi 가 {url_s} 를 내려받으려 했지만 인터넷에 나갈 수 없습니다. "
                         f"다른 PC 에서 받아 {download.get_cache_dir()} 아래 같은 경로에 두세요.")

    download.maybe_download = guarded
    log(f"오프라인 모드: 토크나이저 = {tok if tok else '(openpi 캐시)' if cached(TOKENIZER_URL) else '없음'}")


def create_policy(config: str, checkpoint: str, *, tokenizer: str = "", online: bool = False, num_steps: int = 10,
                  default_prompt: str | None = None, dataset: str = ""):
    """(policy, train_config, facts) built like serve_policy / pi0.5_analyzer's open-loop test."""
    from openpi.policies import policy_config

    ckpt = pathlib.Path(checkpoint).expanduser().resolve()
    if ckpt.name == "params" and not (ckpt / "params").exists():
        ckpt = ckpt.parent
    if not online:
        install_offline_guard(tokenizer, [str(ckpt), str(ckpt.parent), str(ckpt.parent.parent), str(pathlib.Path.cwd())])
    cfg = load_train_config(config)
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    norm_stats, ns_source = resolve_norm_stats(cfg, data_config, ckpt, dataset)
    log(f"config={getattr(cfg, 'name', config)}  model={type(cfg.model).__name__} pi05={getattr(cfg.model, 'pi05', '?')}  "
        f"H={cfg.model.action_horizon}  action_dim={cfg.model.action_dim}")
    log("정책 로드 중 ...")
    t0 = time.time()
    policy = policy_config.create_trained_policy(cfg, ckpt, norm_stats=norm_stats, default_prompt=default_prompt,
                                                 sample_kwargs={"num_steps": num_steps})
    log(f"정책 로드 {time.time() - t0:.1f}s")
    dims = {k: len(getattr(v, "mean", []) if not isinstance(v, dict) else v.get("mean", [])) for k, v in norm_stats.items()}
    facts = {"config": getattr(cfg, "name", config), "checkpoint": str(ckpt), "norm_stats_source": ns_source,
             "norm_dims": dims, "action_horizon": int(cfg.model.action_horizon),
             "model_action_dim": int(cfg.model.action_dim), "asset_id": data_config.asset_id,
             "repo_id": data_config.repo_id if isinstance(data_config.repo_id, str) else None}
    return policy, cfg, facts


def _flatten(tree, prefix=()):
    """RepackTransform structure -> [(policy key path tuple, dataset key)]."""
    out = []
    if isinstance(tree, dict):
        for k, v in tree.items():
            out += _flatten(v, prefix + (str(k),))
    elif isinstance(tree, str):
        out.append((prefix, tree))
    return out


def lerobot_root(repo_id: str, dataset: str = "") -> pathlib.Path | None:
    """Where the training dataset lives: the given folder, $HF_LEROBOT_HOME/<repo_id>, ~/.cache/huggingface/lerobot/<repo_id>."""
    cands = []
    if dataset:
        cands.append(pathlib.Path(dataset).expanduser())
    if repo_id:
        for base in (os.environ.get("HF_LEROBOT_HOME", ""),
                     os.path.join(os.environ.get("HF_HOME", ""), "lerobot") if os.environ.get("HF_HOME") else "",
                     "~/.cache/huggingface/lerobot"):
            if base:
                cands.append(pathlib.Path(base).expanduser() / repo_id)
    for c in cands:
        if (c / "meta" / "info.json").is_file():
            return c.resolve()
    return None


def _names(feat):
    n = (feat or {}).get("names")
    if isinstance(n, dict):            # {"motors": [...]} (lerobot v2) or {"axes": [...]}
        n = next((v for v in n.values() if isinstance(v, list)), None)
    if isinstance(n, list) and n and all(isinstance(x, str) for x in n):
        return n
    return None


def describe(config: str, checkpoint: str = "", dataset: str = "") -> dict:
    """Everything the simulator needs to feed this policy, read from the training setup itself:
    the policy's input keys (from the config's repack transform: dataset key -> policy key), the dataset's state /
    action names, camera keys and sizes, fps and task text (LeRobot meta/), horizon, action dim, norm stats dims."""
    if not os.environ.get("IRV_OPENPI_ONLINE"):
        install_offline_guard(os.environ.get("IRV_TOKENIZER", ""), [checkpoint] if checkpoint else [])
    cfg = load_train_config(config)
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    repo_id = data_config.repo_id if isinstance(data_config.repo_id, str) else None
    pairs = []
    for t in data_config.repack_transforms.inputs:
        if hasattr(t, "structure"):
            pairs += _flatten(t.structure)
    root = lerobot_root(repo_id or "", dataset)
    info, tasks = {}, []
    if root:
        info = json.loads((root / "meta" / "info.json").read_text())
        for fn in ("tasks.jsonl",):
            f = root / "meta" / fn
            if f.is_file():
                tasks = [json.loads(x).get("task", "") for x in f.read_text().splitlines() if x.strip()]
    feats = info.get("features", {})
    ds_keys = set(feats)
    state_src = next((d for p, d in pairs if p[-1] in ("state", "observation/state") or d == "observation.state"), None)
    action_src = next((d for p, d in pairs if p[-1] in ("actions", "action")), None)
    if not state_src and "observation.state" in feats:
        state_src = "observation.state"
    if not action_src:
        action_src = next((k for k in data_config.action_sequence_keys if k in feats), "action" if "action" in feats else None)
    state_key = next(("::".join(p) for p, d in pairs if d == state_src), "state" if pairs else "observation/state")
    images = []
    for p, d in pairs:
        f = feats.get(d, {})
        if f.get("dtype") in ("video", "image") or "image" in d:
            shp = f.get("shape") or []
            hw = [int(shp[0]), int(shp[1])] if len(shp) == 3 and shp[-1] in (1, 3) else ([int(shp[1]), int(shp[2])] if len(shp) == 3 else None)
            images.append({"policy_key": "::".join(p), "dataset_key": d, "hw": hw})
    if not pairs and feats:           # no repack transform: the policy reads dataset keys directly
        images = [{"policy_key": k, "dataset_key": k, "hw": None} for k, f in feats.items() if f.get("dtype") in ("video", "image")]
    tnames = [type(t).__name__ for t in data_config.data_transforms.inputs]
    onames = [type(t).__name__ for t in data_config.data_transforms.outputs]
    out = {"config": getattr(cfg, "name", config), "repo_id": repo_id, "dataset": str(root) if root else None,
           "dataset_keys": sorted(ds_keys), "repack": [["::".join(p), d] for p, d in pairs],
           "state": {"dataset_key": state_src, "policy_key": state_key, "names": _names(feats.get(state_src)),
                     "dim": (feats.get(state_src, {}).get("shape") or [None])[0]},
           "action": {"dataset_key": action_src, "names": _names(feats.get(action_src)),
                      "dim": (feats.get(action_src, {}).get("shape") or [None])[0]},
           "images": images, "fps": info.get("fps"), "tasks": tasks[:20], "robot_type": info.get("robot_type"),
           "action_horizon": int(cfg.model.action_horizon), "model_action_dim": int(cfg.model.action_dim),
           "data_inputs": tnames, "data_outputs": onames,
           "delta_actions": "DeltaActions" in tnames, "prompt_from_task": bool(getattr(data_config, "prompt_from_task", False))}
    try:     # joint order in the fork's own code / dataset files, for when meta/info.json has no usable names
        out["name_lists"] = joint_name_sources(cfg, data_config, root)
    except Exception as e:  # noqa: BLE001
        out["name_lists"], out["name_lists_error"] = [], f"{type(e).__name__}: {e}"
    if checkpoint:
        ckpt = pathlib.Path(checkpoint).expanduser()
        ns = sorted((ckpt / "assets").glob("**/norm_stats.json")) if (ckpt / "assets").is_dir() else []
        if ns:
            d = json.loads(ns[0].read_text())
            d = d.get("norm_stats", d)
            out["norm_dims"] = {k: len(v.get("mean", [])) for k, v in d.items()}
    return out


def _eval_names(node, env):
    """A list of strings from an AST expression, or None: literals, names of earlier module-level lists, A + B,
    [*A, *B], and [f"x_{i}" for i in range(n)] / ["x_%d" % i ...] / ["x_{}".format(i) ...]."""
    import ast
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.List, ast.Tuple)):
        out = []
        for e in node.elts:
            v = _eval_names(e.value if isinstance(e, ast.Starred) else e, env)
            if v is None:
                return None
            out += v
        return out
    if isinstance(node, ast.Name):
        return list(env[node.id]) if node.id in env else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = _eval_names(node.left, env), _eval_names(node.right, env)
        return a + b if a is not None and b is not None else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("list", "tuple") and node.args:
        return _eval_names(node.args[0], env)
    if isinstance(node, ast.ListComp) and node.generators:
        import itertools
        names, ranges = [], []
        for g in node.generators:          # nested `for` clauses over range(...), outer first
            it = g.iter
            if not (isinstance(g.target, ast.Name) and isinstance(it, ast.Call) and isinstance(it.func, ast.Name)
                    and it.func.id == "range" and not g.ifs):
                return None
            try:
                ranges.append(range(*[ast.literal_eval(a) for a in it.args]))
            except Exception:  # noqa: BLE001
                return None
            names.append(g.target.id)
        code = compile(ast.Expression(node.elt), "<names>", "eval")
        try:
            vals = [eval(code, {"__builtins__": {"str": str}}, dict(zip(names, combo)))  # noqa: S307
                    for combo in itertools.product(*ranges)]
        except Exception:  # noqa: BLE001
            return None
        return vals if all(isinstance(v, str) for v in vals) else None
    return None


def name_lists_in(path):
    """[(where, [names])]: module-level (and class / function level) lists of >= 4 strings in a Python file."""
    import ast
    try:
        tree = ast.parse(pathlib.Path(path).read_text("utf-8"))
    except Exception:  # noqa: BLE001
        return []
    env, out = {}, []
    for node in ast.walk(tree):
        targets, value = [], None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        v = _eval_names(value, env)
        if not v or len(v) < 4:
            continue
        for tg in targets:
            name = tg.id if isinstance(tg, ast.Name) else ast.unparse(tg)
            env[name] = v
            out.append((f"{pathlib.Path(path).name}:{node.lineno} {name}", v))
    return out


def joint_name_sources(cfg, data_config, root):
    """Where a fork may keep its joint order: the source files of the config and its transforms (policy Inputs /
    Outputs, data config factory) and the dataset's meta/*.json. Returns [{"source", "names"}]."""
    import inspect
    files = []
    objs = [cfg, cfg.data, *data_config.repack_transforms.inputs, *data_config.data_transforms.inputs,
            *data_config.data_transforms.outputs, *data_config.model_transforms.inputs]
    for o in objs:
        for c in (type(o), o):
            try:
                f = inspect.getsourcefile(c)
            except TypeError:
                f = None
            if f and f not in files and "site-packages" not in f:
                files.append(f)
    out = []
    for f in files:
        for where, names in name_lists_in(f):
            out.append({"source": where, "names": names})
    if root:
        for f in sorted((root / "meta").glob("*.json")):
            try:
                d = json.loads(f.read_text())
            except Exception:  # noqa: BLE001
                continue
            stack = [(f.name, d)]
            while stack:
                where, x = stack.pop()
                if isinstance(x, dict):
                    stack += [(f"{where}.{k}", v) for k, v in x.items()]
                elif isinstance(x, list) and len(x) >= 4 and all(isinstance(e, str) for e in x):
                    out.append({"source": where, "names": x})
    return out


def find_checkpoints(roots, max_depth=5):
    """Checkpoint step folders (params/ or model.safetensors) under roots, newest first (for a remote machine)."""
    out = []
    for r in roots:
        root = pathlib.Path(r).expanduser()
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            d = pathlib.Path(dirpath)
            if len(d.relative_to(root).parts) > max_depth:
                dirnames[:] = []
                continue
            if "params" in dirnames or "model.safetensors" in filenames:
                dirnames[:] = []
                ns = sorted((d / "assets").glob("**/norm_stats.json")) if (d / "assets").is_dir() else []
                dims = {}
                if ns:
                    try:
                        j = json.loads(ns[0].read_text())
                        dims = {k: len(v.get("mean", [])) for k, v in j.get("norm_stats", j).items()}
                    except (ValueError, AttributeError):
                        pass
                out.append({"path": str(d.resolve()), "step": d.name, "exp": d.parent.name, "config_guess": d.parent.parent.name,
                            "mtime": d.stat().st_mtime, "format": "pytorch" if "model.safetensors" in filenames else "jax",
                            "asset_ids": [str(f.parent.relative_to(d / "assets")) for f in ns], "norm_dims": dims})
    out.sort(key=lambda c: -c["mtime"])
    return {"checkpoints": out[:200], "host_python": sys.executable}


if __name__ == "__main__":
    # python openpi_load.py                          -> registered configs (the GUI's "목록" button)
    # python openpi_load.py describe CONFIG [CKPT] [DATASET]  -> the training layout (the GUI's "학습 설정에서 읽기")
    if len(sys.argv) > 1 and sys.argv[1] == "ckpts":     # python openpi_load.py ckpts ROOT...  (no openpi import)
        print("JSON " + json.dumps(find_checkpoints(sys.argv[2:] or ["checkpoints"]), ensure_ascii=False))
        sys.exit(0)
    if len(sys.argv) > 2 and sys.argv[1] == "describe":
        a = sys.argv[2:] + ["", ""]
        print("JSON " + json.dumps(describe(a[0], a[1], a[2]), ensure_ascii=False, default=str))
    else:
        print("JSON " + json.dumps(list_configs(), ensure_ascii=False))
