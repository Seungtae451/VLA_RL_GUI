"""Load the person's openpi code + checkpoint the same way Seungtae451/pi0.5_analyzer does.

Runs inside the person's openpi virtualenv (<openpi>/.venv/bin/python, cwd = openpi folder), so their own (e.g. the
60-D wuji) configs, transforms and model code are used. Nothing here imports openpi at module level.

  load_train_config("pi05_my_robot")             openpi's registered config (training.config.get_config)
  load_train_config("path/to/file.py:VAR")       a TrainConfig defined in a file (default variable CONFIG)
  resolve_norm_stats(cfg, data_config, ckpt)     norm stats in the order openpi itself would find them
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


def resolve_norm_stats(cfg, data_config, ckpt: pathlib.Path):
    """1. <ckpt>/assets/<asset_id>/norm_stats.json (what serve_policy uses)  2. the only norm_stats.json under
    <ckpt>/assets/ (asset_id in the config differs)  3. the config's own assets (openpi/assets/<config>/<asset_id>)."""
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
    raise SystemExit("NORMSTATS: norm stats 를 찾지 못했습니다. 찾아본 곳: " + " , ".join(tried) +
                     " . 학습한 PC 의 체크포인트 assets/ 폴더를 같이 복사했는지 확인하세요.")


TOKENIZER_URL = "gs://big_vision/paligemma_tokenizer.model"


def find_tokenizer(extra_roots=()) -> pathlib.Path | None:
    """paligemma_tokenizer.model: openpi's cache, folders near the checkpoint, the pi0.5_analyzer copy next to us."""
    roots = [os.environ.get("OPENPI_DATA_HOME", ""), "~/.cache/openpi", *extra_roots,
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
                  default_prompt: str | None = None):
    """(policy, train_config, facts) built like serve_policy / pi0.5_analyzer's open-loop test."""
    from openpi.policies import policy_config

    ckpt = pathlib.Path(checkpoint).expanduser().resolve()
    if ckpt.name == "params" and not (ckpt / "params").exists():
        ckpt = ckpt.parent
    if not online:
        install_offline_guard(tokenizer, [str(ckpt), str(ckpt.parent), str(ckpt.parent.parent), str(pathlib.Path.cwd())])
    cfg = load_train_config(config)
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    norm_stats, ns_source = resolve_norm_stats(cfg, data_config, ckpt)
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


if __name__ == "__main__":       # `python openpi_load.py configs` -> JSON line (the GUI's "목록" button)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    print("JSON " + json.dumps(list_configs(), ensure_ascii=False))
