"""Where things are. This repository sits next to Real_to_sim:

    <parent>/
      Real_to_sim/      scenes come from Real_to_sim/runs/<job>/output/scene.usdz
      VLA_RL_GUI/       this repository (any folder name works)

`scene.real_to_sim_dir` in the task config is relative to this repository's root, default ../Real_to_sim.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("IRV_DATA") or ROOT / "data")
CACHE = Path(os.environ.get("IRV_CACHE") or ROOT / "cache")
CONFIGS = ROOT / "configs"
SIBLING_NAMES = ("Real_to_sim", "real_to_sim", "Real_to_sim_gui", "RealtoSim")


def resolve(p, base=ROOT):
    """A path from the config: ~ expanded, relative paths taken from `base` (this repository's root)."""
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else (Path(base) / p).resolve()


def real_to_sim_dir(cfg_value=""):
    """The Real_to_sim folder: REAL_TO_SIM_DIR, the config value, then a sibling folder by its usual names."""
    cands = [os.environ.get("REAL_TO_SIM_DIR", ""), cfg_value] + [f"../{n}" for n in SIBLING_NAMES]
    for c in cands:
        if c:
            d = resolve(c)
            if (d / "robots").is_dir() or (d / "runs").is_dir() or (d / "real2sim_gui").is_dir():
                return d
    return None


def list_scenes(r2s):
    """Every usd(z) Real_to_sim delivered: runs/<job>/output/*.usd*, newest first, with the job's title if known."""
    out = []
    if not r2s:
        return out
    runs = Path(r2s) / "runs"
    if runs.is_dir():
        for f in runs.glob("*/output/*.usd*"):
            if f.suffix.lower() not in (".usd", ".usdz", ".usda", ".usdc"):
                continue
            title = f.parent.parent.name
            meta = f.parent.parent / "meta.json"
            if meta.is_file():
                try:
                    import json
                    title = json.loads(meta.read_text("utf-8")).get("title") or title
                except (OSError, ValueError):
                    pass
            out.append({"path": str(f), "rel": os.path.relpath(f, ROOT), "job": f.parent.parent.name, "title": title,
                        "size": f.stat().st_size, "mtime": f.stat().st_mtime})
    out.sort(key=lambda d: -d["mtime"])
    return out


def project_dir(name="default"):
    d = DATA / "projects" / name
    d.mkdir(parents=True, exist_ok=True)
    return d
