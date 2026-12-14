"""Teacher-student training on any vectorised env with this interface (irv_irv_isaac/pick_place_env.py, tests/toy_env.py):

    env.num_envs, env.device, env.act_dim, env.obs_dims = {"teacher": dt, "student": ds, "critic": dc}
    env.reset() -> obs                      obs = {"teacher": [N,dt], "student": [N,ds], "critic": [N,dc]}
    env.step(action [N,A] in [-1,1]) -> obs, reward [N], done [N], info {"success": [N] bool, "parts": {name: [N]}}
    env.demos() -> (teacher_obs [M,dt], action [M,A]) or None     Pi0.5 rollouts recorded by the inference test

Teacher (privileged state: object pose, box bounds, joints)
  1. behaviour cloning on the Pi0.5 demos (the VLA's trajectory),
  2. PPO on the configured reward (its `imitation` term keeps it near the Pi0.5 joint trajectory) plus a BC loss on the
     demos that decays every iteration, so RL can improve on the VLA where the reward says so.
Student (what a real robot has: joints + a noisy object estimate, or camera features)
  1. DAgger: the teacher labels the states the student visits (executed action = teacher with probability beta),
  2. PPO on the same reward, plus a distillation loss to the teacher's action that decays: the teacher keeps teaching
     while RL takes over. The student's critic sees the privileged state (asymmetric actor-critic).
"""
import json
import math
import time
from pathlib import Path

import torch

from .models import ActorCritic
from .ppo import PPO, Buffer, supervised


class Logger:
    def __init__(self, out_dir):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.f = open(self.dir / "metrics.jsonl", "a", encoding="utf-8")

    def __call__(self, **row):
        row["t"] = round(time.time(), 1)
        self.f.write(json.dumps(row) + "\n")
        self.f.flush()
        print(json.dumps(row), flush=True)

    def close(self):
        self.f.close()

    def stop_requested(self):
        return (self.dir / "STOP").exists()


def _save(path, model, kind, env, extra=None):
    torch.save({"kind": kind, "state_dict": model.state_dict(), "obs_dim": model.obs_dim, "act_dim": model.act_dim,
                "critic_dim": model.critic_norm.mean.shape[0], "hidden": getattr(model, "_hidden", None),
                "obs_key": "teacher" if kind == "teacher" else "student", **(extra or {})}, path)


def load_policy(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = ActorCritic(ck["obs_dim"], ck["act_dim"], hidden=ck.get("hidden") or (512, 256, 128), critic_obs_dim=ck["critic_dim"])
    m.load_state_dict(ck["state_dict"])
    m._hidden = ck.get("hidden")
    return m.to(device).eval(), ck


def _rollout(env, model, buf, obs, key, steps, ep, teacher=None, teacher_key="teacher"):
    """Fill the buffer; returns the last obs and episode statistics."""
    succ, rews, parts_sum = [], [], {}
    for _ in range(steps):
        with torch.no_grad():
            a, logp = model.act(obs[key])
            v = model.value(obs["critic"])
            tgt = teacher.mean_action(obs[teacher_key]) if teacher is not None else None
        nobs, r, done, info = env.step(a.clamp(-1, 1))
        buf.add(obs[key], obs["critic"], a, logp, r, done.float(), v, tgt)
        ep["ret"] += r
        for k, x in info.get("parts", {}).items():
            parts_sum[k] = parts_sum.get(k, 0.0) + float(x.mean())
        if done.any():
            idx = done.nonzero().squeeze(-1)
            rews += ep["ret"][idx].tolist()
            succ += info["success"][idx].float().tolist()
            ep["ret"][idx] = 0
        obs = nobs
    with torch.no_grad():
        last_v = model.value(obs["critic"])
    return obs, last_v, rews, succ, {k: v / steps for k, v in parts_sum.items()}


def train_teacher(env, cfg, out_dir, init=None):
    """cfg = task config; rl.teacher and rl.ppo are used. Returns the best checkpoint path."""
    tc, pc = cfg["rl"]["teacher"], cfg["rl"]["ppo"]
    torch.manual_seed(cfg["rl"].get("seed", 0))
    log = Logger(out_dir)
    d = env.obs_dims
    hidden = tuple(tc.get("hidden", (512, 256, 128)))
    model = ActorCritic(d["teacher"], env.act_dim, hidden, pc.get("init_std", 0.3), d["critic"]).to(env.device)
    model._hidden = hidden
    if init:
        model.load_state_dict(torch.load(init, map_location=env.device, weights_only=False)["state_dict"])
    demos = env.demos()
    if demos is not None and tc.get("bc_pretrain_epochs", 0) > 0:
        loss = supervised(model, demos[0], demos[1], epochs=int(tc["bc_pretrain_epochs"]))
        log(stage="teacher_bc", demos=int(demos[0].shape[0]), bc_loss=round(loss, 5))
    elif demos is None:
        log(stage="teacher_bc", demos=0, note="Pi0.5 기록이 없어 BC 없이 강화학습만 합니다")
    ppo = PPO(model, lr=tc.get("lr", 3e-4), **pc)
    steps = int(tc.get("rollout_steps", 32))
    buf = Buffer(steps, env.num_envs, d["teacher"], d["critic"], env.act_dim, env.device)
    obs = env.reset()
    ep = {"ret": torch.zeros(env.num_envs, device=env.device)}
    best, best_path = -1.0, Path(out_dir) / "teacher_best.pt"
    hist_s = []
    for it in range(int(tc.get("iterations", 1000))):
        obs, last_v, rews, succ, parts = _rollout(env, model, buf, obs, "teacher", steps, ep)
        buf.gae(last_v, ppo.gamma, ppo.lam)
        bcw = float(tc.get("bc_weight", 1.0)) * float(tc.get("bc_decay", 0.995)) ** it if demos is not None else 0.0
        st = ppo.update(buf, bc_batch=demos, bc_weight=bcw)
        hist_s = (hist_s + succ)[-200:]
        sr = sum(hist_s) / len(hist_s) if hist_s else 0.0
        log(stage="teacher", it=it, ret=round(sum(rews) / len(rews), 3) if rews else None, success=round(sr, 3),
            bc_w=round(bcw, 4), std=round(float(model.log_std.exp().mean()), 3),
            **{k: round(v, 4) for k, v in st.items()}, parts={k: round(v, 4) for k, v in parts.items()})
        if hist_s and sr >= best and len(hist_s) >= min(20, env.num_envs):
            best = sr
            _save(best_path, model, "teacher", env, {"iteration": it, "success": sr})
        if (it + 1) % 50 == 0:
            _save(Path(out_dir) / "teacher_last.pt", model, "teacher", env, {"iteration": it, "success": sr})
        if log.stop_requested():
            log(stage="teacher", note="중지 요청")
            break
    _save(Path(out_dir) / "teacher_last.pt", model, "teacher", env, {"iteration": it, "success": sr})
    log.close()
    if not best_path.exists():
        best_path = Path(out_dir) / "teacher_last.pt"
    return best_path


def train_student(env, teacher_path, cfg, out_dir):
    sc, pc = cfg["rl"]["student"], cfg["rl"]["ppo"]
    torch.manual_seed(cfg["rl"].get("seed", 0) + 1)
    log = Logger(out_dir)
    teacher, _ = load_policy(teacher_path, env.device)
    d = env.obs_dims
    hidden = tuple(sc.get("hidden", (512, 256, 128)))
    student = ActorCritic(d["student"], env.act_dim, hidden, pc.get("init_std", 0.3), d["critic"]).to(env.device)
    student._hidden = hidden
    # 1. DAgger
    beta, decay = float(sc.get("dagger_beta0", 1.0)), float(sc.get("dagger_beta_decay", 0.99))
    dagger_iters = int(sc.get("dagger_iters", 50))
    data_o, data_a, cap = [], [], int(sc.get("dagger_buffer", 200000))
    obs = env.reset()
    hist = []
    for it in range(dagger_iters):
        succ = []
        for _ in range(int(sc.get("rollout_steps", 32))):
            with torch.no_grad():
                ta = teacher.mean_action(obs["teacher"])
                sa = student.mean_action(obs["student"])
            data_o.append(obs["student"])
            data_a.append(ta)
            use_t = (torch.rand(env.num_envs, 1, device=env.device) < beta).float()
            obs, _, done, info = env.step((use_t * ta + (1 - use_t) * sa).clamp(-1, 1))
            if done.any():
                succ += info["success"][done].float().tolist()
        o, a = torch.cat(data_o)[-cap:], torch.cat(data_a)[-cap:]
        data_o, data_a = [o], [a]
        loss = supervised(student, o, a, epochs=int(sc.get("dagger_epochs", 2)), lr=float(sc.get("lr", 3e-4)) * 3)
        hist = (hist + succ)[-200:]
        log(stage="student_dagger", it=it, beta=round(beta, 3), distill=round(loss, 5),
            success=round(sum(hist) / len(hist), 3) if hist else None, samples=int(o.shape[0]))
        beta *= decay
        if log.stop_requested():
            break
    _save(Path(out_dir) / "student_dagger.pt", student, "student", env)
    # 2. PPO + decaying distillation
    ppo = PPO(student, lr=sc.get("lr", 3e-4), **pc)
    steps = int(sc.get("rollout_steps", 32))
    buf = Buffer(steps, env.num_envs, d["student"], d["critic"], env.act_dim, env.device, extra_dim=env.act_dim)
    obs = env.reset()
    ep = {"ret": torch.zeros(env.num_envs, device=env.device)}
    best, best_path = -1.0, Path(out_dir) / "student_best.pt"
    hist = []
    sr = 0.0
    it = -1
    for it in range(int(sc.get("iterations", 1000))):
        if log.stop_requested():
            break
        obs, last_v, rews, succ, parts = _rollout(env, student, buf, obs, "student", steps, ep, teacher=teacher)
        buf.gae(last_v, ppo.gamma, ppo.lam)
        dw = float(sc.get("distill_weight", 1.0)) * float(sc.get("distill_decay", 0.997)) ** it
        st = ppo.update(buf, distill_weight=dw)
        hist = (hist + succ)[-200:]
        sr = sum(hist) / len(hist) if hist else 0.0
        log(stage="student", it=it, ret=round(sum(rews) / len(rews), 3) if rews else None, success=round(sr, 3),
            distill_w=round(dw, 4), **{k: round(v, 4) for k, v in st.items()}, parts={k: round(v, 4) for k, v in parts.items()})
        if hist and sr >= best and len(hist) >= min(20, env.num_envs):
            best = sr
            _save(best_path, student, "student", env, {"iteration": it, "success": sr, "teacher": str(teacher_path)})
    _save(Path(out_dir) / "student_last.pt", student, "student", env, {"iteration": it, "success": sr, "teacher": str(teacher_path)})
    log.close()
    return best_path if best_path.exists() else Path(out_dir) / "student_last.pt"


def evaluate(env, policy, key, episodes=20):
    obs = env.reset()
    done_n, succ = 0, 0
    guard = 0
    while done_n < episodes and guard < 100000:
        with torch.no_grad():
            a = policy.mean_action(obs[key])
        obs, _, done, info = env.step(a.clamp(-1, 1))
        if done.any():
            done_n += int(done.sum())
            succ += int(info["success"][done].sum())
        guard += 1
    return succ / max(done_n, 1)


def schedule(w0, decay, it):
    return w0 * math.pow(decay, it)
