"""PPO with optional extra supervised losses, the piece both teacher and student training share.

extra losses (each optional, weights set by the caller every iteration):
  bc       mean-action MSE to reference actions (teacher: Pi0.5 demo actions)
  distill  mean-action MSE to the teacher's actions on the states the student visited (student)
"""
import torch


class Buffer:
    def __init__(self, steps, n, obs_dim, critic_dim, act_dim, device, extra_dim=0):
        z = lambda *s: torch.zeros(*s, device=device)  # noqa: E731
        self.obs, self.cobs = z(steps, n, obs_dim), z(steps, n, critic_dim)
        self.act, self.logp, self.rew, self.done, self.val = z(steps, n, act_dim), z(steps, n), z(steps, n), z(steps, n), z(steps, n)
        self.target = z(steps, n, act_dim) if extra_dim else None   # teacher action for distillation
        self.steps, self.i = steps, 0

    def add(self, obs, cobs, act, logp, rew, done, val, target=None):
        i = self.i
        self.obs[i], self.cobs[i], self.act[i], self.logp[i], self.rew[i], self.done[i], self.val[i] = obs, cobs, act, logp, rew, done, val
        if target is not None and self.target is not None:
            self.target[i] = target
        self.i += 1

    def gae(self, last_val, gamma, lam):
        adv = torch.zeros_like(self.rew)
        last = torch.zeros_like(last_val)
        for t in reversed(range(self.steps)):
            nxt = last_val if t == self.steps - 1 else self.val[t + 1]
            nonterm = 1.0 - self.done[t]
            delta = self.rew[t] + gamma * nxt * nonterm - self.val[t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        self.adv, self.ret = adv, adv + self.val
        self.i = 0


class PPO:
    def __init__(self, model, lr=3e-4, clip=0.2, epochs=5, minibatches=4, entropy=0.0, value_coef=1.0, max_grad_norm=1.0,
                 gamma=0.99, lam=0.95, **_):
        self.m = model
        self.opt = torch.optim.Adam(model.parameters(), lr=lr)
        self.clip, self.epochs, self.mb, self.ent, self.vc, self.gn = clip, epochs, minibatches, entropy, value_coef, max_grad_norm
        self.gamma, self.lam = gamma, lam

    def update(self, buf, ppo_weight=1.0, distill_weight=0.0, bc_batch=None, bc_weight=0.0):
        """bc_batch: (obs, act) tensors of demonstrations, sampled alongside each minibatch."""
        T, N = buf.rew.shape
        flat = lambda x: x.reshape(T * N, *x.shape[2:])  # noqa: E731
        obs, cobs, act, logp, adv, ret = map(flat, (buf.obs, buf.cobs, buf.act, buf.logp, buf.adv, buf.ret))
        tgt = flat(buf.target) if buf.target is not None else None
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        self.m.norm.update(obs)
        self.m.critic_norm.update(cobs)
        stats = {"policy": 0.0, "value": 0.0, "distill": 0.0, "bc": 0.0, "kl": 0.0}
        n = 0
        for _ in range(self.epochs):
            perm = torch.randperm(T * N, device=obs.device)
            for idx in perm.chunk(self.mb):
                d = self.m.dist(obs[idx])
                new_logp = d.log_prob(act[idx]).sum(-1)
                ratio = (new_logp - logp[idx]).exp()
                pl = -torch.min(ratio * adv[idx], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[idx]).mean()
                vl = ((self.m.value(cobs[idx]) - ret[idx]) ** 2).mean()
                loss = ppo_weight * (pl + self.vc * vl - self.ent * d.entropy().sum(-1).mean())
                if distill_weight and tgt is not None:
                    dl = ((d.mean - tgt[idx]) ** 2).mean()
                    loss = loss + distill_weight * dl
                    stats["distill"] += dl.item()
                if bc_weight and bc_batch is not None:
                    bo, ba = bc_batch
                    j = torch.randint(0, bo.shape[0], (min(len(idx), bo.shape[0]),), device=bo.device)
                    bl = ((self.m.mean_action(bo[j]) - ba[j]) ** 2).mean()
                    loss = loss + bc_weight * bl
                    stats["bc"] += bl.item()
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.m.parameters(), self.gn)
                self.opt.step()
                stats["policy"] += pl.item()
                stats["value"] += vl.item()
                stats["kl"] += float((logp[idx] - new_logp).mean())
                n += 1
        return {k: v / max(n, 1) for k, v in stats.items()}


def supervised(model, obs, target, epochs=50, lr=1e-3, batch=512):
    """Plain behaviour cloning of the mean action (teacher from Pi0.5 demos, student DAgger steps)."""
    opt = torch.optim.Adam(list(model.actor.parameters()), lr=lr)
    model.norm.update(obs)
    last = 0.0
    for _ in range(epochs):
        perm = torch.randperm(obs.shape[0], device=obs.device)
        tot, k = 0.0, 0
        for idx in perm.split(batch):
            loss = ((model.mean_action(obs[idx]) - target[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            k += 1
        last = tot / max(k, 1)
    return last
