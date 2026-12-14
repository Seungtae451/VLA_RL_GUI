"""2-D point reaching with the same interface as isaac/pick_place_env.py, so training code runs without Isaac Sim."""
import torch


class ToyReach:
    def __init__(self, n=64, horizon=40, noise=0.03, demos=True, device="cpu"):
        self.num_envs, self.device, self.act_dim = n, device, 2
        self.obs_dims = {"teacher": 4, "student": 4, "critic": 4}
        self.h, self.noise, self._demos = horizon, noise, demos
        self.pos = torch.zeros(n, 2)
        self.goal = torch.zeros(n, 2)
        self.t = torch.zeros(n, dtype=torch.long)

    def _reset(self, idx):
        self.pos[idx] = torch.rand(len(idx), 2) * 2 - 1
        self.goal[idx] = torch.rand(len(idx), 2) * 2 - 1
        self.t[idx] = 0

    def _obs(self):
        rel = self.goal - self.pos
        return {"teacher": torch.cat([self.pos, rel], -1),
                "student": torch.cat([self.pos, rel + torch.randn_like(rel) * self.noise], -1),
                "critic": torch.cat([self.pos, rel], -1)}

    def reset(self):
        self._reset(torch.arange(self.num_envs))
        return self._obs()

    def step(self, a):
        self.pos = (self.pos + a.clamp(-1, 1) * 0.1).clamp(-1.2, 1.2)
        self.t += 1
        d = (self.goal - self.pos).norm(dim=-1)
        succ = d < 0.06
        r = -d + 5.0 * succ.float()
        done = succ | (self.t >= self.h)
        info = {"success": succ.clone(), "parts": {"dist": -d}}
        idx = done.nonzero().squeeze(-1)
        if len(idx):
            self._reset(idx)
        return self._obs(), r, done, info

    def demos(self):
        if not self._demos:
            return None
        pos = torch.rand(4000, 2) * 2 - 1
        rel = torch.rand(4000, 2) * 2 - 1 - pos
        return torch.cat([pos, rel], -1), (rel / 0.1).clamp(-1, 1)
