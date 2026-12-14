"""Actor-critic MLPs and a running observation normaliser (plain torch: runs in Isaac Sim's python or on a CPU)."""
import torch
from torch import nn


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        b_mean, b_var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = b_mean - self.mean
        tot = self.count + n
        self.mean += d * n / tot
        self.var = (self.var * self.count + b_var * n + d ** 2 * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-6)).clamp(-self.clip, self.clip)


def mlp(i, hidden, o, act=nn.ELU):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Gaussian policy (tanh-free; actions clipped to [-1, 1] by the env) and a value head on the same input."""

    def __init__(self, obs_dim, act_dim, hidden=(512, 256, 128), init_std=0.3, critic_obs_dim=None):
        super().__init__()
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.norm = RunningNorm(obs_dim)
        self.critic_norm = RunningNorm(critic_obs_dim or obs_dim)
        self.actor = mlp(obs_dim, hidden, act_dim)
        self.critic = mlp(critic_obs_dim or obs_dim, hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(torch.log(torch.tensor(init_std)))))
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def dist(self, obs):
        mu = self.actor(self.norm(obs))
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def act(self, obs, deterministic=False):
        d = self.dist(obs)
        a = d.mean if deterministic else d.sample()
        return a, d.log_prob(a).sum(-1)

    def value(self, critic_obs):
        return self.critic(self.critic_norm(critic_obs)).squeeze(-1)

    def mean_action(self, obs):
        return self.actor(self.norm(obs))
