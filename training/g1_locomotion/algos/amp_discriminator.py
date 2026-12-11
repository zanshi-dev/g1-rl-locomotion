"""AMP transition discriminator, streaming normalization and replay storage."""

import math

import torch
from torch import nn

from g1_locomotion.contracts import AMP_STATE_DIM


class RunningMeanStd(nn.Module):
    def __init__(self, shape=2 * AMP_STATE_DIM):
        super().__init__()
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float64))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def initialize_from_batch(self, x):
        if len(x) == 0:
            raise ValueError("RMS initialization requires a nonempty batch")
        self.mean.zero_()
        self.var.fill_(1.0)
        self.count.zero_()
        self.update(x)

    @torch.no_grad()
    def update(self, x, distributed=False):
        if len(x) == 0:
            return
        values = x.to(self.mean)
        variance, mean = torch.var_mean(values, dim=0, correction=0)
        count = self.count.new_tensor(len(values))
        if distributed:
            moments = torch.cat((count.reshape(1), mean.flatten(), variance.flatten()))
            gathered = [torch.empty_like(moments) for _ in range(torch.distributed.get_world_size())]
            torch.distributed.all_gather(gathered, moments)
            counts, means, variances = torch.stack(gathered).split((1, mean.numel(), variance.numel()), dim=1)
            count = counts.sum()
            pooled_mean = (counts * means).sum(dim=0) / count
            variance = ((counts * (variances + (means - pooled_mean).square())).sum(dim=0) / count).reshape_as(mean)
            mean = pooled_mean.reshape_as(mean)

        # 合并两个批次的 Welford 二阶中心矩，避免用 E[x²] - E[x]² 消减精度。
        total = self.count + count
        delta = mean - self.mean
        m2 = self.var * self.count + variance * count + delta.square() * (self.count * count / total)
        self.mean.add_(delta * (count / total))
        self.var.copy_((m2 / total).clamp_min(0.0))
        self.count.copy_(total)

    def normalize(self, x):
        return ((x - self.mean.to(x)) / (self.var.to(x) + 1e-8).sqrt()).clamp(-10.0, 10.0)


class AMPReplayBuffer:
    def __init__(self, state_dim=AMP_STATE_DIM, capacity=200_000, device="cpu"):
        if state_dim <= 0 or capacity <= 0:
            raise ValueError("replay state_dim and capacity must be positive")
        self.capacity = capacity
        self.states = torch.empty(capacity, state_dim, device=device, dtype=torch.float32)
        self.next_states = torch.empty_like(self.states)
        self.size = 0
        self._cursor = 0

    @torch.no_grad()
    def insert(self, s, s_next):
        if s.numel() == s_next.numel() == 0:
            return
        if s.shape != s_next.shape or s.ndim != 2 or s.shape[1] != self.states.shape[1]:
            raise ValueError(f"replay expects two matching [batch, {self.states.shape[1]}] tensors")
        total = len(s)
        kept = min(total, self.capacity)
        # 超容量时只保留最新样本，但写指针等价于完整插入整批。
        start = (self._cursor + total - kept) % self.capacity
        first = min(kept, self.capacity - start)
        for target, source in ((self.states, s[-kept:]), (self.next_states, s_next[-kept:])):
            target[start:start + first].copy_(source[:first])
            target[:kept - first].copy_(source[first:])
        self._cursor = (self._cursor + total) % self.capacity
        self.size = min(self.size + total, self.capacity)

    def sample(self, batch_size):
        if not self.size or batch_size <= 0:
            raise ValueError("replay sampling requires data and a positive batch size")
        indices = torch.randint(self.size, (batch_size,), device=self.states.device)
        return self.states[indices], self.next_states[indices]

    def state_dict(self):
        return {
            "states": self.states[:self.size].clone(), "next_states": self.next_states[:self.size].clone(),
            "capacity": self.capacity, "cursor": self._cursor,
        }

    @torch.no_grad()
    def load_state_dict(self, state):
        s, s_next = state["states"], state["next_states"]
        cursor = state["cursor"]
        if (state["capacity"] != self.capacity or s.ndim != 2 or s.shape != s_next.shape
                or s.shape[1] != self.states.shape[1] or len(s) > self.capacity
                or not 0 <= cursor < self.capacity or (len(s) < self.capacity and cursor != len(s))):
            raise ValueError("AMP replay checkpoint disagrees with the configured buffer")
        self.states[:len(s)].copy_(s)
        self.next_states[:len(s)].copy_(s_next)
        self.size, self._cursor = len(s), cursor


class AMPDiscriminator(nn.Module):
    def __init__(self, state_dim=AMP_STATE_DIM, hidden_dims=(512, 256)):
        super().__init__()
        if state_dim <= 0 or not hidden_dims or any(width <= 0 for width in hidden_dims):
            raise ValueError("AMP discriminator layer widths must be positive")
        self.rms = RunningMeanStd(2 * state_dim)
        self.sync_statistics = False
        layers = []
        width = 2 * state_dim
        for hidden in hidden_dims:
            layers.extend((nn.Linear(width, hidden), nn.ELU()))
            width = hidden
        self.trunk = nn.Sequential(*layers)
        self.logit = nn.Linear(width, 1)

    def forward(self, normalized):
        return self.logit(self.trunk(normalized)).squeeze(-1)

    def param_groups(self, trunk_weight_decay=1e-4, logit_weight_decay=1e-2):
        weights = [layer.weight for layer in self.trunk if isinstance(layer, nn.Linear)]
        biases = [layer.bias for layer in self.trunk if isinstance(layer, nn.Linear)]
        return [
            {"params": weights, "weight_decay": trunk_weight_decay},
            {"params": [self.logit.weight], "weight_decay": logit_weight_decay},
            {"params": [*biases, self.logit.bias], "weight_decay": 0.0},
        ]

    @torch.no_grad()
    def predict_style_reward(self, s, s_next, style_weight, step_dt):
        logits = self(self.rms.normalize(torch.cat((s, s_next), dim=-1)))
        raw = (1.0 - 0.25 * (logits - 1.0).square()).clamp_min(0.0)
        return style_weight * raw * step_dt, raw

    def compute_loss(self, policy_s, policy_sn, expert_s, expert_sn, gp_weight=10.0, input_noise_std: float = 0.0):
        if not math.isfinite(input_noise_std) or input_noise_std < 0.0:
            raise ValueError("input_noise_std must be finite and nonnegative")
        policy = torch.cat((policy_s, policy_sn), dim=-1).detach()
        expert = torch.cat((expert_s, expert_sn), dim=-1).detach()
        if len(policy) == 0 or policy.shape != expert.shape:
            raise ValueError("AMP loss requires equal nonempty policy and expert batches")
        self.rms.update(torch.cat((expert, policy), dim=0), distributed=self.sync_statistics)
        expert = self.rms.normalize(expert)
        policy = self.rms.normalize(policy)
        if input_noise_std > 0.0:
            # 噪声仅用于训练判别器，归一化统计与风格奖励仍使用原始转移。
            expert = expert + torch.randn_like(expert) * input_noise_std
            policy = policy + torch.randn_like(policy) * input_noise_std
        expert = expert.detach().requires_grad_(True)
        exp_logit, pol_logit = self(expert), self(policy)
        disc_loss = 0.5 * ((exp_logit - 1.0).square().mean() + (pol_logit + 1.0).square().mean())
        # R1 对判别器实际收到的专家输入求导，保留梯度图以更新权重。
        gradient = torch.autograd.grad(exp_logit.sum(), expert, create_graph=True, retain_graph=True,
                                       only_inputs=True)[0]
        gp_loss = 0.5 * gp_weight * gradient.square().sum(dim=-1).mean()
        return disc_loss + gp_loss, {
            "amp_disc_loss": disc_loss.detach(), "amp_gp_loss": gp_loss.detach(),
            "amp_expert_acc": (exp_logit > 0).float().mean(), "amp_policy_acc": (pol_logit < 0).float().mean(),
        }
