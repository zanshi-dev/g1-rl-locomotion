"""Estimator PPO with an optional AMP reward and discriminator update."""

import math

import torch

from g1_locomotion.contracts import AMP_STATE_DIM
from g1_locomotion.mdp.symmetry_g1 import mirror_amp_state_77

from .amp_discriminator import AMPDiscriminator, AMPReplayBuffer
from .amp_motion_loader import AMPMotionLoader
from .estimator_ppo import EstimatorPPO

_DISC_METRICS = ("amp_disc_loss", "amp_gp_loss", "amp_expert_acc", "amp_policy_acc")


class EstimatorAmpPPO(EstimatorPPO):
    def __init__(self, policy, amp_cfg: dict | None = None, **kwargs):
        super().__init__(policy, **kwargs)
        self.amp_enabled = amp_cfg is not None
        if not self.amp_enabled:
            return
        self.style_weight = float(amp_cfg.get("style_weight", 1.5))
        self.gp_weight = float(amp_cfg.get("gp_weight", 10.0))
        self.step_dt = float(amp_cfg.get("step_dt", 0.02))
        self.disc_max_grad_norm = float(amp_cfg.get("disc_max_grad_norm", 5.0))
        disc_lr = float(amp_cfg.get("disc_lr", 1e-4))
        self.disc_updates = amp_cfg.get("disc_updates", 2)
        self.disc_batch_size = amp_cfg.get("disc_batch_size", 2048)
        self.disc_input_noise_std = float(amp_cfg.get("disc_input_noise_std", 0.0))
        if not math.isfinite(self.disc_input_noise_std) or self.disc_input_noise_std < 0.0:
            raise ValueError("disc_input_noise_std must be finite and nonnegative")
        if (not all(math.isfinite(x) and x >= 0.0 for x in (self.style_weight, self.gp_weight))
                or not all(math.isfinite(x) and x > 0.0 for x in (disc_lr, self.step_dt, self.disc_max_grad_norm))
                or not isinstance(self.disc_batch_size, int) or self.disc_batch_size <= 0
                or not isinstance(self.disc_updates, int) or self.disc_updates < 0):
            raise ValueError("Invalid AMP reward or discriminator configuration")
        self.use_amp_symmetry = amp_cfg.get("use_amp_symmetry", True)

        self.amp_loader = AMPMotionLoader(amp_cfg["motion_dir"], self.device, use_symmetry=self.use_amp_symmetry)
        self.amp_discriminator = AMPDiscriminator(hidden_dims=tuple(amp_cfg.get("disc_hidden_dims", (512, 256))))
        self.amp_discriminator.to(self.device)
        self.amp_discriminator.sync_statistics = self.is_multi_gpu
        # 均匀取专家池中的确定性样本，首个 rollout 前已获得归一化统计。
        count = self.amp_loader.num_transitions
        warmup_count = min(count, 16_384)
        warmup = torch.arange(warmup_count, device=self.device) * count // warmup_count
        pairs = torch.cat((self.amp_loader.states[warmup], self.amp_loader.next_states[warmup]), dim=-1)
        self.amp_discriminator.rms.initialize_from_batch(pairs)
        self.amp_replay = AMPReplayBuffer(capacity=amp_cfg.get("replay_capacity", 200_000), device=self.device)
        self.amp_optimizer = torch.optim.Adam(self.amp_discriminator.param_groups(), lr=disc_lr)
        self._last_amp_obs = None
        self._amp_style_stats = torch.zeros(2, dtype=torch.float64, device=self.device)

    @staticmethod
    def _amp_obs(obs):
        amp = obs.get("amp")
        if amp is None or amp.shape != (obs["policy"].shape[0], AMP_STATE_DIM):
            raise ValueError(f"Expected amp [num_envs, {AMP_STATE_DIM}]")
        return amp

    def act(self, obs):
        if self.amp_enabled:
            self._last_amp_obs = self._amp_obs(obs).detach().clone()
        return super().act(obs)

    def process_env_step(self, obs, rewards, dones, infos):
        if self.amp_enabled:
            next_state = self._amp_obs(obs)
            state = self._last_amp_obs
            if state is None or state.shape != next_state.shape:
                raise RuntimeError("AMP process_env_step requires a matching preceding act()")
            valid = ~dones.reshape(-1).bool()
            # reset 后的观测属于新回合，终止帧既不领风格奖励也不作为判别器样本。
            s, s_next = state[valid], next_state[valid].detach()
            if len(s):
                scaled, raw = self.amp_discriminator.predict_style_reward(s, s_next, self.style_weight, self.step_dt)
                rewards = rewards.clone()
                rewards[valid] += scaled.reshape_as(rewards[valid])
                self.amp_replay.insert(s, s_next)
                self._amp_style_stats[0] += raw.sum(dtype=torch.float64)
                self._amp_style_stats[1] += raw.numel()
            self._last_amp_obs = None
        super().process_env_step(obs, rewards, dones, infos)

    @torch.no_grad()
    def broadcast_parameters(self):
        super().broadcast_parameters()
        if self.amp_enabled:
            for tensor in self.amp_discriminator.state_dict().values():
                torch.distributed.broadcast(tensor, src=0)

    def _update_discriminator(self):
        policy, policy_next = self.amp_replay.sample(self.disc_batch_size)
        if self.use_amp_symmetry:
            policy = torch.cat((policy, mirror_amp_state_77(policy)))
            policy_next = torch.cat((policy_next, mirror_amp_state_77(policy_next)))
        expert, expert_next = self.amp_loader.sample(len(policy))
        loss, metrics = self.amp_discriminator.compute_loss(
            policy, policy_next, expert, expert_next, self.gp_weight, input_noise_std=self.disc_input_noise_std,
        )
        self.amp_optimizer.zero_grad()
        loss.backward()
        if self.is_multi_gpu:
            # 判别器用独立优化器。先同步梯度，再在所有 rank 上执行相同裁剪和更新。
            gradients = [param.grad for param in self.amp_discriminator.parameters() if param.grad is not None]
            flat = torch.cat([gradient.flatten() for gradient in gradients])
            torch.distributed.all_reduce(flat)
            flat /= self.gpu_world_size
            for gradient, value in zip(gradients, flat.split([g.numel() for g in gradients]), strict=True):
                gradient.copy_(value.view_as(gradient))
        torch.nn.utils.clip_grad_norm_(self.amp_discriminator.parameters(), self.disc_max_grad_norm)
        self.amp_optimizer.step()
        return torch.stack([metrics[name] for name in _DISC_METRICS])

    def update(self):
        metrics = super().update()
        if not self.amp_enabled:
            return metrics
        summary = torch.cat((self._amp_style_stats, self._amp_style_stats.new_tensor([self.amp_replay.size > 0])))
        if self.is_multi_gpu:
            torch.distributed.all_reduce(summary)
        raw_sum, raw_count, ready = summary.tolist()
        self._amp_style_stats.zero_()

        totals = torch.zeros(len(_DISC_METRICS), device=self.device)
        # 所有 rank 都有有效转移后才启动同步判别器更新，避免某个 rank 空池导致集体通信挂起。
        if ready == (self.gpu_world_size if self.is_multi_gpu else 1) and self.disc_updates:
            for _ in range(self.disc_updates):
                totals += self._update_discriminator()
            totals /= self.disc_updates
            if self.is_multi_gpu:
                torch.distributed.all_reduce(totals)
                totals /= self.gpu_world_size
        metrics.update(zip(_DISC_METRICS, totals.tolist(), strict=True))
        metrics["amp_style_reward"] = raw_sum / raw_count if raw_count else 0.0
        return metrics

    def amp_state_dict(self):
        if not self.amp_enabled:
            return None
        return {
            "discriminator": self.amp_discriminator.state_dict(), "optimizer": self.amp_optimizer.state_dict(),
            "replay": self.amp_replay.state_dict(), "rollout_style_stats": self._amp_style_stats.clone(),
            "last_amp_obs": None if self._last_amp_obs is None else self._last_amp_obs.clone(),
        }

    def load_amp_state_dict(self, state, load_optimizer=True):
        if not self.amp_enabled:
            return
        self.amp_discriminator.load_state_dict(state["discriminator"])
        if load_optimizer:
            self.amp_optimizer.load_state_dict(state["optimizer"])
        self.amp_replay.load_state_dict(state["replay"])
        self._amp_style_stats.copy_(state["rollout_style_stats"])
        last = state["last_amp_obs"]
        self._last_amp_obs = None if last is None else last.to(device=self.device)
