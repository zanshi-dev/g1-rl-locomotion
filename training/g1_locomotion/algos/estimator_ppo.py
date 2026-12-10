"""Feedforward RSL-RL 3.0.1 PPO with velocity supervision and optional symmetry."""

import math

import torch
import torch.nn.functional as F
from rsl_rl.algorithms import PPO

from g1_locomotion.mdp.symmetry_g1 import mirror_actions, mirror_obs_td


class EstimatorPPO(PPO):
    def __init__(self, policy, lambda_v=1.0, symmetry_cfg: dict | None = None, **kwargs):
        # 由本类增强估计器的同批监督组，不走上游的 data_augmentation_func 接口。
        super().__init__(policy, **kwargs)
        self.lambda_v = float(lambda_v)
        if self.lambda_v < 0:
            raise ValueError("lambda_v must be nonnegative")
        if policy.is_recurrent or self.rnd is not None:
            raise ValueError("EstimatorPPO supports feedforward PPO without RND")
        if symmetry_cfg is not None:
            augment = symmetry_cfg.get("use_data_augmentation", False)
            mirror_loss = symmetry_cfg.get("use_mirror_loss", False)
            coeff = float(symmetry_cfg.get("mirror_loss_coeff", 1.0))
            if not math.isfinite(coeff) or coeff < 0.0:
                raise ValueError("mirror_loss_coeff must be finite and nonnegative")
            if augment or mirror_loss:
                self.symmetry = dict(use_data_augmentation=augment, use_mirror_loss=mirror_loss,
                                     mirror_loss_coeff=coeff)

    @torch.no_grad()
    def _adapt_learning_rate(self, mean, std, old_mean, old_std):
        if self.schedule != "adaptive" or self.desired_kl is None:
            return
        kl = (torch.log(std / old_std + 1e-5) +
              (old_std.square() + (old_mean - mean).square()) / (2.0 * std.square()) - 0.5).sum(-1).mean()
        if self.is_multi_gpu:
            torch.distributed.all_reduce(kl)
            kl /= self.gpu_world_size
        if self.gpu_global_rank == 0:
            if kl > 2.0 * self.desired_kl:
                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
            elif 0.0 < kl < self.desired_kl / 2.0:
                self.learning_rate = min(1e-2, self.learning_rate * 1.5)
        if self.is_multi_gpu:
            rate = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(rate, src=0)
            self.learning_rate = rate.item()
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate

    def update(self):
        symmetry = self.symmetry
        augment = symmetry is not None and symmetry["use_data_augmentation"]
        totals = torch.zeros(8 if symmetry is not None else 7, device=self.device)
        count = 0
        batches = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for obs, actions, old_values, advantages, returns, old_log_prob, old_mean, old_std, _, _ in batches:
            advantages = advantages.flatten()
            if self.normalize_advantage_per_mini_batch:
                advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

            batch_size = actions.shape[0]
            if augment:
                obs = torch.cat((obs, mirror_obs_td(obs)), dim=0)
                actions = torch.cat((actions, mirror_actions(actions)), dim=0)
                old_values = torch.cat((old_values, old_values), dim=0)
                returns = torch.cat((returns, returns), dim=0)
                advantages = torch.cat((advantages, advantages), dim=0)
                old_log_prob = torch.cat((old_log_prob, old_log_prob), dim=0)

            policy_obs = self.policy.actor_obs_normalizer(self.policy.get_actor_obs(obs))
            velocity = self.policy.update_distribution(policy_obs)
            values = self.policy.evaluate(obs)
            mean, std = self.policy.action_mean, self.policy.action_std
            entropy = self.policy.entropy.mean()
            # 自适应 KL 只对比真实 rollout 的分布，镜像半批没有对应的旧分布。
            self._adapt_learning_rate(mean[:batch_size] if augment else mean,
                                      std[:batch_size] if augment else std, old_mean, old_std)

            ratio = (self.policy.get_actions_log_prob(actions) - old_log_prob.flatten()).exp()
            surrogate = torch.maximum(-advantages * ratio,
                                      -advantages * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)).mean()
            value_error = (values - returns).square()
            if self.use_clipped_value_loss:
                clipped = old_values + (values - old_values).clamp(-self.clip_param, self.clip_param)
                value_error = torch.maximum(value_error, (clipped - returns).square())
            value_loss = value_error.mean()

            # RolloutStorage 把三个组同批打乱，监督目标正是产生当前动作的观测时刻。
            squared = (velocity - obs["estimator_gt"].detach()).square()
            mse_xyz = squared.mean(dim=0)
            vel_mse = mse_xyz.mean()
            loss = surrogate + self.value_loss_coef * value_loss - self.entropy_coef * entropy
            loss = loss + self.lambda_v * vel_mse
            if symmetry is not None:
                mean_mir = mean[batch_size:] if augment else self.policy.act_inference(mirror_obs_td(obs))
                symmetry_loss = F.mse_loss(mean_mir, mirror_actions(mean[:batch_size].detach()))
                if symmetry["use_mirror_loss"]:
                    loss = loss + symmetry["mirror_loss_coeff"] * symmetry_loss

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            totals[:7] += torch.cat((torch.stack((value_loss, surrogate, entropy, vel_mse)), mse_xyz)).detach()
            if symmetry is not None:
                totals[7] += symmetry_loss.detach()
            count += 1

        self.storage.clear()
        if not count:
            raise RuntimeError("PPO produced no minibatches")
        if self.is_multi_gpu:
            torch.distributed.all_reduce(totals)
            count *= self.gpu_world_size
        averaged = (totals / count).tolist()
        value, surrogate, entropy, mse, x, y, z = averaged[:7]
        metrics = {
            "value_function": value, "surrogate": surrogate, "entropy": entropy,
            "estimator_vel_mse": mse, "vel_est_rmse_x": x**0.5,
            "vel_est_rmse_y": y**0.5, "vel_est_rmse_z": z**0.5,
        }
        if symmetry is not None:
            metrics["symmetry"] = averaged[7]
        return metrics
