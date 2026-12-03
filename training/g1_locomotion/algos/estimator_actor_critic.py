"""Actor and estimator receive only the deployment observation tensor."""

from copy import deepcopy

import torch
from torch import nn
from torch.distributions import Normal
from rsl_rl.modules import ActorCritic
from rsl_rl.networks import EmpiricalNormalization

from g1_locomotion.contracts import HISTORY, JOINT_DIM, LATEST_DIM, POLICY_DIM, POLICY_TERMS

ACTOR_DIMS = (512, 256, 128)
ESTIMATOR_DIMS = (256, 128)
LATENT_DIM = 16


def _latest_slices():
    offset = 0
    for _, width, _ in POLICY_TERMS:
        yield slice(offset + (HISTORY - 1) * width, offset + HISTORY * width)
        offset += HISTORY * width


LATEST_SLICES = tuple(_latest_slices())


def latest_frames(obs):
    # 每项独立历史，最新帧位于该 term 最后。静态 Slice+Concat 可直接导出 ONNX。
    return torch.cat([obs[..., indices] for indices in LATEST_SLICES], dim=-1)


def _actor_input(obs, velocity, latent):
    # PPO 可经 latent 更新编码器，速度头只从速度监督损失接收梯度。
    return torch.cat((latest_frames(obs), velocity.detach(), latent), dim=-1)


class EstimatorActorCritic(ActorCritic):
    def __init__(
        self, obs, obs_groups, num_actions, actor_hidden_dims=ACTOR_DIMS, activation="elu",
        actor_obs_normalization=False, **kwargs,
    ):
        if obs_groups["policy"] != ["policy"] or obs_groups["critic"] != ["critic"]:
            raise ValueError("Expected isolated policy and critic observation groups")
        if obs["policy"].shape[-1] != POLICY_DIM or num_actions != JOINT_DIM:
            raise ValueError("Expected 480 actor observations and 29 actions")
        # 上游构造器只用样例的 shape 建 MLP。Actor 的实际输入是 115 维特征，
        # 而可选的归一化仍从 480 维原始 Policy 张量统计。
        actor_width = LATEST_DIM + 3 + LATENT_DIM
        feature_shapes = {"policy": obs["policy"][..., :actor_width], "critic": obs["critic"]}
        super().__init__(feature_shapes, obs_groups, num_actions, actor_hidden_dims=list(actor_hidden_dims),
                         activation=activation, actor_obs_normalization=False, **kwargs)
        self.actor_obs_normalization = actor_obs_normalization
        if actor_obs_normalization:
            self.actor_obs_normalizer = EmpiricalNormalization(POLICY_DIM)
        self.encoder = nn.Sequential(nn.Linear(POLICY_DIM, ESTIMATOR_DIMS[0]), nn.ELU(),
                                     nn.Linear(*ESTIMATOR_DIMS), nn.ELU())
        self.vel_head = nn.Linear(ESTIMATOR_DIMS[-1], 3)
        self.latent_head = nn.Linear(ESTIMATOR_DIMS[-1], LATENT_DIM)
        self.latent_norm = nn.LayerNorm(LATENT_DIM)

    def get_actor_obs(self, obs):
        return obs["policy"]

    def actor_and_velocity(self, policy_obs):
        encoded = self.encoder(policy_obs)
        velocity = self.vel_head(encoded)
        latent = self.latent_norm(self.latent_head(encoded))
        return self.actor(_actor_input(policy_obs, velocity, latent)), velocity

    def update_distribution(self, obs):
        mean, velocity = self.actor_and_velocity(obs)
        std = self.std if self.noise_std_type == "scalar" else self.log_std.exp()
        self.distribution = Normal(mean, std.expand_as(mean))
        return velocity

    def act_inference(self, obs):
        policy_obs = self.actor_obs_normalizer(self.get_actor_obs(obs))
        actions, _ = self.actor_and_velocity(policy_obs)
        return actions


class ExportableEstimatorPolicy(nn.Module):
    """Deterministic actor, including its estimator, with a single tensor input."""

    def __init__(self, policy: ActorCritic):
        super().__init__()
        self.normalizer = deepcopy(policy.actor_obs_normalizer)
        self.actor = deepcopy(policy.actor)
        self.with_estimator = isinstance(policy, EstimatorActorCritic)
        if self.with_estimator:
            self.encoder = deepcopy(policy.encoder)
            self.vel_head = deepcopy(policy.vel_head)
            self.latent_head = deepcopy(policy.latent_head)
            self.latent_norm = deepcopy(policy.latent_norm)

    def forward(self, obs):
        policy_obs = self.normalizer(obs)
        if self.with_estimator:
            encoded = self.encoder(policy_obs)
            velocity = self.vel_head(encoded)
            latent = self.latent_norm(self.latent_head(encoded))
            policy_obs = _actor_input(policy_obs, velocity, latent)
        return self.actor(policy_obs)
