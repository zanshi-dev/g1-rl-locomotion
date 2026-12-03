"""Construct custom classes via the RSL-RL 3.0.1 runner hook."""

from copy import deepcopy

from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic, resolve_rnd_config
from rsl_rl.runners import OnPolicyRunner

from g1_locomotion.contracts import CRITIC_DIM, ESTIMATOR_GT_DIM, JOINT_DIM, POLICY_DIM
from .estimator_actor_critic import EstimatorActorCritic
from .estimator_ppo import EstimatorPPO


class EstimatorRunner(OnPolicyRunner):
    def _construct_algorithm(self, obs):
        groups = self.cfg["obs_groups"]
        if groups["policy"] != ["policy"] or groups["critic"] != ["critic"]:
            raise ValueError("Actor and critic groups must be isolated")
        dims = {"policy": POLICY_DIM, "critic": CRITIC_DIM, "estimator_gt": ESTIMATOR_GT_DIM}
        for group, width in dims.items():
            if obs[group].ndim != 2 or obs[group].shape[-1] != width:
                raise ValueError(f"Expected {group} [num_envs,{width}], got {obs[group].shape}")
        if self.env.num_actions != JOINT_DIM:
            raise ValueError(f"Expected {JOINT_DIM} actions")
        policy_cfg = deepcopy(self.policy_cfg)
        algorithm_cfg = resolve_rnd_config(deepcopy(self.alg_cfg), obs, groups, self.env)
        policy_name = policy_cfg.pop("class_name")
        algorithm_name = algorithm_cfg.pop("class_name")
        policy_type = {"ActorCritic": ActorCritic, "EstimatorActorCritic": EstimatorActorCritic}[policy_name]
        algorithm_type = {"PPO": PPO, "EstimatorPPO": EstimatorPPO}[algorithm_name]
        if (policy_type is EstimatorActorCritic) != (algorithm_type is EstimatorPPO):
            raise ValueError("EstimatorActorCritic and EstimatorPPO must be enabled together")
        if algorithm_cfg["symmetry_cfg"] is not None:
            # 镜像损失只读取 policy，不对 critic 特权输入或监督目标做增广。
            algorithm_cfg["symmetry_cfg"] = {
                **algorithm_cfg["symmetry_cfg"],
                "data_augmentation_func": None,
                "use_data_augmentation": False,
            }
        policy = policy_type(obs, groups, self.env.num_actions, **policy_cfg)
        alg = algorithm_type(policy, device=self.device, multi_gpu_cfg=self.multi_gpu_cfg, **algorithm_cfg)
        alg.init_storage("rl", self.env.num_envs, self.num_steps_per_env, obs, [self.env.num_actions])
        self.export_config = {"policy_class": policy_name, "policy_kwargs": policy_cfg,
                              "critic_dim": int(obs["critic"].shape[-1])}
        return alg

    def save(self, path, infos=None):
        # 纯 CPU 导出所需网络元数据随 checkpoint 保存，不依赖 Isaac 环境配置。
        metadata = dict(infos or {})
        metadata["g1_export"] = self.export_config
        super().save(path, infos=metadata)
