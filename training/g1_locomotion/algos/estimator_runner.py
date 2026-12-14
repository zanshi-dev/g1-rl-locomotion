"""Construct custom classes via the RSL-RL 3.0.1 runner hook."""

from copy import deepcopy

from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic, resolve_rnd_config
from rsl_rl.runners import OnPolicyRunner

from g1_locomotion.contracts import AMP_STATE_DIM, CRITIC_DIM, CRITIC_DIM_V2, ESTIMATOR_GT_DIM, JOINT_DIM, POLICY_DIM
from .estimator_actor_critic import EstimatorActorCritic
from .estimator_amp_ppo import EstimatorAmpPPO
from .estimator_ppo import EstimatorPPO


class EstimatorRunner(OnPolicyRunner):
    def _construct_algorithm(self, obs):
        groups = self.cfg["obs_groups"]
        if groups["policy"] != ["policy"] or groups["critic"] not in (["critic"], ["policy"]):
            raise ValueError("Expected actor policy observations and a single policy or critic group for value estimation")
        if self.env.num_actions != JOINT_DIM:
            raise ValueError(f"Expected {JOINT_DIM} actions")
        policy_cfg = deepcopy(self.policy_cfg)
        algorithm_cfg = resolve_rnd_config(deepcopy(self.alg_cfg), obs, groups, self.env)
        policy_name = policy_cfg.pop("class_name")
        algorithm_name = algorithm_cfg.pop("class_name")
        policy_type = {"ActorCritic": ActorCritic, "EstimatorActorCritic": EstimatorActorCritic}[policy_name]
        algorithm_type = {"PPO": PPO, "EstimatorPPO": EstimatorPPO, "EstimatorAmpPPO": EstimatorAmpPPO}[algorithm_name]
        if (policy_type is EstimatorActorCritic) != issubclass(algorithm_type, EstimatorPPO):
            raise ValueError("EstimatorActorCritic requires EstimatorPPO or EstimatorAmpPPO, and vice versa")
        critic_group = groups["critic"][0]
        dims = {"policy": (POLICY_DIM,)}
        if critic_group == "critic":
            dims["critic"] = (CRITIC_DIM, CRITIC_DIM_V2)
        if policy_type is EstimatorActorCritic:
            if critic_group != "critic":
                raise ValueError("EstimatorActorCritic requires the privileged critic group")
            dims["estimator_gt"] = (ESTIMATOR_GT_DIM,)
        for group, widths in dims.items():
            value = obs.get(group)
            if value is None or value.ndim != 2 or value.shape[-1] not in widths:
                raise ValueError(f"Expected {group} [num_envs, width] with width in {widths}")
        if algorithm_type is EstimatorAmpPPO and algorithm_cfg.get("amp_cfg") is not None:
            amp = obs.get("amp")
            if amp is None or amp.shape != (self.env.num_envs, AMP_STATE_DIM):
                raise ValueError(f"Expected amp [num_envs, {AMP_STATE_DIM}]")
        policy = policy_type(obs, groups, self.env.num_actions, **policy_cfg)
        alg = algorithm_type(policy, device=self.device, multi_gpu_cfg=self.multi_gpu_cfg, **algorithm_cfg)
        alg.init_storage("rl", self.env.num_envs, self.num_steps_per_env, obs, [self.env.num_actions])
        self.export_config = {"policy_class": policy_name, "policy_kwargs": policy_cfg,
                              "critic_dim": obs[critic_group].shape[-1], "obs_groups": deepcopy(groups)}
        return alg

    def save(self, path, infos=None):
        # 纯 CPU 导出所需网络元数据随 checkpoint 保存，不依赖 Isaac 环境配置。
        metadata = dict(infos or {})
        metadata["g1_export"] = self.export_config
        if hasattr(self.alg, "amp_state_dict"):
            state = self.alg.amp_state_dict()
            if state is not None:
                metadata["amp_state_dict"] = state
        super().save(path, infos=metadata)
        observer = getattr(self, "checkpoint_observer", None)
        if observer is not None:
            observer(path)

    def load(self, path, load_optimizer=True, map_location=None):
        infos = super().load(path, load_optimizer=load_optimizer, map_location=map_location)
        amp_state = (infos or {}).get("amp_state_dict")
        if amp_state is not None and hasattr(self.alg, "load_amp_state_dict"):
            self.alg.load_amp_state_dict(amp_state, load_optimizer=load_optimizer)
        return infos
