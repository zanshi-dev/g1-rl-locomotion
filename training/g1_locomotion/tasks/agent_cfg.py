"""Serializable runner presets using the RSL-RL 3.0.1 config keys."""

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from g1_locomotion.algos.estimator_actor_critic import ACTOR_DIMS


def _policy_config():
    return {
        "class_name": "EstimatorActorCritic", "actor_hidden_dims": list(ACTOR_DIMS),
        "critic_hidden_dims": [512, 256, 128], "activation": "elu", "init_noise_std": 1.0,
        "noise_std_type": "log", "actor_obs_normalization": False, "critic_obs_normalization": True,
    }


def _algorithm_config():
    return {
        "class_name": "EstimatorPPO", "lambda_v": 1.0, "num_learning_epochs": 5, "num_mini_batches": 4,
        "clip_param": 0.2, "gamma": 0.99, "lam": 0.95, "value_loss_coef": 1.0, "entropy_coef": 0.005,
        "learning_rate": 1e-3, "max_grad_norm": 1.0, "use_clipped_value_loss": True,
        "schedule": "adaptive", "desired_kl": 0.01, "rnd_cfg": None,
    }


@dataclass
class FullAgentCfg:
    seed: int = 42
    num_steps_per_env: int = 24
    max_iterations: int = 3000
    save_interval: int = 100
    logger: str = "tensorboard"
    obs_groups: dict = field(default_factory=lambda: {"policy": ["policy"], "critic": ["critic"]})
    policy: dict = field(default_factory=_policy_config)
    algorithm: dict = field(default_factory=_algorithm_config)

    def to_dict(self):
        return asdict(self)


@dataclass
class NoEstimatorAgentCfg(FullAgentCfg):
    def __post_init__(self):
        self.policy["class_name"] = "ActorCritic"
        self.algorithm["class_name"] = "PPO"
        self.algorithm.pop("lambda_v")


@dataclass
class SymmetricAgentCfg(NoEstimatorAgentCfg):
    def __post_init__(self):
        super().__post_init__()
        # 以 NoEstimator 为对照，只切换 Critic 的输入。
        self.obs_groups["critic"] = ["policy"]


@dataclass
class FlatDebugAgentCfg(FullAgentCfg):
    max_iterations: int = 20
    save_interval: int = 10


@dataclass
class RoughBaselineV2RunnerCfg(FullAgentCfg):
    max_iterations: int = 3500

    def __post_init__(self):
        self.algorithm["symmetry_cfg"] = {
            "use_data_augmentation": True, "use_mirror_loss": True, "mirror_loss_coeff": 0.5,
        }


def default_amp_motion_dir():
    override = os.environ.get("G1_AMP_MOTION_DIR")
    if override:
        return str(Path(override).expanduser())
    return str(Path(__file__).resolve().parents[3] / "logs/motion/lafan1_gmr/50hz_v2")


@dataclass
class RoughAmpFullV2RunnerCfg(RoughBaselineV2RunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.algorithm["class_name"] = "EstimatorAmpPPO"
        self.algorithm["amp_cfg"] = {
            "motion_dir": default_amp_motion_dir(),
            "style_weight": 2.5,
            "gp_weight": 20.0,
            "disc_lr": 3e-5,
            "disc_hidden_dims": (512, 256),
            "disc_updates": 1,
            "disc_batch_size": 512,
            "disc_input_noise_std": 0.20,
            "replay_capacity": 200_000,
            "step_dt": 0.02,
            "use_amp_symmetry": True,
            "disc_max_grad_norm": 5.0,
        }


@dataclass
class RoughAmpNoSymV2RunnerCfg(RoughAmpFullV2RunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.algorithm["symmetry_cfg"] = None
        self.algorithm["amp_cfg"]["use_amp_symmetry"] = False


@dataclass
class RoughAmpDebugV2RunnerCfg(RoughAmpFullV2RunnerCfg):
    max_iterations: int = 20

    def __post_init__(self):
        super().__post_init__()
        self.algorithm["amp_cfg"].update(disc_batch_size=64, replay_capacity=4096)


@dataclass
class RoughAmpH4RunnerCfg(RoughAmpFullV2RunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.algorithm["amp_cfg"]["style_weight"] = 1.5
