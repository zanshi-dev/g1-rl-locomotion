"""Gym registration. Environment configuration modules are imported on demand."""

import gymnasium as gym

TASKS = {
    "Full": ("rough_env_cfg:RoughEnvCfg", "FullAgentCfg"),
    "NoEstimator": ("rough_env_cfg:RoughEnvCfg", "NoEstimatorAgentCfg"),
    "Symmetric": ("ablation_cfgs:SymmetricEnvCfg", "SymmetricAgentCfg"),
    "NoDR": ("ablation_cfgs:NoDREnvCfg", "FullAgentCfg"),
    "NoClearance": ("ablation_cfgs:NoClearanceEnvCfg", "FullAgentCfg"),
    "FlatDebug": ("ablation_cfgs:FlatDebugEnvCfg", "FlatDebugAgentCfg"),
    "BaselineV2": ("v2_cfgs:RoughBaselineV2EnvCfg", "RoughBaselineV2RunnerCfg"),
    "AmpFull": ("v2_cfgs:RoughAmpV2EnvCfg", "RoughAmpFullV2RunnerCfg"),
    "AmpNoSym": ("v2_cfgs:RoughAmpV2EnvCfg", "RoughAmpNoSymV2RunnerCfg"),
    "AmpDebug": ("v2_cfgs:RoughAmpDebugV2EnvCfg", "RoughAmpDebugV2RunnerCfg"),
}

for variant, (env_cfg, agent_cfg) in TASKS.items():
    gym.register(
        id=f"G1-Locomotion-Rough-{variant}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"g1_locomotion.tasks.{env_cfg}",
                "rsl_rl_cfg_entry_point": f"g1_locomotion.tasks.agent_cfg:{agent_cfg}"},
    )
