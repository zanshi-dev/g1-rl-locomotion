"""Environment ablations that share the actor observation and action contracts."""

from isaaclab.utils import configclass

from .rough_env_cfg import RoughEnvCfg


@configclass
class SymmetricEnvCfg(RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.critic = None
        self.observations.estimator_gt = None


@configclass
class NoDREnvCfg(RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.payload = None
        self.events.friction = None
        self.events.reset_gains = None
        self.events.push = None
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)


@configclass
class NoClearanceEnvCfg(RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_clearance = None
        self.scene.left_foot_scan = None
        self.scene.right_foot_scan = None


@configclass
class FlatDebugEnvCfg(NoDREnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None
        self.curriculum.command_levels = None
