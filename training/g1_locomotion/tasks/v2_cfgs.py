"""Stage A BaselineV2 with explicit motor dynamics and symmetric estimator PPO."""

from isaaclab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from g1_locomotion.assets.g1_explicit import G1_EXPLICIT_V2_CFG
from g1_locomotion.contracts import COMMAND_MAX_V2
from g1_locomotion.mdp import curriculums, events, observations
from g1_locomotion.mdp.observations import CriticCfg, EstimatorGtCfg, PolicyCfg

from .rough_env_cfg import CommandsCfg, CurriculumCfg, EventsCfg, LocomotionV2SceneCfg, RewardsCfg, RoughEnvCfg


@configclass
class CriticV2Cfg(CriticCfg):
    domain_randomization = ObservationTermCfg(func=observations.dr_parameters_v2)


@configclass
class ObservationsV2Cfg:
    policy: PolicyCfg = PolicyCfg()
    critic: CriticV2Cfg = CriticV2Cfg()
    estimator_gt: EstimatorGtCfg = EstimatorGtCfg()


@configclass
class EventsV2Cfg(EventsCfg):
    randomize_armature = EventTermCfg(
        func=events.randomize_armature, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.85, 1.35)},
    )


@configclass
class CurriculumsV2Cfg(CurriculumCfg):
    cmd_level_xy = CurriculumTermCfg(func=curriculums.cmd_level_xy_v2, params={"command_name": "base_velocity"})
    cmd_level_yaw = CurriculumTermCfg(func=curriculums.cmd_level_yaw_v2, params={"command_name": "base_velocity"})


@configclass
class CommandsV2Cfg(CommandsCfg):
    base_velocity = CommandsCfg.base_velocity.replace(
        limit_ranges=curriculums.CurriculumVelocityCommandCfg.Ranges(
            lin_vel_x=COMMAND_MAX_V2[0], lin_vel_y=COMMAND_MAX_V2[1], ang_vel_z=COMMAND_MAX_V2[2],
        ),
    )


@configclass
class RewardsV2Cfg(RewardsCfg):
    track_ang_vel_z = RewardsCfg.track_ang_vel_z.replace(
        weight=1.25, params={**RewardsCfg.track_ang_vel_z.params, "std": 0.70},
    )
    joint_deviation_hip_roll_yaw = RewardsCfg.joint_deviation_hip_roll_yaw.replace(weight=-0.25)
    joint_deviation_waists = RewardsCfg.joint_deviation_waists.replace(weight=-0.25)


@configclass
class RoughBaselineV2EnvCfg(RoughEnvCfg):
    scene: LocomotionV2SceneCfg = LocomotionV2SceneCfg(
        num_envs=4096, env_spacing=2.5, robot=G1_EXPLICIT_V2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
    )
    commands: CommandsV2Cfg = CommandsV2Cfg()
    observations: ObservationsV2Cfg = ObservationsV2Cfg()
    events: EventsV2Cfg = EventsV2Cfg()
    rewards: RewardsV2Cfg = RewardsV2Cfg()
    curriculum: CurriculumsV2Cfg = CurriculumsV2Cfg()
