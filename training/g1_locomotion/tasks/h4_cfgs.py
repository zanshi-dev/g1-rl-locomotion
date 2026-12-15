"""H4 task selection keeps the H3 task and deployment contracts isolated."""

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from g1_locomotion.contracts import COMMAND_START
from g1_locomotion.mdp.h4_commands import StructuredVelocityCommandCfg, body_velocity
from g1_locomotion.mdp.h4_events import push_velocity_h4
from g1_locomotion.mdp.h4_support import SUPPORT, SupportWindow
from g1_locomotion.mdp.observations import FOOT_NAMES

from .v2_cfgs import RewardsAmpV2Cfg, RoughAmpV2EnvCfg

H4_TRACKING = {
    "track_lin_vel_xy": (.50, 1.25),
    "track_lin_vel_xy_narrow": (.35, 1.25),
    "track_ang_vel_z": (.70, .90),
    "track_ang_vel_z_narrow": (.55, .90),
}


def track_lin_vel_xy_narrow(env, std, command_name):
    velocity = env.scene["robot"].data.root_lin_vel_b[:, :2]
    command = env.command_manager.get_command(command_name)[:, :2]
    # 只在继承的宽核累计地形路径。
    return torch.exp(-(velocity - command).square().sum(dim=1) / std**2)


def track_ang_vel_z_narrow(env, std, command_name):
    velocity = env.scene["robot"].data.root_ang_vel_b[:, 2]
    command = env.command_manager.get_command(command_name)[:, 2]
    return torch.exp(-(velocity - command).square() / std**2)


class SupportAlternation(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.window = SupportWindow(env.num_envs, env.device,
                                    **{key: cfg.params[key] for key in SUPPORT})

    def reset(self, env_ids=None):
        self.window.reset(env_ids)

    def __call__(self, env, sensor_cfg, command_name, enter_n, leave_n, min_samples, window,
                 balance_target, progress_target):
        if self.window.last_step == env.common_step_counter:
            return self.window.score
        command = env.command_manager.get_term(command_name)
        force_z = env.scene[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
        return self.window.advance(env.common_step_counter, force_z, body_velocity(env.scene["robot"]),
                                   command.command, command.pure_axis(), command.resample_serial)


@configclass
class H4CommandsCfg:
    base_velocity: StructuredVelocityCommandCfg = StructuredVelocityCommandCfg(
        asset_name="robot", resampling_time_range=(5., 10.), rel_standing_envs=.05, heading_command=False,
        ranges=StructuredVelocityCommandCfg.Ranges(
            lin_vel_x=COMMAND_START[0], lin_vel_y=COMMAND_START[1], ang_vel_z=COMMAND_START[2],
        ),
    )


@configclass
class H4RewardsCfg(RewardsAmpV2Cfg):
    track_lin_vel_xy_narrow = RewardTermCfg(func=track_lin_vel_xy_narrow, weight=1.25,
                                            params={"std": .35, "command_name": "base_velocity"})
    track_ang_vel_z_narrow = RewardTermCfg(func=track_ang_vel_z_narrow, weight=.90,
                                           params={"std": .55, "command_name": "base_velocity"})
    # 0.25 为首版工程选择，覆盖历史稳态重标约 0.114 的排序差，占满分追踪 4.3 的约 5.8%。
    # 不保证起步或不同速度的排序。+0.5 前进接近饱和，仍需测能效和步频。
    support_alternation = RewardTermCfg(
        func=SupportAlternation, weight=.25,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=list(FOOT_NAMES), preserve_order=True),
                "command_name": "base_velocity", **SUPPORT},
    )

    def __post_init__(self):
        super().__post_init__()
        for name, (std, weight) in H4_TRACKING.items():
            term = getattr(self, name)
            term.params["std"], term.weight = std, weight


@configclass
class H4NoSupportRewardsCfg(H4RewardsCfg):
    def __post_init__(self):
        super().__post_init__()
        self.support_alternation.weight = 0.


@configclass
class RoughAmpH4EnvCfg(RoughAmpV2EnvCfg):
    commands: H4CommandsCfg = H4CommandsCfg()
    rewards: H4RewardsCfg = H4RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.events.push.func = push_velocity_h4


@configclass
class RoughAmpH4NoSupportEnvCfg(RoughAmpH4EnvCfg):
    rewards: H4NoSupportRewardsCfg = H4NoSupportRewardsCfg()


class H4LocomotionEnv(ManagerBasedRLEnv):
    """Sample direction telemetry before any terminated environments are reset."""

    _h4_in_step = False

    def step(self, action):
        self._h4_in_step = True
        try:
            return super().step(action)
        finally:
            self._h4_in_step = False

    def _reset_idx(self, env_ids):
        if self._h4_in_step:
            self.command_manager.get_term("base_velocity").record_completed_step()
        super()._reset_idx(env_ids)
