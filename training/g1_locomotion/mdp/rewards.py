"""Body-frame tracking and terrain-relative locomotion rewards."""

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

from .curriculums import accumulate_terrain_progress
from .observations import feet_contact, pelvis_height_over_ground


def track_lin_vel_xy(env, std, command_name):
    lin = env.scene["robot"].data.root_lin_vel_b[:, :2]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    # RewardManager 每个 RL 步调用一次，且先于 _reset_idx，最后一步也计入回合。
    if env.cfg.curriculum.terrain_levels is not None:
        accumulate_terrain_progress(env, lin, cmd)
    return torch.exp(-(cmd - lin).square().sum(-1) / std**2)


def track_ang_vel_z(env, std, command_name):
    yaw_rate = env.scene["robot"].data.root_ang_vel_b[:, 2]
    cmd = env.command_manager.get_command(command_name)[:, 2]
    return torch.exp(-(cmd - yaw_rate).square() / std**2)


def base_height(env, target_height):
    height = pelvis_height_over_ground(env)
    return torch.where(torch.isfinite(height), (height - target_height).square(), 0.0)


def upright_penalty(env):
    # 重力方向的水平投影与 yaw 无关。
    return env.scene["robot"].data.projected_gravity_b[:, :2].square().sum(dim=-1)


def moving(env, command_name):
    return env.command_manager.get_command(command_name).norm(dim=-1) > 0.1


def feet_clearance(env, asset_cfg: SceneEntityCfg, target_height, std, command_name):
    pos_z = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2]
    ground_z = torch.stack([env.scene[name].data.ray_hits_w[:, 0, 2]
                            for name in ("left_foot_scan", "right_foot_scan")], dim=-1)
    height = pos_z - ground_z
    active = (feet_contact(env) == 0) & torch.isfinite(height)
    height = torch.where(active, height, target_height)
    score = torch.exp(-(height - target_height).square() / std**2)
    return (score * active).sum(dim=-1) * moving(env, command_name)


def gait(env, period, duty_factor, command_name):
    phase = (env.episode_length_buf * (env.step_dt / period)) % 1.0
    expected_contact = torch.stack([phase, (phase + 0.5) % 1.0], dim=-1) < duty_factor
    return (expected_contact == feet_contact(env).bool()).float().mean(-1) * moving(env, command_name)


def feet_slide(env, asset_cfg: SceneEntityCfg):
    data = env.scene[asset_cfg.name].data
    foot_vel = data.body_lin_vel_w[:, asset_cfg.body_ids]
    q = data.root_quat_w[:, None, :].expand(-1, foot_vel.shape[1], -1)
    vel_b = quat_apply_inverse(q.reshape(-1, 4), foot_vel.reshape(-1, 3)).reshape_as(foot_vel)
    return (vel_b[..., :2].norm(dim=-1) * feet_contact(env)).sum(dim=-1)


def energy(env):
    data = env.scene["robot"].data
    return (data.applied_torque * data.joint_vel).abs().sum(dim=-1)
