"""Per-environment terrain progression and reward-gated command expansion."""

import torch
from isaaclab.envs import mdp
from isaaclab.utils import configclass

from g1_locomotion.contracts import COMMAND_AXES, COMMAND_MAX, COMMAND_START


@configclass
class CurriculumVelocityCommandCfg(mdp.UniformVelocityCommandCfg):
    limit_ranges: mdp.UniformVelocityCommandCfg.Ranges = mdp.UniformVelocityCommandCfg.Ranges(
        lin_vel_x=COMMAND_MAX[0], lin_vel_y=COMMAND_MAX[1], ang_vel_z=COMMAND_MAX[2],
    )


def accumulate_terrain_progress(env, lin_xy, cmd_xy):
    if not hasattr(env, "ep_path_len"):
        with torch.inference_mode(False):
            env.ep_path_len = lin_xy.new_zeros(lin_xy.shape[0])
            env.ep_cmd_dist = lin_xy.new_zeros(lin_xy.shape[0])
    env.ep_path_len.add_(lin_xy.norm(dim=-1), alpha=env.step_dt)
    env.ep_cmd_dist.add_(cmd_xy.norm(dim=-1), alpha=env.step_dt)


def terrain_levels(env, env_ids):
    terrain = env.scene.terrain
    elapsed = env.episode_length_buf[env_ids] * env.step_dt
    xy_score = _tracking_score(env, env_ids, elapsed, "track_lin_vel_xy")
    if not hasattr(env, "ep_path_len"):
        # 环境的首次 reset 早于任何奖励计算，不存在可评估的回合。
        return terrain.terrain_levels.float().mean()
    path = env.ep_path_len[env_ids]
    command = env.ep_cmd_dist[env_ids]
    fell = env.termination_manager.terminated[env_ids]  # 真实终止位不含单纯超时
    move_up = (~fell) & (command >= 3.5) & (path >= 0.75 * command) & (xy_score >= 0.75)
    move_down = (fell | ((command >= 2.0) & (path < 0.45 * command)) | (xy_score < 0.45)) & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    env.ep_path_len[env_ids] = 0.0
    env.ep_cmd_dist[env_ids] = 0.0
    return terrain.terrain_levels.float().mean()


def _tracking_score(env, env_ids, elapsed, name):
    weight = env.reward_manager.get_term_cfg(name).weight
    return env.reward_manager._episode_sums[name][env_ids] / (elapsed.clamp_min(env.step_dt) * weight)


def _update_command_levels(env, env_ids, command_name):
    step = env.common_step_counter
    if getattr(env, "g1_command_sample_step", None) == step:
        return  # 两个 CurriculumTerm 读取同一批 reset 样本，只入账一次。
    env.g1_command_sample_step = step
    levels = (getattr(env, "cmd_level_xy", 0), getattr(env, "cmd_level_yaw", 0))
    if levels == (10, 10):
        return
    last_check = getattr(env, "g1_command_last_check", 0)
    episode_steps = env.episode_length_buf[env_ids]
    elapsed = episode_steps * env.step_dt
    active = episode_steps > 0
    valid = active & (elapsed >= env.max_episode_length_s * 0.5)
    # 早摔回合仍计入存活率分母，初始化重置不计入。
    survived = active & (~env.termination_manager.terminated[env_ids])
    if not hasattr(env, "g1_command_stats"):
        with torch.inference_mode(False):
            env.g1_command_stats = elapsed.new_zeros(5)
    xy = _tracking_score(env, env_ids, elapsed, "track_lin_vel_xy")
    yaw = _tracking_score(env, env_ids, elapsed, "track_ang_vel_z")
    stats = env.g1_command_stats
    stats.add_(torch.stack((
        torch.where(valid, xy, 0.0).sum(), torch.where(valid, yaw, 0.0).sum(),
        valid.sum(), survived.sum(), active.sum(),
    )))
    if step - last_check < env.max_episode_length:
        return
    xy_sum, yaw_sum, valid_count, survived_count, active_count = stats.tolist()
    if active_count < 256:
        return
    # 每次评估结束即清窗，未通过门槛的回合不进入下一窗口。
    env.g1_command_last_check = step
    stats.zero_()
    if valid_count < 256 or survived_count / active_count < 0.75:
        return
    env.cmd_level_xy = min(10, levels[0] + int(xy_sum / valid_count >= 0.78))
    env.cmd_level_yaw = min(10, levels[1] + int(yaw_sum / valid_count >= 0.60))
    term = env.command_manager.get_term(command_name)
    for i, (axis, start) in enumerate(zip(COMMAND_AXES, COMMAND_START, strict=True)):
        level = env.cmd_level_xy if i < 2 else env.cmd_level_yaw
        goal = getattr(term.cfg.limit_ranges, axis)
        setattr(term.cfg.ranges, axis, tuple(a + (b - a) * level / 10.0 for a, b in zip(start, goal, strict=True)))


def cmd_level_xy(env, env_ids, command_name):
    _update_command_levels(env, env_ids, command_name)
    return getattr(env, "cmd_level_xy", 0)


def cmd_level_yaw(env, env_ids, command_name):
    _update_command_levels(env, env_ids, command_name)
    return getattr(env, "cmd_level_yaw", 0)
