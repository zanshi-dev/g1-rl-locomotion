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


def terrain_levels(env, env_ids, command_name):
    terrain = env.scene.terrain
    traveled = (env.scene["robot"].data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]).norm(dim=-1)
    command = env.command_manager.get_command(command_name)[env_ids, :2].norm(dim=-1)
    elapsed = env.episode_length_buf[env_ids] * env.step_dt
    move_up = traveled > terrain.cfg.terrain_generator.size[0] * 0.5
    move_down = (traveled < command * elapsed * 0.5) & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return terrain.terrain_levels.float().mean()


def command_levels(env, env_ids, command_name):
    term = env.command_manager.get_term(command_name)
    ranges = term.cfg.ranges
    # 每个最长回合周期至多扩大一次。用实际经过的时长归一化奖励。
    level = getattr(env, "g1_command_level", 0)
    step = env.common_step_counter
    last_check = getattr(env, "g1_command_last_check", 0)
    if level >= 10 or step - last_check < env.max_episode_length:
        return level / 10.0
    elapsed = env.episode_length_buf[env_ids] * env.step_dt
    valid = elapsed > env.max_episode_length_s * 0.5
    if not valid.any():
        return level / 10.0
    ids = env_ids[valid]
    env.g1_command_last_check = step
    scores = []
    for name in ("track_lin_vel_xy", "track_ang_vel_z"):
        weight = env.reward_manager.get_term_cfg(name).weight
        scores.append((env.reward_manager._episode_sums[name][ids] / (elapsed[valid] * weight)).mean())
    if torch.stack(scores).min().item() >= 0.8:
        level += 1
        env.g1_command_level = level
        for axis, start in zip(COMMAND_AXES, COMMAND_START, strict=True):
            goal = getattr(term.cfg.limit_ranges, axis)
            setattr(ranges, axis, tuple(a + (b - a) * level / 10.0 for a, b in zip(start, goal, strict=True)))
    return level / 10.0
