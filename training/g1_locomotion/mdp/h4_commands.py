"""Structured command sampling for H4 only."""

import torch
from isaaclab.envs import mdp
from isaaclab.utils import configclass

from g1_locomotion.contracts import COMMAND_AXES, COMMAND_MAX_V2
from .curriculums import CurriculumVelocityCommandCfg

CATEGORIES = ("stand", "forward", "backward", "lateral", "yaw", "mixed")
PROBABILITIES = (.05, .10, .15, .15, .15, .40)
MINIMUM = (.15, .15, .30)
DIRECTIONS = ("stand", "vx_pos", "vx_neg", "vy_pos", "vy_neg", "wz_pos", "wz_neg", "mixed")


def body_velocity(robot):
    data = robot.data
    return torch.cat((data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]), dim=1)


class StructuredVelocityCommand(mdp.UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.heading_command:
            raise ValueError("H4 commands use body-frame yaw rate, not a heading target")
        self.category = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.resample_serial = torch.zeros_like(self.category)
        self.sampled_command = torch.zeros_like(self.vel_command_b)
        self.all_env_ids = torch.arange(self.num_envs, device=self.device)
        self.category_counts = torch.zeros(len(CATEGORIES), dtype=torch.long, device=self.device)
        self.direction_stats = torch.zeros((len(DIRECTIONS), 16), device=self.device, dtype=torch.float64)
        self.category_edges = torch.tensor(PROBABILITIES, device=self.device).cumsum(0)[:-1]
        self.min_magnitude = self.vel_command_b.new_tensor(MINIMUM)
        self.last_recorded_step = 0
        self._sample_bounds = None

    def _resample(self, env_ids):
        # Isaac 的 reset(None) 使用 slice，父类的时间/计数采样接受实际索引。
        ids = self.all_env_ids[env_ids] if isinstance(env_ids, slice) else env_ids
        super()._resample(ids)

    def _resample_command(self, env_ids):
        u = torch.rand((len(env_ids), 5), device=self.device)
        category = torch.bucketize(u[:, 0].contiguous(), self.category_edges, right=True)
        bounds = tuple(tuple(getattr(self.cfg.ranges, axis)) for axis in COMMAND_AXES)
        if bounds != self._sample_bounds:
            if any(not a <= 0. <= b for a, b in bounds):
                raise ValueError("H4 course ranges must include zero for pure commands")
            self._sample_bounds = bounds
            self._device_bounds = self.vel_command_b.new_tensor(bounds).T
        low, high = self._device_bounds
        signs = torch.where(u[:, 1:2] < .5, -1., 1.).expand(-1, 3).clone()
        signs[:, 0] = torch.where(category == 2, -1., 1.)
        limit = torch.where(signs > 0., high, -low)
        minimum = torch.minimum(limit, self.min_magnitude)
        pure = signs * (minimum + (limit - minimum) * u[:, 2:5])
        axes = torch.stack(((category == 1) | (category == 2), category == 3, category == 4), dim=1)
        mixed = low + (high - low) * u[:, 2:5]
        command = torch.where((category == 5)[:, None], mixed, pure.masked_fill(~axes, 0.))
        self.vel_command_b[env_ids] = command
        self.sampled_command[env_ids] = command
        self.category[env_ids] = category
        self.is_standing_env[env_ids] = category == 0
        self.resample_serial[env_ids] += 1
        self.category_counts.scatter_add_(0, category, torch.ones_like(category))

    def _update_command(self):
        # 与父类的站立覆盖等价。站立标记来自同一次抽样，避免额外抽样和 nonzero 同步。
        self.vel_command_b.masked_fill_(self.is_standing_env[:, None], 0.)

    def pure_axis(self):
        command = self.command
        external = (self.sampled_command != command).any(dim=1)
        sampled_pure = (self.category >= 1) & (self.category <= 4)
        return (sampled_pure | external) & ((command != 0.).sum(dim=1) == 1)

    def record_completed_step(self):
        env = self._env
        if self.last_recorded_step == env.common_step_counter:
            return
        self.last_recorded_step = env.common_step_counter
        command = self.command
        axes = command != 0.
        axis = axes.long().argmax(dim=1, keepdim=True)
        negative = command.gather(1, axis)[:, 0] < 0.
        pure = self.pure_axis()
        sampled_mixed = (self.category == 5) & (command == self.sampled_command).all(dim=1)
        direction = torch.where(pure, 1 + 2 * axis[:, 0] + negative,
                                torch.where(axes.any(dim=1) | sampled_mixed, 7, 0))
        velocity = body_velocity(self.robot)
        pure_axes = pure[:, None] & axes
        ratio = velocity.masked_fill(~pure_axes, 0.) / command.masked_fill(~pure_axes, 1.)
        # 混合指令的全部轴（含零目标）只累积平方误差和样本数。
        mixed_axes = (direction == 7)[:, None].expand_as(axes)
        squared_error = (velocity - command).masked_fill(~mixed_axes, 0.).square()
        ended = env.reset_terminated | env.reset_time_outs
        sample = torch.cat((torch.ones_like(ended[:, None]), (~env.reset_terminated)[:, None],
                            ended[:, None], (ended & ~env.reset_terminated)[:, None], pure_axes, ratio,
                            mixed_axes, squared_error), dim=1)
        self.direction_stats.index_add_(0, direction, sample.to(self.direction_stats.dtype))

    def _update_metrics(self):
        # 无 reset 的控制步在指令 resample 前记录；有 reset 的步由 H4 Env 预先记录。
        self.record_completed_step()
        super()._update_metrics()


@configclass
class StructuredVelocityCommandCfg(CurriculumVelocityCommandCfg):
    class_type: type = StructuredVelocityCommand
    limit_ranges: mdp.UniformVelocityCommandCfg.Ranges = mdp.UniformVelocityCommandCfg.Ranges(
        lin_vel_x=COMMAND_MAX_V2[0], lin_vel_y=COMMAND_MAX_V2[1], ang_vel_z=COMMAND_MAX_V2[2],
    )
