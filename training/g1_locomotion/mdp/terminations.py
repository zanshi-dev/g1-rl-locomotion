"""Fall criteria independent of yaw and world terrain elevation."""

import torch

from .observations import pelvis_height_over_ground


def low_pelvis(env, minimum_height):
    height = pelvis_height_over_ground(env)
    return torch.isfinite(height) & (height < minimum_height)


def excessive_tilt(env, limit_angle):
    gravity_z = env.scene["robot"].data.projected_gravity_b[:, 2]
    # acos(-g_z) 是骨盆竖直轴倾角，纯 yaw 不会产生摔倒。
    return torch.acos((-gravity_z).clamp(-1.0, 1.0)) > limit_angle
