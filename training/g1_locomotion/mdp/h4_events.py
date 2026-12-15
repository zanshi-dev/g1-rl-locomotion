"""H4 disturbances that keep the link and CoM velocity views consistent."""

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_yaw

from .events import dr_parameters


def push_velocity_h4(env, env_ids, asset_cfg: SceneEntityCfg):
    asset = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    body_delta = torch.zeros(len(ids), 3, device=env.device)
    body_delta[:, :2].uniform_(-0.5, 0.5)
    data = asset.data
    link_target = data.root_com_vel_w[ids].clone()
    quat = data.root_link_quat_w[ids]
    offset_w = quat_apply(quat, data.body_com_pos_b[ids, 0])
    # 从当前 CoM 反求连杆原点速度。公开 Link 写入同步两种速度视图。
    link_target[:, :3] += quat_apply_yaw(quat, body_delta) - torch.linalg.cross(
        link_target[:, 3:], offset_w, dim=-1
    )
    asset.write_root_link_velocity_to_sim(link_target, env_ids=ids)
    dr_parameters(env)[ids, 7:10] = body_delta
