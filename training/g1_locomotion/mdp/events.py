"""Domain randomization with a per-environment cache of applied values."""

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_yaw

from g1_locomotion.contracts import DR_NOMINAL, DR_NOMINAL_V2

PD_GAIN_SCALE_RANGE = (0.85, 1.15)


def dr_parameters(env):
    # ObservationManager 建表可能先于 startup，故初始值也覆盖 NoDR。
    if not hasattr(env, "g1_dr_parameters"):
        env.g1_dr_parameters = torch.tensor(DR_NOMINAL, device=env.device).repeat(env.num_envs, 1)
    return env.g1_dr_parameters


def randomize_payload(env, env_ids, asset_cfg: SceneEntityCfg):
    """Sample per-environment mass and CoM once at startup using PhysX CPU buffers."""
    asset = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device="cpu") if env_ids is None else env_ids.cpu()
    (body_id,) = asset_cfg.body_ids
    view = asset.root_physx_view
    nominal = asset.data.default_mass[ids, body_id]
    delta = torch.empty(len(ids), device="cpu").uniform_(-2.0, 4.0)
    masses = view.get_masses()
    masses[ids, body_id] = (nominal + delta).clamp_min(0.01)
    view.set_masses(masses, ids)
    inertias = view.get_inertias()
    inertias[ids, body_id] = asset.data.default_inertia[ids, body_id] * (masses[ids, body_id] / nominal)[:, None]
    view.set_inertias(inertias, ids)

    com = view.get_coms().clone()
    offset = torch.empty(len(ids), 3, device="cpu").uniform_(-0.03, 0.03)
    com[ids, body_id, :3] += offset
    view.set_coms(com, ids)
    cache = dr_parameters(env)
    gpu_ids = ids.to(env.device)
    cache[gpu_ids, 0] = (masses[ids, body_id] - nominal).to(env.device)
    cache[gpu_ids, 1:4] = offset.to(env.device)


def randomize_friction(env, env_ids, asset_cfg: SceneEntityCfg):
    """Sample effective ground-contact friction once at startup using PhysX CPU buffers."""
    asset = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device="cpu") if env_ids is None else env_ids.cpu()
    # 每个 env 使用同一摩擦值覆盖全部碰撞形状，缓存值即生效值。
    palette = torch.linspace(0.3, 1.25, 64, device="cpu")
    mu = palette[torch.randint(len(palette), (len(ids),), device="cpu")]
    view = asset.root_physx_view
    materials = view.get_material_properties()
    materials[ids, :, :2] = mu[:, None, None]
    materials[ids, :, 2] = 0.0
    view.set_material_properties(materials, ids)
    dr_parameters(env)[ids.to(env.device), 4] = mu.to(env.device)


def randomize_pd_gains(env, env_ids, asset_cfg: SceneEntityCfg):
    asset = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    gains = torch.empty(len(ids), 2, device=env.device).uniform_(*PD_GAIN_SCALE_RANGE)
    # 显式 PD 读取 actuator 自己的张量，不能写 PhysX 的位置伺服。
    # 以名义值为基准，避免各次 reset 的 gain 随机化累乘。
    for actuator in asset.actuators.values():
        joints = actuator.joint_indices
        rows = ids if isinstance(joints, slice) else ids[:, None]
        actuator.stiffness[ids] = asset.data.default_joint_stiffness[rows, joints] * gains[:, :1]
        actuator.damping[ids] = asset.data.default_joint_damping[rows, joints] * gains[:, 1:]
    cache = dr_parameters(env)
    cache[ids, 5:7] = gains
    cache[ids, 7:10] = 0.0


def push_velocity(env, env_ids, asset_cfg: SceneEntityCfg):
    asset = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    body_delta = torch.zeros(len(ids), 3, device=env.device)
    body_delta[:, :2].uniform_(-0.5, 0.5)
    velocity = asset.data.root_vel_w[ids].clone()
    # 只用 yaw 将推扰转到世界水平面，骨盆俯仰和侧倾不会注入竖直速度。
    velocity[:, :3] += quat_apply_yaw(asset.data.root_quat_w[ids], body_delta)
    asset.write_root_velocity_to_sim(velocity, env_ids=ids)
    dr_parameters(env)[ids, 7:10] = body_delta


def dr_buffer_v2(env):
    if not hasattr(env, "g1_dr_parameters_v2"):
        existing = dr_parameters(env)
        with torch.inference_mode(False):
            cache = existing.new_tensor(DR_NOMINAL_V2).repeat(env.num_envs, 1)
            cache[:, :len(DR_NOMINAL)].copy_(existing)
        env.g1_dr_parameters_v2 = cache
        # 让原有事件写入同一存储，v1 读取仍为 10 维。
        env.g1_dr_parameters = cache[:, :len(DR_NOMINAL)]
    return env.g1_dr_parameters_v2


def randomize_armature(env, env_ids, asset_cfg: SceneEntityCfg, scale_range=(0.85, 1.35)):
    """Startup event for PhysX armature and the corresponding privileged DR cache."""
    asset = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device=env.device)
    if env_ids is not None:
        if isinstance(env_ids, torch.Tensor):
            env_ids = env_ids.to(env.device)
        ids = ids[env_ids]
    if ids.numel() == 0:
        return
    nominal = asset.data.default_joint_armature[ids][:, asset_cfg.joint_ids]
    scale = nominal.new_empty((ids.numel(), 1)).uniform_(*scale_range)
    # 从名义惯量每次独立采样，避免重复调用时累乘。
    asset.write_joint_armature_to_sim(nominal * scale, joint_ids=asset_cfg.joint_ids, env_ids=ids)
    dr_buffer_v2(env)[ids, 12] = scale[:, 0]
