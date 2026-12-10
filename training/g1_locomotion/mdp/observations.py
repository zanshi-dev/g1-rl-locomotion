"""Deployable actor, clean privileged critic, and current-step supervision."""

import torch
from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg

from g1_locomotion.contracts import AMP_KEY_BODIES, HEIGHT_CENTER, HEIGHT_SHAPE, HISTORY, POLICY_JOINT_NAMES
from .amp_state import build_amp_state_77
from .events import dr_buffer_v2, dr_parameters

FOOT_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")


def policy_joints():
    return SceneEntityCfg("robot", joint_names=list(POLICY_JOINT_NAMES), preserve_order=True)


def feet_contact(env):
    # 环境初始化后传感器连杆顺序固定，避免每个奖励或观测重复匹配名称。
    sensor = env.scene["contact_forces"]
    if not hasattr(env, "g1_foot_contact_ids"):
        ids, _ = sensor.find_bodies(list(FOOT_NAMES), preserve_order=True)
        env.g1_foot_contact_ids = torch.as_tensor(ids, device=env.device, dtype=torch.long)
    forces = sensor.data.net_forces_w.index_select(1, env.g1_foot_contact_ids)
    return (forces.square().sum(dim=-1) > 1.0).float()


def pelvis_height_over_ground(env):
    ground_z = env.scene["height_scanner"].data.ray_hits_w[:, HEIGHT_CENTER, 2]
    return env.scene["robot"].data.root_pos_w[:, 2] - ground_z


def height_scan_safe(env):
    hits = env.scene["height_scanner"].data.ray_hits_w[..., 2]
    # 用 pelvis 到地面的距离表征高程，缺失射线先置零再限幅。
    values = env.scene["robot"].data.root_pos_w[:, 2:3] - hits
    return torch.where(torch.isfinite(values), values, 0.0).clamp(-1.0, 1.0)


def estimator_velocity(env):
    return env.scene["robot"].data.root_lin_vel_b


def terrain_scan_pattern(cfg, device):
    # 11×9 网格。x 行覆盖 1.2 m，y 列覆盖 0.8 m，中心第 49 条射线位于骨盆正下方。
    x = torch.linspace(-0.6, 0.6, HEIGHT_SHAPE[0], device=device)
    y = torch.linspace(-0.4, 0.4, HEIGHT_SHAPE[1], device=device)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    starts = torch.stack((xx.flatten(), yy.flatten(), torch.zeros_like(xx).flatten()), dim=-1)
    directions = torch.zeros_like(starts)
    directions[:, 2] = -1.0
    return starts, directions


@configclass
class PolicyCfg(ObservationGroupCfg):
    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.2,
                                      noise=AdditiveUniformNoiseCfg(n_min=-0.2, n_max=0.2))
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity,
                                           noise=AdditiveUniformNoiseCfg(n_min=-0.05, n_max=0.05))
    velocity_commands = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos_rel = ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": policy_joints()},
                                       noise=AdditiveUniformNoiseCfg(n_min=-0.01, n_max=0.01))
    joint_vel_rel = ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": policy_joints()}, scale=0.05,
                                       noise=AdditiveUniformNoiseCfg(n_min=-1.5, n_max=1.5))
    last_action = ObservationTermCfg(func=mdp.last_action)

    def __post_init__(self):
        self.history_length = HISTORY
        self.flatten_history_dim = True
        self.concatenate_terms = True
        self.enable_corruption = True


@configclass
class CriticCfg(ObservationGroupCfg):
    base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.2)
    projected_gravity = ObservationTermCfg(func=mdp.projected_gravity)
    velocity_commands = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos_rel = ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": policy_joints()})
    joint_vel_rel = ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": policy_joints()}, scale=0.05)
    last_action = ObservationTermCfg(func=mdp.last_action)
    base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel)
    feet_contact = ObservationTermCfg(func=feet_contact)
    height_scan_safe = ObservationTermCfg(func=height_scan_safe)
    domain_randomization = ObservationTermCfg(func=dr_parameters)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class EstimatorGtCfg(ObservationGroupCfg):
    root_lin_vel_b = ObservationTermCfg(func=estimator_velocity)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    estimator_gt: EstimatorGtCfg = EstimatorGtCfg()


def dr_parameters_v2(env):
    cache = dr_buffer_v2(env)
    motors = [actuator for actuator in env.scene["robot"].actuators.values()
              if hasattr(actuator, "_coulomb_friction") and hasattr(actuator, "_viscous_friction")]
    if motors:
        cache[:, 10:11] = torch.stack([motor._coulomb_friction for motor in motors]).mean(dim=0)
        cache[:, 11:12] = torch.stack([motor._viscous_friction for motor in motors]).mean(dim=0)
    else:
        cache[:, 10:12] = 0.0
    return cache


def amp_state_77(env, asset_cfg, key_body_cfg, sensor_cfg=None):
    if asset_cfg.name != key_body_cfg.name:
        raise ValueError("AMP joints and key bodies must belong to the same articulation")
    robot = env.scene[asset_cfg.name]
    if not hasattr(env, "g1_amp_state_ids"):
        env.g1_amp_state_ids = {}
    if asset_cfg.name not in env.g1_amp_state_ids:
        joint_ids, _ = robot.find_joints(list(POLICY_JOINT_NAMES), preserve_order=True)
        body_ids, _ = robot.find_bodies(list(AMP_KEY_BODIES), preserve_order=True)
        env.g1_amp_state_ids[asset_cfg.name] = (
            torch.as_tensor(joint_ids, device=env.device, dtype=torch.long),
            torch.as_tensor(body_ids, device=env.device, dtype=torch.long),
        )
    joint_ids, body_ids = env.g1_amp_state_ids[asset_cfg.name]
    sensor = env.scene.sensors.get("height_scanner") if sensor_cfg is None else env.scene[sensor_cfg.name]
    ground_z = None
    if sensor is not None:
        hit_z = sensor.data.ray_hits_w[:, HEIGHT_CENTER, 2]
        ground_z = torch.where(torch.isfinite(hit_z), hit_z, 0.0)
    data = robot.data
    # 使用连杆原点的速度，与 50 Hz 参考动作导出的物理量一致。
    return build_amp_state_77(data.joint_pos.index_select(1, joint_ids), data.joint_vel.index_select(1, joint_ids),
                              data.root_link_pos_w, data.root_link_quat_w, data.root_link_lin_vel_w,
                              data.root_link_ang_vel_w, data.body_link_pos_w.index_select(1, body_ids), ground_z)
