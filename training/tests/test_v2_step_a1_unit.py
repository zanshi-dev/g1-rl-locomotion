"""Step A1 CPU contracts, without importing Isaac Lab."""

import ast
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from g1_locomotion.assets.dc_motor_math import apply_joint_friction, clip_dc_motor_effort
from g1_locomotion.contracts import (
    AMP_KEY_BODIES, AMP_STATE_DIM, COMMAND_AXES, COMMAND_MAX_V2, COMMAND_START,
    CRITIC_DIM_V2, DR_NOMINAL, DR_NOMINAL_V2, HEIGHT_CENTER, JOINT_DIM,
    POLICY_JOINT_NAMES, SDK_JOINT_NAMES,
)
from g1_locomotion.mdp.amp_state import build_amp_state_77, quat_apply_inverse_wxyz

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "training/g1_locomotion"


def load_functions(name, **imports):
    path = PACKAGE / "mdp" / f"{name}.py"
    functions = [node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)]
    namespace = dict(torch=torch, SceneEntityCfg=SimpleNamespace, **imports)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


def test_motor_envelope_matches_cpp_scalar_reference():
    vmax = 32.0
    limits = torch.tensor([88.0, 50.0, 5.0], dtype=torch.float64)
    stall = limits * 1.2
    corner = vmax * (1 - limits[0] / stall[0]).item()
    speeds = torch.tensor([-100, -vmax, -16, -corner, 0, corner, 16, vmax, 100], dtype=torch.float64)
    commands = torch.tensor([-1000, -88, -5, 0, 5, 50, 88, 1000], dtype=torch.float64)
    requested, velocity, effort = torch.meshgrid(commands, speeds, limits, indexing="ij")
    result = clip_dc_motor_effort(requested, velocity, limits, stall, vmax)
    reference = []
    for raw, qdot, limit in zip(requested.flatten().tolist(), velocity.flatten().tolist(), effort.flatten().tolist()):
        sat = limit * 1.2
        upper = min(max(sat * (1.0 - qdot / vmax), 0.0), limit)
        lower = min(max(sat * (-1.0 - qdot / vmax), -limit), 0.0)
        reference.append(min(max(raw, lower), upper))
    expected = torch.tensor(reference, dtype=result.dtype).reshape_as(result)
    assert (expected - result).abs().max().item() < 1e-6
    assert torch.equal(result[-1, -2], torch.zeros_like(limits))
    assert torch.equal(result[0, 1], torch.zeros_like(limits))
    assert torch.equal(result[0, -1], -limits) and torch.equal(result[-1, 0], limits)


def test_joint_friction_dissipates_and_broadcasts():
    speed = torch.tensor([[-2.0, 0.0, 2.0], [-0.1, 0.0, 0.1]])
    requested = torch.full_like(speed, 1.0)
    coulomb = torch.tensor([[0.2], [0.1]])
    viscous = torch.tensor([[0.05], [0.03]])
    friction = apply_joint_friction(requested, speed, coulomb, viscous) - requested
    assert torch.all(friction[speed.ne(0)] * speed[speed.ne(0)] < 0)
    assert torch.equal(friction[:, 1], torch.zeros(2))
    assert torch.allclose(friction[1, 2], torch.tensor(-0.1 * math.tanh(1.0) - 0.003))


def test_delayed_motor_reset_selection_and_compute_order():
    class StubDCMotor:
        def __init__(self, cfg):
            self.cfg = cfg
            self._num_envs, self._device = 3, "cpu"
            self.computed_effort = torch.zeros(3, 1)
            self.effort_limit, self._saturation_effort, self.velocity_limit = 50.0, 60.0, 10.0

        def reset(self, ids):
            self.last_reset = ids.tolist()

        def compute(self, action, position, velocity):
            self._joint_vel = velocity
            self.computed_effort = (2 * (action.joint_positions - position)
                                    + 3 * (action.joint_velocities - velocity) + action.joint_efforts)
            self.applied_effort = self._clip_effort(self.computed_effort)
            action.joint_efforts = self.applied_effort
            return action

    class StubDelayBuffer:
        def __init__(self, max_delay, num_envs, device):
            self.lags = torch.zeros(num_envs, dtype=torch.int, device=device)
            self.histories = [[] for _ in range(num_envs)]

        def set_time_lag(self, lags, ids):
            self.lags[ids] = lags

        def reset(self, ids):
            for i in ids.tolist():
                self.histories[i].clear()

        def compute(self, data):
            for history, sample in zip(self.histories, data, strict=True):
                history.append(sample)
            return torch.stack([history[-min(lag + 1, len(history))]
                                for history, lag in zip(self.histories, self.lags.tolist(), strict=True)])

    path = PACKAGE / "assets/delayed_dc_motor.py"
    node = next(node for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.ClassDef) and node.name == "DelayedDCMotorActuator")
    ns = dict(DCMotor=StubDCMotor, DelayBuffer=StubDelayBuffer, torch=torch, ArticulationActions=SimpleNamespace,
              clip_dc_motor_effort=clip_dc_motor_effort, apply_joint_friction=apply_joint_friction)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    cfg = SimpleNamespace(min_delay=0, max_delay=2, coulomb_friction_range=(0.2, 0.2),
                          viscous_friction_range=(0.05, 0.05))
    motor = ns["DelayedDCMotorActuator"](cfg)
    cfg.max_delay = 0
    motor.reset(None)
    assert motor.last_reset == [0, 1, 2]
    buffers = (motor._position_delay, motor._velocity_delay, motor._effort_delay)
    cfg.min_delay = cfg.max_delay = 2
    cfg.coulomb_friction_range = (0.4, 0.4)
    motor.reset(slice(1, 2))
    assert motor.last_reset == [1]
    assert all(buffer.lags.tolist() == [0, 2, 0] for buffer in buffers)
    cfg.coulomb_friction_range = (0.6, 0.6)
    motor.reset(torch.tensor([2]))
    assert motor.last_reset == [2]
    assert all(buffer.lags.tolist() == [0, 2, 2] for buffer in buffers)
    torch.testing.assert_close(motor._coulomb_friction, torch.tensor([[0.2], [0.4], [0.6]]))
    velocity = torch.tensor([[0.4], [0.4], [20.0]])
    for step in (1.0, 2.0, 3.0):
        signal = torch.full((3, 1), step)
        result = motor.compute(SimpleNamespace(joint_positions=signal, joint_velocities=signal / 2,
                                               joint_efforts=signal * 0.1), torch.zeros_like(signal), velocity)
    torch.testing.assert_close(motor.computed_effort, torch.tensor([[9.6], [2.4], [-56.4]]))
    expected = torch.tensor([[9.6], [2.4], [-50.0]]) - (
        torch.tensor([[0.2], [0.4], [0.6]]) * velocity.div(0.1).tanh() + 0.05 * velocity)
    torch.testing.assert_close(motor.applied_effort, expected)
    assert result.joint_efforts is motor.applied_effort


class StubConfig(SimpleNamespace):
    def replace(self, **changes):
        return StubConfig(**(vars(self) | changes))


class ConfigFactory:
    def __getattr__(self, name):
        return self

    def __call__(self, **values):
        return StubConfig(**values)


def test_v2_asset_groups_and_worst_case_stability(monkeypatch):
    monkeypatch.delenv("G1_URDF_PATH", raising=False)
    factory = ConfigFactory()
    path = PACKAGE / "assets/g1_explicit.py"
    tree = ast.parse(path.read_text())
    body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    namespace = dict(os=os, Path=Path, SDK_JOINT_NAMES=SDK_JOINT_NAMES, sim_utils=factory, ArticulationCfg=factory,
                     DelayedPDActuatorCfg=factory, DelayedDCMotorActuatorCfg=factory)
    code = compile(ast.Module(body=body, type_ignores=[]), str(path), "exec")
    exec(code, namespace)
    v1, v2 = namespace["G1_EXPLICIT_CFG"], namespace["G1_EXPLICIT_V2_CFG"]
    assert v1.init_state == v2.init_state
    assert v1.spawn.asset_path.endswith("g1_29dof_rev_1_0.urdf")
    assert v2.spawn.asset_path == str(namespace["UNITREE_ROS_DIR"] / "robots/g1_description/g1_29dof.urdf")

    xml = ET.parse(ROOT / "assets/g1/g1_29dof.xml")
    motor_efforts = {motor.attrib["joint"]: float(motor.attrib["ctrlrange"].split()[1])
                     for motor in xml.findall("./actuator/motor")}
    expected = {
        "N7520-14.3": (r".*hip_(pitch|roll|yaw)_joint|waist_yaw_joint", 88.0, 32.0, 105.6, (0.05, 0.35), (0.01, 0.08)),
        "N7520-22.5": (r".*_knee_joint", 139.0, 20.0, 166.8, (0.05, 0.40), (0.01, 0.08)),
        "N5020-16-parallel": (r".*_ankle_(pitch|roll)_joint|waist_(roll|pitch)_joint",
                              50.0, 37.0, 60.0, (0.03, 0.25), (0.01, 0.06)),
        "N5020-16-arm": (r".*_(shoulder_.*|elbow|wrist_roll)_joint", 25.0, 37.0, 30.0, (0.03, 0.20), (0.01, 0.05)),
        "W4010-25": (r".*_wrist_(pitch|yaw)_joint", 5.0, 22.0, 6.0, (0.01, 0.08), (0.005, 0.03)),
    }
    v1_by_joint = {name: group for group in v1.actuators.values() for name in group.joint_names_expr}
    seen = set()
    assert v2.actuators.keys() == expected.keys()
    for name, group in v2.actuators.items():
        pattern, effort, speed, stall, coulomb, viscous = expected[name]
        assert set(group.joint_names_expr) == {joint for joint in SDK_JOINT_NAMES if re.fullmatch(pattern, joint)}
        assert isinstance(group.saturation_effort, float)
        assert group.saturation_effort == pytest.approx(stall)
        assert group.saturation_effort == 1.2 * effort
        assert (group.coulomb_friction_range, group.viscous_friction_range) == (coulomb, viscous)
        for joint in group.joint_names_expr:
            assert joint not in seen
            seen.add(joint)
            assert group.effort_limit == group.effort_limit_sim == motor_efforts[joint] == effort
            # MJCF 定义力矩上限；速度用 Step A1 各电机组给定的标量验证。
            assert group.velocity_limit == group.velocity_limit_sim == speed
            for field in ("stiffness", "damping", "armature"):
                nominal = getattr(v1_by_joint[joint], field)
                assert getattr(group, field)[joint] == (nominal[joint] if isinstance(nominal, dict) else nominal)
            assert (group.damping[joint] * 1.15 + max(viscous)) * 0.005 / (group.armature[joint] * 0.85) < 2.0, joint
    assert seen == set(SDK_JOINT_NAMES) == motor_efforts.keys()
    monkeypatch.setenv("G1_URDF_PATH", "/custom/g1_29dof.urdf")
    exec(code, namespace)
    assert namespace["G1_EXPLICIT_V2_CFG"].spawn.asset_path == "/custom/g1_29dof.urdf"


@pytest.fixture
def courses():
    return load_functions("curriculums", COMMAND_AXES=COMMAND_AXES, COMMAND_START=COMMAND_START,
                          COMMAND_MAX_V2=COMMAND_MAX_V2)


def curriculum_env(xy_score, yaw_score, active=64):
    steps = torch.full((active,), 105)
    elapsed = steps * 0.02
    weights = {"track_lin_vel_xy": 1.5, "track_ang_vel_z": 0.75}
    reward = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(weight=weights[name]), _episode_sums={
        name: elapsed * weights[name] * score
        for name, score in zip(weights, (xy_score, yaw_score), strict=True)
    })
    ranges = SimpleNamespace(**dict(zip(COMMAND_AXES, COMMAND_START, strict=True)))
    term = SimpleNamespace(cfg=SimpleNamespace(ranges=ranges))
    env = SimpleNamespace(num_envs=active, common_step_counter=0, step_dt=0.02, episode_length_buf=steps,
                          termination_manager=SimpleNamespace(terminated=torch.zeros(active, dtype=torch.bool)),
                          reward_manager=reward, command_manager=SimpleNamespace(get_term=lambda _: term))
    return env, ranges


@pytest.mark.parametrize("xy_score,yaw_score,target_xy,target_yaw", [(0.74, 0.65, 0, 10), (0.75, 0.64, 10, 0)])
def test_v2_command_axes_reach_independent_maxima(courses, xy_score, yaw_score, target_xy, target_yaw):
    env, ranges = curriculum_env(xy_score, yaw_score)
    ids = torch.arange(16)
    for window in range(1, 11):
        env.common_step_counter = window * 500 - 1
        # 异步批次先入账，评估前样本量足够也不会提前晋级。
        assert courses.cmd_level_xy_v2(env, ids[:8], "base_velocity") == (window - 1 if target_xy else 0)
        assert courses.cmd_level_yaw_v2(env, ids[:8], "base_velocity") == (window - 1 if target_yaw else 0)
        env.common_step_counter += 1
        assert courses.cmd_level_xy_v2(env, ids[8:], "base_velocity") == (window if target_xy else 0)
        assert courses.cmd_level_yaw_v2(env, ids[8:], "base_velocity") == (window if target_yaw else 0)
    assert vars(ranges) == dict(zip(COMMAND_AXES, (
        *(COMMAND_MAX_V2[:2] if target_xy else COMMAND_START[:2]),
        COMMAND_MAX_V2[2] if target_yaw else COMMAND_START[2],
    ), strict=True))
    for state, score in ((env.g1_xy_cmd_state_v2, xy_score), (env.g1_yaw_cmd_state_v2, yaw_score)):
        assert state["last_score"] == pytest.approx(score)
        assert state["last_survival"] == 1.0
    assert env.g1_xy_cmd_state_v2["stats"].data_ptr() != env.g1_yaw_cmd_state_v2["stats"].data_ptr()


def test_v2_command_gates_early_falls_min_time_and_batch_size(courses):
    env, ranges = curriculum_env(0.99, 0.99, active=512)
    env.common_step_counter = 500
    env.episode_length_buf[32:64] = 20
    env.termination_manager.terminated[32:64] = True
    env.episode_length_buf[64:] = 0
    # 第一次只有 31 个合格回合，两个轴都保留本窗口，没有计算存活率。
    for term in (courses.cmd_level_xy_v2, courses.cmd_level_yaw_v2):
        assert term(env, torch.arange(1, 512), "base_velocity") == 0.0
    assert env.g1_xy_cmd_state_v2["last_score"] is None
    assert courses.cmd_level_xy_v2(env, torch.tensor([0]), "base_velocity") == 0.0
    assert env.g1_xy_cmd_state_v2["last_survival"] == 0.5
    assert env.g1_yaw_cmd_state_v2["last_score"] is None
    assert courses.cmd_level_yaw_v2(env, torch.tensor([0]), "base_velocity") == 0.0
    assert env.g1_yaw_cmd_state_v2["last_survival"] == 0.5
    assert vars(ranges) == dict(zip(COMMAND_AXES, COMMAND_START, strict=True))


def test_v2_dr_armature_and_live_friction():
    events = load_functions("events", DR_NOMINAL=DR_NOMINAL, DR_NOMINAL_V2=DR_NOMINAL_V2)
    observations = load_functions("observations", dr_buffer_v2=events.dr_buffer_v2)
    writes = []
    nominal = torch.arange(1, 13, dtype=torch.float32).view(4, 3) * 0.01

    def write(value, joint_ids, env_ids):
        writes.append((value.clone(), joint_ids, env_ids.clone()))

    robot = SimpleNamespace(
        data=SimpleNamespace(default_joint_armature=nominal), write_joint_armature_to_sim=write,
        actuators={"a": SimpleNamespace(_coulomb_friction=torch.full((4, 1), 0.2),
                                        _viscous_friction=torch.full((4, 1), 0.03)),
                   "b": SimpleNamespace(_coulomb_friction=torch.full((4, 1), 0.4),
                                        _viscous_friction=torch.full((4, 1), 0.07))},
    )
    env = SimpleNamespace(num_envs=4, device="cpu", scene={"robot": robot})
    events.dr_parameters(env)[2, 0] = 3.0
    cache = events.dr_buffer_v2(env)
    assert cache.shape == (4, len(DR_NOMINAL_V2)) and CRITIC_DIM_V2 == 213
    assert cache[2, 0] == 3.0
    events.dr_parameters(env)[2, 7] = 0.5
    assert cache[2, 7] == 0.5
    events.randomize_armature(env, torch.tensor([1, 3]), SimpleNamespace(name="robot", joint_ids=[0, 2]), (1.25, 1.25))
    value, joints, ids = writes[0]
    assert joints == [0, 2] and ids.tolist() == [1, 3]
    torch.testing.assert_close(value, nominal[[1, 3]][:, [0, 2]] * 1.25)
    torch.testing.assert_close(cache[:, 12], torch.tensor([1.0, 1.25, 1.0, 1.25]))
    torch.testing.assert_close(observations.dr_parameters_v2(env)[:, 10:12],
                               torch.tensor([[0.3, 0.05]]).expand(4, -1))
    robot.actuators["b"]._coulomb_friction[0] = 0.8
    assert observations.dr_parameters_v2(env)[0, 10] == pytest.approx(0.5)


def test_amp_state_is_invariant_to_global_xy_and_yaw():
    rng = torch.Generator().manual_seed(214)
    q, qdot = (torch.randn(7, JOINT_DIM, generator=rng) for _ in range(2))
    root, lin, ang = (torch.randn(7, 3, generator=rng) for _ in range(3))
    quat = torch.nn.functional.normalize(torch.randn(7, 4, generator=rng), dim=1)
    keys = torch.randn(7, len(AMP_KEY_BODIES), 3, generator=rng)
    ground = torch.linspace(-0.3, 0.4, len(root))
    ref = build_amp_state_77(q, qdot, root, quat, lin, ang, keys, ground)
    theta = -1.234
    c, s = math.cos(theta), math.sin(theta)
    rot = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    half_c, half_s = math.cos(theta / 2), math.sin(theta / 2)
    w, x, y, z = quat.unbind(dim=1)
    transformed_quat = torch.stack((half_c * w - half_s * z, half_c * x - half_s * y,
                                    half_c * y + half_s * x, half_c * z + half_s * w), dim=1)
    shift = torch.tensor([8.1, -3.8, 0.0])
    changed = build_amp_state_77(q, qdot, root @ rot.T + shift, transformed_quat,
                                 lin @ rot.T, ang @ rot.T, keys @ rot.T + shift, ground[:, None])
    assert ref.shape == (len(root), AMP_STATE_DIM) and AMP_STATE_DIM == 77
    assert (changed - ref).abs().max().item() < 1e-5
    torch.testing.assert_close(ref[:, :JOINT_DIM], q)
    torch.testing.assert_close(ref[:, JOINT_DIM:2 * JOINT_DIM], qdot)
    torch.testing.assert_close(ref[:, -1], root[:, 2] - ground)
    quarter_turn = torch.tensor([math.sqrt(0.5), 0, 0, math.sqrt(0.5)])
    torch.testing.assert_close(quat_apply_inverse_wxyz(quarter_turn, torch.tensor([0., 1., 0.])),
                               torch.tensor([1., 0., 0.]))


def test_amp_state_from_real_motion_npz():
    directory = ROOT / "logs/motion/lafan1_gmr/50hz_v2"
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        pytest.skip("cleaned LAFAN1 motion assets are not installed")
    with np.load(paths[0], allow_pickle=False) as data:
        assert data["fps"].item() == 50
        assert tuple(data["joint_names"]) == POLICY_JOINT_NAMES
        body_names = data["body_names"].tolist()
        pelvis = body_names.index("pelvis")
        keys = [body_names.index(name) for name in AMP_KEY_BODIES]
        state = build_amp_state_77(
            torch.from_numpy(data["joint_pos"]), torch.from_numpy(data["joint_vel"]),
            torch.from_numpy(data["body_pos_w"][:, pelvis]), torch.from_numpy(data["body_quat_w"][:, pelvis]),
            torch.from_numpy(data["body_lin_vel_w"][:, pelvis]), torch.from_numpy(data["body_ang_vel_w"][:, pelvis]),
            torch.from_numpy(data["body_pos_w"][:, keys]),
        )
        assert state.shape == (len(data["joint_pos"]), 77)
        assert state.isfinite().all()
        assert torch.all((state[:, -1] >= 0.55 - 1e-6) & (state[:, -1] <= 1.10))


def test_amp_observation_preserves_names_and_uses_finite_center_rays():
    observations = load_functions("observations", AMP_KEY_BODIES=AMP_KEY_BODIES, POLICY_JOINT_NAMES=POLICY_JOINT_NAMES,
                                  HEIGHT_CENTER=HEIGHT_CENTER, build_amp_state_77=build_amp_state_77)
    root = torch.tensor([[1.0, 2.0, 0.9], [3.0, 4.0, 0.8]])
    offsets = torch.arange(12, dtype=root.dtype).reshape(1, 4, 3).expand(2, -1, -1)
    joint_pos = torch.arange(JOINT_DIM, dtype=root.dtype).expand(2, -1)

    def find(names, expected):
        assert list(expected) == names
        return list(reversed(range(len(names)))), names

    data = SimpleNamespace(
        joint_pos=joint_pos.flip(1), joint_vel=-joint_pos.flip(1), root_link_pos_w=root,
        root_link_quat_w=torch.tensor([[1., 0, 0, 0]]).expand(2, -1),
        root_link_lin_vel_w=torch.ones(2, 3), root_link_ang_vel_w=torch.zeros(2, 3),
        body_link_pos_w=(offsets + root[:, None, :]).flip(1),
    )
    robot = SimpleNamespace(
        data=data,
        find_joints=lambda names, preserve_order: find(names, POLICY_JOINT_NAMES),
        find_bodies=lambda names, preserve_order: find(names, AMP_KEY_BODIES),
    )
    hits = torch.zeros(2, HEIGHT_CENTER + 1, 3)
    hits[:, HEIGHT_CENTER, 2] = torch.tensor([0.2, torch.inf])

    class Scene(dict):
        sensors = {"height_scanner": SimpleNamespace(data=SimpleNamespace(ray_hits_w=hits))}

    env = SimpleNamespace(device="cpu", scene=Scene(robot=robot))
    cfg = SimpleNamespace(name="robot")
    state = observations.amp_state_77(env, cfg, cfg)
    torch.testing.assert_close(state[:, :JOINT_DIM], joint_pos)
    torch.testing.assert_close(state[:, 2 * JOINT_DIM:2 * JOINT_DIM + 12], offsets.flatten(1))
    torch.testing.assert_close(state[:, -1], torch.tensor([0.7, 0.8]))
    env.scene.sensors = {}
    torch.testing.assert_close(observations.amp_state_77(env, cfg, cfg)[:, -1], root[:, 2])
