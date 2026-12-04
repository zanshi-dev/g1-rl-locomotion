"""CPU tests for the actor boundary, estimator PPO and deployable ONNX."""

import ast
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace as NS
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np
import pytest
import torch
from tensordict import TensorDict

from g1_locomotion.algos.estimator_actor_critic import EstimatorActorCritic, latest_frames
from g1_locomotion.algos.estimator_runner import EstimatorRunner
from g1_locomotion.contracts import (
    COMMAND_AXES, COMMAND_MAX, CRITIC_DIM, DR_NOMINAL, HISTORY, JOINT_DIM, LATEST_DIM,
    POLICY_DIM, POLICY_JOINT_NAMES, POLICY_TERMS, SDK_JOINT_NAMES,
)
from g1_locomotion.tasks import TASKS
from g1_locomotion.tasks.agent_cfg import FullAgentCfg, NoEstimatorAgentCfg, SymmetricAgentCfg
from g1_locomotion.utils.export_deploy import deploy_config, export_onnx, load_cpu_policy

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"policy": ["policy"], "critic": ["critic"]}
ROUGH_CFG = ROOT / "g1_locomotion/tasks/rough_env_cfg.py"
ABLATION_CFG = ROOT / "g1_locomotion/tasks/ablation_cfgs.py"
MJCF = ROOT.parent / "assets/g1/g1_29dof.xml"


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old_threads)


def observation(n=8):
    return TensorDict({"policy": torch.randn(n, POLICY_DIM),
                       "critic": torch.randn(n, CRITIC_DIM),
                       "estimator_gt": torch.randn(n, 3)}, batch_size=[n])


def make_model(obs):
    return EstimatorActorCritic(obs, GROUPS, JOINT_DIM)


def class_cfg(path, name):
    tree = ast.parse(path.read_text())
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)


@pytest.fixture(scope="module")
def rough_timing():
    # 执行真实 __post_init__，用最少的配置对象替代 Isaac Sim。
    method = next(node for node in class_cfg(ROUGH_CFG, "RoughEnvCfg").body
                  if isinstance(node, ast.FunctionDef) and node.name == "__post_init__")
    ns = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(ROUGH_CFG), "exec"), ns)
    cfg = NS(sim=NS(physx=NS()), scene=NS(terrain=NS(physics_material=None), contact_forces=NS(),
             height_scanner=NS(), left_foot_scan=NS(), right_foot_scan=NS()))
    ns["__post_init__"](cfg)
    return cfg


def test_static_policy_allowlist():
    policy_cfg = class_cfg(ROOT / "g1_locomotion/mdp/observations.py", "PolicyCfg")
    allowed = {
        "base_ang_vel": "base_ang_vel", "projected_gravity": "projected_gravity",
        "velocity_commands": "generated_commands", "joint_pos_rel": "joint_pos_rel",
        "joint_vel_rel": "joint_vel_rel", "last_action": "last_action",
    }
    terms = {}
    for statement in policy_cfg.body:
        if isinstance(statement, ast.FunctionDef):
            assert statement.name == "__post_init__"
            continue
        assert isinstance(statement, ast.Assign) and len(statement.targets) == 1
        name = statement.targets[0].id
        call = statement.value
        assert ast.unparse(call.func) == "ObservationTermCfg"
        kwargs = {keyword.arg: keyword.value for keyword in call.keywords}
        assert kwargs.keys() <= {"func", "scale", "noise", "params"}
        func = kwargs["func"]
        assert isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "mdp"
        terms[name] = func.attr
        if name == "velocity_commands":
            assert ast.literal_eval(kwargs["params"]) == {"command_name": "base_velocity"}
        elif name in {"joint_pos_rel", "joint_vel_rel"}:
            assert ast.unparse(kwargs["params"]) == "{'asset_cfg': policy_joints()}"
        else:
            assert "params" not in kwargs
    assert terms == allowed
    assert tuple(terms) == tuple(name for name, _, _ in POLICY_TERMS)


def test_isaac_cfg_limits_match_mjcf(rough_timing):
    # 读取纯数据配置，不启动仿真；实际 limit 值逐关节与 MuJoCo ctrlrange 对比。
    path = ROOT / "g1_locomotion/assets/g1_explicit.py"
    tree = ast.parse(path.read_text())
    captured = {}

    class FakeConfig:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return kwargs

    ns = {"os": __import__("os"), "Path": Path, "SDK_JOINT_NAMES": SDK_JOINT_NAMES,
          "sim_utils": FakeConfig(), "ArticulationCfg": FakeConfig(),
          "DelayedPDActuatorCfg": FakeConfig()}
    body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    # UnitreeUrdfFileCfg 的参考值。测试可在没有本地 .ref_api 的检出中运行。
    assert ns["G1_EXPLICIT_CFG"]["spawn"]["articulation_props"] == {
        "enabled_self_collisions": True, "solver_position_iteration_count": 8,
        "solver_velocity_iteration_count": 4,
    }
    events = ast.parse((ROOT / "g1_locomotion/mdp/events.py").read_text())
    gain_range = next(ast.literal_eval(node.value) for node in events.body if isinstance(node, ast.Assign)
                      and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "PD_GAIN_SCALE_RANGE")

    def per_joint(cfg, field, joint):
        value = cfg[field]
        return value[joint] if isinstance(value, dict) else value

    for cfg in ns["G1_EXPLICIT_CFG"]["actuators"].values():
        assert (cfg["min_delay"], cfg["max_delay"]) == (0, 2)
        for name in cfg["joint_names_expr"]:
            assert name not in captured
            captured[name] = per_joint(cfg, "effort_limit_sim", name)
            armature = per_joint(cfg, "armature", name)
            kd = per_joint(cfg, "damping", name)
            assert armature >= 0.01, name
            assert kd * max(gain_range) * rough_timing.sim.dt / armature < 2.0, name
    motors = ET.parse(MJCF).findall("./actuator/motor")
    expected = {motor.attrib["joint"]: float(motor.attrib["ctrlrange"].split()[1]) for motor in motors}
    assert captured == expected


def test_sensor_timing_and_dr_modes(rough_timing):
    cfg = rough_timing
    assert cfg.sim.dt == 0.005 and cfg.decimation == 4
    assert cfg.sim.dt * cfg.decimation == 0.02
    assert cfg.scene.height_scanner.update_period == 0.02
    assert cfg.scene.left_foot_scan.update_period == cfg.scene.right_foot_scan.update_period == 0.02
    assert cfg.scene.contact_forces.update_period == 0.005
    assert cfg.scene.contact_forces.history_length == 4

    modes = {}
    for term in class_cfg(ROUGH_CFG, "EventsCfg").body:
        kwargs = {keyword.arg: keyword.value for keyword in term.value.keywords}
        modes[ast.unparse(kwargs["func"])] = ast.literal_eval(kwargs["mode"])
    assert modes == {
        "events.randomize_payload": "startup", "events.randomize_friction": "startup",
        "core.reset_root_state_uniform": "reset", "core.reset_joints_by_scale": "reset",
        "events.randomize_pd_gains": "reset", "events.push_velocity": "interval",
    }


def test_reset_ranges_and_env_ablations():
    terms = {node.targets[0].id: node.value for node in class_cfg(ROUGH_CFG, "EventsCfg").body}

    def event_params(name):
        return ast.literal_eval(next(keyword.value for keyword in terms[name].keywords if keyword.arg == "params"))

    assert event_params("reset_base")["pose_range"] == {
        "x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14),
    }
    assert event_params("reset_robot_joints")["position_range"] == (0.9, 1.1)

    class RoughEnvCfg:
        def __post_init__(self):
            self.observations = NS(policy=object(), critic=object(), estimator_gt=object())
            self.events = NS(reset_robot_joints=NS(params=event_params("reset_robot_joints")))

    ns = {"configclass": lambda cls: cls, "RoughEnvCfg": RoughEnvCfg}
    classes = [class_cfg(ABLATION_CFG, name) for name in ("SymmetricEnvCfg", "NoDREnvCfg")]
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(ABLATION_CFG), "exec"), ns)
    symmetric = ns["SymmetricEnvCfg"]()
    symmetric.__post_init__()
    assert symmetric.observations.policy is not None
    assert symmetric.observations.critic is symmetric.observations.estimator_gt is None
    assert symmetric.events.reset_robot_joints.params["position_range"] == (0.9, 1.1)
    no_dr = ns["NoDREnvCfg"]()
    no_dr.__post_init__()
    assert no_dr.events.reset_robot_joints.params["position_range"] == (1.0, 1.0)


def test_push_velocity_is_horizontal_and_cache_matches():
    path = ROOT / "g1_locomotion/mdp/events.py"
    funcs = [node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)
             and node.name in {"dr_parameters", "push_velocity"}]
    # 模拟倾斜根姿态下只有 90° yaw 生效的 Isaac Lab 旋转接口。
    yaw_and_roll = torch.tensor([[0.5, 0.5, 0.5, 0.5]]).repeat(4, 1)
    ids = torch.tensor([1, 3])

    def rotate_yaw(quats, delta):
        assert torch.equal(quats, yaw_and_roll[ids])
        return torch.stack((-delta[:, 1], delta[:, 0], delta[:, 2]), dim=-1)

    ns = {"torch": torch, "DR_NOMINAL": DR_NOMINAL, "SceneEntityCfg": NS, "quat_apply_yaw": rotate_yaw}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), ns)
    before = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    written = {}

    def write(velocity, env_ids):
        written.update(velocity=velocity, ids=env_ids)

    asset = NS(data=NS(root_vel_w=before, root_quat_w=yaw_and_roll), write_root_velocity_to_sim=write)
    env = NS(scene={"robot": asset}, device="cpu", num_envs=4)
    ns["push_velocity"](env, ids, NS(name="robot"))
    delta = env.g1_dr_parameters[ids, 7:10]
    assert torch.equal(written["ids"], ids)
    assert torch.equal(written["velocity"][:, 2:], before[ids, 2:])
    assert torch.equal(delta[:, 2], torch.zeros(2))
    assert torch.all(delta[:, :2].abs() <= 0.5)
    assert delta[:, :2].abs().sum() > 0
    torch.testing.assert_close(written["velocity"][:, :2], before[ids, :2] + rotate_yaw(yaw_and_roll[ids], delta)[:, :2])
    assert torch.equal(env.g1_dr_parameters[[0, 2], 7:10], torch.zeros(2, 3))


def test_pyramid_ramp_faces_slope_and_spawn():
    tree = ast.parse(ROUGH_CFG.read_text())
    ramp = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "pyramid_ramp")
    ns = {"trimesh": NS(Trimesh=NS), "np": np}
    exec(compile(ast.Module(body=[ramp], type_ignores=[]), str(ROUGH_CFG), "exec"), ns)
    limit = np.deg2rad(18.0)
    for inverted in (False, True):
        cfg = NS(size=(8.0, 8.0), platform_width=2.0, border_width=0.25,
                 slope_range=(0.0, np.tan(limit)), inverted=inverted)
        (mesh,), origin = ns["pyramid_ramp"](1.0, cfg)
        triangles = np.asarray(mesh.vertices)[mesh.faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        assert np.all(normals[:, 2] > 0.0)
        angles = np.arctan2(np.linalg.norm(normals[:, :2], axis=1), normals[:, 2])
        assert angles.max() == pytest.approx(limit)
        assert len(mesh.faces) == 18
        assert np.all(triangles[-2:, :, 2] == origin[2])
        assert (origin[2] < 0) == inverted


def test_rough_regularization_reward_selections():
    expected = {
        "joint_deviation_arms": (-0.1, {name for name in SDK_JOINT_NAMES
                                       if any(part in name for part in ("shoulder", "elbow", "wrist"))}),
        "joint_deviation_waists": (-1.0, {name for name in SDK_JOINT_NAMES if name.startswith("waist_")}),
        "joint_deviation_hip_roll_yaw": (-1.0, {name for name in SDK_JOINT_NAMES
                                              if name.endswith(("hip_roll_joint", "hip_yaw_joint"))}),
        "undesired_contacts": (-1.0, None),
    }
    core = NS(joint_deviation_l1=object(), undesired_contacts=object())
    ns = {"core": core, "RewardTermCfg": NS, "SceneEntityCfg": lambda name, **kwargs: NS(name=name, **kwargs)}
    assignments = [node for node in class_cfg(ROUGH_CFG, "RewardsCfg").body
                   if isinstance(node, ast.Assign) and node.targets[0].id in expected]
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(ROUGH_CFG), "exec"), ns)

    def select(patterns, names):
        return {name for name in names if any(re.fullmatch(pattern, name) for pattern in patterns)}

    for name, (weight, joints) in expected.items():
        term = ns[name]
        assert term.weight == weight
        if joints is not None:
            assert term.func is core.joint_deviation_l1
            assert select(term.params["asset_cfg"].joint_names, SDK_JOINT_NAMES) == joints
        else:
            assert term.func is core.undesired_contacts and term.params["threshold"] == 1.0
            bodies = {body.attrib["name"] for body in ET.parse(MJCF).findall("./worldbody//body")}
            sensor = term.params["sensor_cfg"]
            assert sensor.name == "contact_forces"
            assert select(sensor.body_names, bodies) == {name for name in bodies if "_ankle_" not in name}
            assert select(sensor.body_names, {"left_foot_link", "right_foot_link"}) == set()


def test_actor_zero_privilege():
    obs = observation()
    policy = make_model(obs)
    original = policy.act_inference(obs)
    stripped = {"policy": obs["policy"]}
    changed = TensorDict({"policy": obs["policy"], "critic": obs["critic"] + 2000.0,
                          "estimator_gt": obs["estimator_gt"] - 2000.0}, batch_size=obs.batch_size)
    torch.testing.assert_close(original, policy.act_inference(stripped), atol=0.0, rtol=0.0)
    torch.testing.assert_close(original, policy.act_inference(changed), atol=0.0, rtol=0.0)
    assert not torch.equal(policy.evaluate(obs), policy.evaluate(changed))
    with pytest.raises(ValueError, match="isolated"):
        EstimatorActorCritic(obs, {"policy": ["policy", "critic"], "critic": ["critic"]}, JOINT_DIM)


def test_term_major_latest_frames():
    obs = torch.arange(POLICY_DIM).unsqueeze(0)
    expected = torch.cat((torch.arange(12, 15), torch.arange(27, 30), torch.arange(42, 45),
                          torch.arange(161, 190), torch.arange(306, 335), torch.arange(451, 480)))
    actual = latest_frames(obs)
    assert actual.shape == (1, LATEST_DIM)
    assert torch.equal(actual[0], expected)
    assert sum(width * HISTORY for _, width, _ in POLICY_TERMS) == POLICY_DIM


def test_registry_and_deploy_joint_index_spaces():
    assert set(TASKS) == {"Full", "NoEstimator", "Symmetric", "NoDR", "NoClearance", "FlatDebug"}
    for variant in TASKS:
        spec = gym.spec(f"G1-Locomotion-Rough-{variant}-v0")
        assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
        assert spec.kwargs["rsl_rl_cfg_entry_point"].startswith("g1_locomotion.tasks.agent_cfg:")

    # 反转仿真排列。实际导出仍须同时恢复 SDK 序 gains 和 Policy 序默认姿态。
    sim_order = tuple(reversed(SDK_JOINT_NAMES))
    positions = torch.arange(JOINT_DIM).unsqueeze(0).float()
    offset = positions[:, [sim_order.index(name) for name in POLICY_JOINT_NAMES]]
    env = NS(
        scene={"robot": NS(joint_names=sim_order, data=NS(default_joint_pos=positions,
               default_joint_stiffness=100 + positions, default_joint_damping=200 + positions))},
        action_manager=NS(get_term=lambda _: NS(_joint_names=list(POLICY_JOINT_NAMES), _offset=offset,
                                               _scale=0.25, cfg=NS(clip=None))),
        observation_manager=NS(
            active_terms={"policy": [name for name, _, _ in POLICY_TERMS]},
            _group_obs_term_cfgs={"policy": [
                NS(scale=torch.tensor(scale), history_length=HISTORY, flatten_history_dim=True, clip=None)
                for _, _, scale in POLICY_TERMS
            ]},
        ),
        command_manager=NS(get_term=lambda _: NS(cfg=NS(limit_ranges=NS(**dict(zip(COMMAND_AXES, COMMAND_MAX)))))),
        step_dt=0.02,
    )
    cfg = deploy_config(env)
    assert cfg["joint_names"] == list(SDK_JOINT_NAMES)
    assert tuple(cfg["joint_names"][s] for s in cfg["joint_ids_map"]) == POLICY_JOINT_NAMES
    assert cfg["stiffness"] == list(range(128, 99, -1))
    assert cfg["damping"] == list(range(228, 199, -1))
    assert cfg["default_joint_pos"] == [sim_order.index(name) for name in POLICY_JOINT_NAMES]
    assert cfg["actions"]["JointPositionAction"]["offset"] == cfg["default_joint_pos"]
    assert sum(len(term["scale"]) * term["history_length"] for term in cfg["observations"].values()) == 480


def test_estimator_gradients():
    obs = observation()
    policy = make_model(obs)
    mean, _ = policy.actor_and_velocity(obs["policy"])
    mean.square().mean().backward()
    assert policy.vel_head.weight.grad is None
    assert policy.encoder[0].weight.grad.norm() > 0
    assert policy.latent_head.weight.grad.norm() > 0
    assert next(policy.critic.parameters()).grad is None
    policy.zero_grad(set_to_none=True)
    _, velocity = policy.actor_and_velocity(obs["policy"])
    (velocity - obs["estimator_gt"]).square().mean().backward()
    assert policy.vel_head.weight.grad.norm() > 0
    assert policy.encoder[0].weight.grad.norm() > 0
    assert policy.latent_head.weight.grad is None


class CpuEnv:
    num_envs = 8
    num_actions = JOINT_DIM

    def __init__(self, symmetric=False):
        self.symmetric = symmetric

    def get_observations(self):
        obs = observation(self.num_envs)
        return obs.select("policy") if self.symmetric else obs


@pytest.mark.parametrize("conf", [FullAgentCfg, SymmetricAgentCfg, NoEstimatorAgentCfg])
def test_runner_pinned_rsl_rollout_and_update(conf, tmp_path):
    torch.manual_seed(42)
    cfg = conf(num_steps_per_env=2)
    cfg.algorithm.update(num_learning_epochs=2, num_mini_batches=2)
    env = CpuEnv(symmetric=conf is SymmetricAgentCfg)
    runner = EstimatorRunner(env, cfg.to_dict())
    alg = runner.alg
    estimator = isinstance(alg.policy, EstimatorActorCritic)
    if estimator:
        initial = alg.policy.vel_head.weight.detach().clone()
    obs = env.get_observations()
    for _ in range(cfg.num_steps_per_env):
        with torch.inference_mode():
            alg.act(obs)
            obs = env.get_observations()
            alg.process_env_step(obs, torch.ones(env.num_envs), torch.zeros(env.num_envs), {})
    with torch.inference_mode():
        alg.compute_returns(obs)
    metrics = alg.update()
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    if estimator:
        assert not torch.equal(alg.policy.vel_head.weight, initial)
        assert metrics["estimator_vel_mse"] > 0
        rmse = sum(metrics[f"vel_est_rmse_{axis}"] ** 2 for axis in "xyz") / 3
        assert metrics["estimator_vel_mse"] == pytest.approx(rmse)
    else:
        assert "estimator_vel_mse" not in metrics
    if conf is SymmetricAgentCfg:
        control = NoEstimatorAgentCfg(num_steps_per_env=2)
        control.algorithm.update(num_learning_epochs=2, num_mini_batches=2)
        assert cfg.to_dict() == {**control.to_dict(), "obs_groups": {"policy": ["policy"], "critic": ["policy"]}}
        assert not estimator and alg.symmetry is None and "symmetry" not in metrics
        assert set(obs.keys()) == {"policy"}
        assert runner.export_config["critic_dim"] == POLICY_DIM
        assert torch.equal(alg.policy.get_actor_obs(obs), alg.policy.get_critic_obs(obs))
        checkpoint = tmp_path / "model_symmetric.pt"
        torch.save({"model_state_dict": alg.policy.state_dict(), "infos": {"g1_export": runner.export_config}}, checkpoint)
        loaded = load_cpu_policy(checkpoint)
        torch.testing.assert_close(loaded.evaluate(obs), alg.policy.evaluate(obs))
        torch.testing.assert_close(loaded.act_inference(obs), alg.policy.act_inference(obs))


def test_onnx_export_and_checkpoint(tmp_path):
    torch.manual_seed(9)
    obs = observation()
    cfg = FullAgentCfg().policy
    kwargs = {k: v for k, v in cfg.items() if k != "class_name"}
    kwargs["actor_obs_normalization"] = True
    policy = EstimatorActorCritic(obs, GROUPS, JOINT_DIM, **kwargs)
    policy.update_normalization(obs)
    checkpoint = tmp_path / "model_10.pt"
    torch.save({"model_state_dict": policy.state_dict(), "infos": {"g1_export": {
        "policy_class": cfg["class_name"], "critic_dim": CRITIC_DIM, "policy_kwargs": kwargs,
    }}}, checkpoint)
    loaded = load_cpu_policy(checkpoint)
    torch.testing.assert_close(loaded.act_inference(obs), policy.act_inference(obs))
    assert export_onnx(loaded, tmp_path / "policy.onnx") < 1e-5
    assert not list(tmp_path.glob("*.data"))
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/export_onnx.py"), str(checkpoint),
         "--output", str(tmp_path / "cli/policy.onnx")],
        check=True, capture_output=True, text=True,
    )
    assert "max_abs_diff=" in result.stdout
    assert (tmp_path / "cli/policy.onnx").is_file()
