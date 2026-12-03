"""CPU tests for the actor boundary, estimator PPO and deployable ONNX."""

import ast
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import xml.etree.ElementTree as ET

import gymnasium as gym
import pytest
import torch
from tensordict import TensorDict

from g1_locomotion.algos.estimator_actor_critic import EstimatorActorCritic, latest_frames
from g1_locomotion.algos.estimator_runner import EstimatorRunner
from g1_locomotion.algos.symmetry import mirror_actions, mirror_policy
from g1_locomotion.contracts import (
    COMMAND_AXES, COMMAND_MAX, CRITIC_DIM, HISTORY, JOINT_DIM, LATEST_DIM,
    POLICY_DIM, POLICY_JOINT_NAMES, POLICY_TERMS, SDK_JOINT_NAMES,
)
from g1_locomotion.tasks import TASKS
from g1_locomotion.tasks.agent_cfg import FullAgentCfg, NoEstimatorAgentCfg, SymmetricAgentCfg
from g1_locomotion.utils.export_deploy import deploy_config, export_onnx, load_cpu_policy

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"policy": ["policy"], "critic": ["critic"]}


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


def test_static_policy_allowlist():
    tree = ast.parse((ROOT / "g1_locomotion/mdp/observations.py").read_text())
    policy_cfg = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PolicyCfg")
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


def test_isaac_cfg_limits_match_mjcf():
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
    for cfg in ns["G1_EXPLICIT_CFG"]["actuators"].values():
        assert (cfg["min_delay"], cfg["max_delay"]) == (0, 2)
        for name in cfg["joint_names_expr"]:
            assert name not in captured
            value = cfg["effort_limit_sim"]
            captured[name] = value[name] if isinstance(value, dict) else value
    motors = ET.parse(ROOT.parent / "assets/g1/g1_29dof.xml").findall("./actuator/motor")
    expected = {motor.attrib["joint"]: float(motor.attrib["ctrlrange"].split()[1]) for motor in motors}
    assert captured == expected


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

    def get_observations(self):
        return observation(self.num_envs)


@pytest.mark.parametrize("conf", [FullAgentCfg, SymmetricAgentCfg, NoEstimatorAgentCfg])
def test_runner_pinned_rsl_rollout_and_update(conf):
    torch.manual_seed(42)
    cfg = conf(num_steps_per_env=2)
    cfg.algorithm.update(num_learning_epochs=2, num_mini_batches=2)
    env = CpuEnv()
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
        assert metrics["symmetry"] > 0
        assert torch.equal(mirror_policy(mirror_policy(obs["policy"])), obs["policy"])
        actions = torch.randn(env.num_envs, JOINT_DIM)
        assert torch.equal(mirror_actions(mirror_actions(actions)), actions)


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
