"""CPU tests for Step A2 symmetry, BaselineV2 and the deployment envelope."""

import ast
import math
import os
from pathlib import Path
from types import SimpleNamespace as NS

import gymnasium as gym
import onnx
import pytest
import torch
import yaml
from tensordict import TensorDict

from g1_locomotion.algos.estimator_actor_critic import latest_frames
from g1_locomotion.algos.estimator_runner import EstimatorRunner
from g1_locomotion.contracts import (
    AMP_STATE_DIM, COMMAND_AXES, COMMAND_MAX, COMMAND_MAX_V2, CRITIC_DIM, CRITIC_DIM_V2,
    DR_MIRROR_NEGATE_INDICES, HEIGHT_DIM, HEIGHT_SHAPE, HISTORY, JOINT_DIM, LATEST_DIM,
    POLICY_DIM, POLICY_JOINT_NAMES, POLICY_TERMS, SDK_JOINT_NAMES,
)
from g1_locomotion.mdp.symmetry_g1 import (
    mirror_actions, mirror_amp_state_77, mirror_critic_obs, mirror_estimator_gt, mirror_height_scan,
    mirror_latest, mirror_obs_td, mirror_policy_obs,
)
from g1_locomotion.tasks.agent_cfg import RoughBaselineV2RunnerCfg
from g1_locomotion.utils.export_deploy import deploy_config, export_onnx, load_cpu_policy

TRAINING = Path(__file__).resolve().parents[1]
PACKAGE = TRAINING / "g1_locomotion"


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old_threads)


@pytest.mark.parametrize("mirror,width", [
    (mirror_policy_obs, POLICY_DIM), (mirror_critic_obs, CRITIC_DIM), (mirror_critic_obs, CRITIC_DIM_V2),
    (mirror_estimator_gt, 3), (mirror_actions, JOINT_DIM), (mirror_amp_state_77, AMP_STATE_DIM),
])
def test_exact_tensor_involution(mirror, width):
    obs = torch.linspace(-3, 5, 24 * width).reshape(2, 3, 4, width)
    assert torch.equal(mirror(mirror(obs)), obs)
    assert torch.equal(mirror(obs[0, 0, 0]), mirror(obs)[0, 0, 0])


def test_tensordict_involution_and_latest_commutation():
    rng = torch.Generator().manual_seed(7)
    obs = TensorDict({name: torch.randn(2, 3, width, generator=rng)
                      for name, width in (("policy", POLICY_DIM), ("critic", CRITIC_DIM_V2), ("estimator_gt", 3),
                                          ("amp", AMP_STATE_DIM), ("unknown", 2))}, batch_size=[2, 3])
    mirrored = mirror_obs_td(obs)
    assert mirrored.batch_size == obs.batch_size
    assert torch.equal(latest_frames(mirrored["policy"]), mirror_latest(latest_frames(obs["policy"])))
    assert torch.equal(mirrored["unknown"], obs["unknown"])
    assert torch.equal(mirrored["amp"], mirror_amp_state_77(obs["amp"]))
    twice = mirror_obs_td(mirrored)
    for name in obs.keys():
        assert torch.equal(twice[name], obs[name])
    assert mirror_obs_td(obs.select("policy")).batch_size == obs.batch_size


@pytest.mark.parametrize("ordering", ["xy", "yx"])
def test_height_scan_reflects_actual_grid_coordinates(ordering):
    # 与 Isaac Lab v2.3 GridPattern 使用同一 arange、meshgrid 和 flatten 顺序。
    x = torch.arange(-0.5, 0.5 + 1e-9, 0.1, dtype=torch.float64)
    y = torch.arange(-0.4, 0.4 + 1e-9, 0.1, dtype=torch.float64)
    assert (x.numel(), y.numel()) == HEIGHT_SHAPE
    xx, yy = torch.meshgrid(x, y, indexing="xy" if ordering == "xy" else "ij")
    field = lambda a, b: a + 3 * b + 7 * a * b + b.square()
    torch.testing.assert_close(mirror_height_scan(field(xx, yy).flatten(), ordering),
                               field(xx, -yy).flatten(), rtol=0, atol=1e-14)
    # 分辨率格点的数值编号只有整数，另外验证逐元素严格相等。
    nx, ny = (axis.mul(10).round() for axis in (xx, yy))
    assert torch.equal(mirror_height_scan(field(nx, ny).flatten(), ordering), field(nx, -ny).flatten())
    width = CRITIC_DIM if ordering == "yx" else CRITIC_DIM_V2
    start = LATEST_DIM + 3 + 2
    critic = torch.arange(width, dtype=xx.dtype)
    critic[start:start + HEIGHT_DIM] = field(nx, ny).flatten()
    actual = mirror_critic_obs(critic)
    assert torch.equal(actual[start:start + HEIGHT_DIM], field(nx, -ny).flatten())
    assert torch.equal(actual[LATEST_DIM + 3:start], critic[LATEST_DIM + 3:start].flip((-1,)))
    dr = critic[start + HEIGHT_DIM:].clone()
    dr[list(DR_MIRROR_NEGATE_INDICES)] *= -1
    assert torch.equal(actual[start + HEIGHT_DIM:], dr)


def class_node(path, name):
    return next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef) and node.name == name)


def assignment(node, name):
    for entry in node.body:
        if isinstance(entry, ast.Assign) and isinstance(entry.targets[0], ast.Name) and entry.targets[0].id == name:
            return entry.value
        if isinstance(entry, ast.AnnAssign) and isinstance(entry.target, ast.Name) and entry.target.id == name:
            return entry.value
    raise AssertionError(f"{node.name}.{name} missing")


def post_init_assignments(node):
    method = next(entry for entry in node.body if isinstance(entry, ast.FunctionDef) and entry.name == "__post_init__")
    return {ast.unparse(entry.targets[0]): entry.value for entry in method.body if isinstance(entry, ast.Assign)}


def test_baseline_v2_registered_and_wired():
    rough = PACKAGE / "tasks/rough_env_cfg.py"
    v2 = PACKAGE / "tasks/v2_cfgs.py"
    scene = class_node(rough, "LocomotionV2SceneCfg")
    pattern = post_init_assignments(scene)["self.height_scanner.pattern_cfg"]
    assert ast.unparse(pattern.func) == "patterns.GridPatternCfg"
    assert {k.arg: ast.literal_eval(k.value) for k in pattern.keywords} == {
        "size": (1.0, 0.8), "resolution": 0.1, "ordering": "xy",
    }
    legacy = assignment(class_node(rough, "LocomotionSceneCfg"), "height_scanner")
    assert ast.unparse(next(k.value for k in legacy.keywords if k.arg == "pattern_cfg")) == (
        "PatternBaseCfg(func=observations.terrain_scan_pattern)"
    )
    legacy_pattern = next(n for n in ast.parse((PACKAGE / "mdp/observations.py").read_text()).body
                          if isinstance(n, ast.FunctionDef) and n.name == "terrain_scan_pattern")
    grid = next(n for n in ast.walk(legacy_pattern) if isinstance(n, ast.Call) and ast.unparse(n.func) == "torch.meshgrid")
    assert {k.arg: ast.literal_eval(k.value) for k in grid.keywords} == {"indexing": "ij"}

    spec = gym.spec("G1-Locomotion-Rough-BaselineV2-v0")
    assert spec.kwargs == {
        "env_cfg_entry_point": "g1_locomotion.tasks.v2_cfgs:RoughBaselineV2EnvCfg",
        "rsl_rl_cfg_entry_point": "g1_locomotion.tasks.agent_cfg:RoughBaselineV2RunnerCfg",
    }
    cfg = RoughBaselineV2RunnerCfg()
    assert cfg.max_iterations == 3500
    assert cfg.algorithm["symmetry_cfg"] == {
        "use_data_augmentation": True, "use_mirror_loss": True, "mirror_loss_coeff": 0.5,
    }
    rewards = class_node(v2, "RewardsV2Cfg")
    terms = ("track_ang_vel_z", "joint_deviation_hip_roll_yaw", "joint_deviation_waists")
    weights = post_init_assignments(rewards)
    assert [ast.literal_eval(weights[f"self.{name}.weight"]) for name in terms] == [1.25, -0.25, -0.25]
    assert ast.unparse(rewards.bases[0]) == "RewardsCfg"
    assert ast.literal_eval(weights["self.track_ang_vel_z.params['std']"]) == 0.70
    events = assignment(class_node(v2, "EventsV2Cfg"), "randomize_armature")
    assert {k.arg: ast.unparse(k.value) for k in events.keywords} == {
        "func": "events.randomize_armature", "mode": "'startup'",
        "params": "{'asset_cfg': SceneEntityCfg('robot'), 'scale_range': (0.85, 1.35)}",
    }
    amp_groups = class_node(v2, "ObservationsV2Cfg")
    assert [node.target.id for node in amp_groups.body] == ["policy", "critic", "estimator_gt"]


class CpuEnv:
    num_envs = 4
    num_actions = JOINT_DIM

    def get_observations(self):
        return TensorDict({name: torch.randn(self.num_envs, width)
                           for name, width in (("policy", POLICY_DIM), ("critic", CRITIC_DIM_V2), ("estimator_gt", 3))},
                          batch_size=[self.num_envs])


@pytest.mark.parametrize("augment", [True, False])
def test_runner_v2_symmetric_update_kl_and_onnx(monkeypatch, tmp_path, augment):
    torch.manual_seed(42)
    cfg = RoughBaselineV2RunnerCfg(num_steps_per_env=2)
    cfg.policy.update(actor_hidden_dims=[32, 16], critic_hidden_dims=[32, 16])
    cfg.algorithm.update(num_learning_epochs=2, num_mini_batches=2)
    cfg.algorithm["symmetry_cfg"]["use_data_augmentation"] = augment
    env = CpuEnv()
    runner = EstimatorRunner(env, cfg.to_dict())
    alg = runner.alg
    obs = env.get_observations()
    for _ in range(cfg.num_steps_per_env):
        with torch.inference_mode():
            alg.act(obs)
            obs = env.get_observations()
            alg.process_env_step(obs, torch.randn(env.num_envs), torch.zeros(env.num_envs), {})
    with torch.inference_mode():
        alg.compute_returns(obs)

    original_distribution = alg.policy.update_distribution
    original_inference = alg.policy.act_inference
    original_evaluate = alg.policy.evaluate
    original_lr = alg._adapt_learning_rate
    original_generator = alg.storage.mini_batch_generator
    original_log_prob = alg.policy.get_actions_log_prob
    minibatches = []
    kl_rows = []
    forward_rows = []
    inference_rows = []
    B = env.num_envs * cfg.num_steps_per_env // cfg.algorithm["num_mini_batches"]

    def track_batches(*args, **kwargs):
        for batch in original_generator(*args, **kwargs):
            minibatches.append(batch)
            yield batch

    def asymmetric_distribution(batch):
        forward_rows.append(len(batch))
        velocity = original_distribution(batch)
        if augment:
            # 用显著不同的镜像均值检查 KL 切片，Critic 和 MSE 的 2B 仍走正常更新。
            mean = alg.policy.action_mean
            alg.policy.distribution = torch.distributions.Normal(
                torch.cat((mean[:B], mean[B:] + 3.0), dim=0), alg.policy.action_std,
            )
        return velocity

    def evaluate(batch):
        original = minibatches[-1][0]
        assert len(batch) == (2 * B if augment else B)
        if augment:
            reflected = mirror_obs_td(original)
            for key in original.keys():
                assert torch.equal(batch[key][B:], reflected[key])
        return original_evaluate(batch)

    def inspect_inference(batch):
        inference_rows.append(len(batch))
        return original_inference(batch)

    def inspect_lr(mean, std, old_mean, old_std):
        assert mean.shape == std.shape == old_mean.shape == old_std.shape == (B, JOINT_DIM)
        assert torch.equal(mean, alg.policy.action_mean[:B])
        assert torch.equal(std, alg.policy.action_std[:B])
        assert torch.equal(old_mean, minibatches[-1][6]) and torch.equal(old_std, minibatches[-1][7])
        kl_rows.append(len(mean))
        original_lr(mean, std, old_mean, old_std)

    def inspect_log_prob(actions):
        original = minibatches[-1][1]
        assert torch.equal(actions[:B], original)
        if augment:
            assert torch.equal(actions[B:], mirror_actions(original))
        return original_log_prob(actions)

    monkeypatch.setattr(alg.storage, "mini_batch_generator", track_batches)
    monkeypatch.setattr(alg.policy, "update_distribution", asymmetric_distribution)
    monkeypatch.setattr(alg.policy, "act_inference", inspect_inference)
    monkeypatch.setattr(alg.policy, "evaluate", evaluate)
    monkeypatch.setattr(alg, "_adapt_learning_rate", inspect_lr)
    monkeypatch.setattr(alg.policy, "get_actions_log_prob", inspect_log_prob)
    metrics = alg.update()
    assert kl_rows == [B] * 4
    assert forward_rows == [2 * B if augment else B] * 4
    assert inference_rows == ([] if augment else [B] * 4)
    assert all(math.isfinite(value) for value in metrics.values()) and metrics["symmetry"] > 0
    assert alg.policy.vel_head.weight.grad is not None
    assert all(p.grad is None or p.grad.isfinite().all() for p in alg.policy.parameters())
    assert runner.export_config["critic_dim"] == CRITIC_DIM_V2
    if augment:
        checkpoint, onnx_path = tmp_path / "model.pt", tmp_path / "policy.onnx"
        runner.logger_type = cfg.logger  # 上游 learn() 初始化的字段，CPU 夹具直接走 rollout/update。
        runner.save(checkpoint)
        loaded = load_cpu_policy(checkpoint)
        with torch.inference_mode():
            torch.testing.assert_close(loaded.act_inference(obs), alg.policy.act_inference(obs))
        assert export_onnx(loaded, onnx_path) < 1e-5
        graph = onnx.load(onnx_path).graph
        io = [(value.name, [dim.dim_value for dim in value.type.tensor_type.shape.dim])
              for value in [*graph.input, *graph.output]]
        assert io == [("obs", [1, POLICY_DIM]), ("actions", [1, JOINT_DIM])]


def resolved_motor_groups():
    class Config(NS):
        def replace(self, **changes):
            return Config(**(vars(self) | changes))

    class Factory:
        def __getattr__(self, name):
            return self

        def __call__(self, **values):
            return Config(**values)

    path = PACKAGE / "assets/g1_explicit.py"
    nodes = [node for node in ast.parse(path.read_text()).body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    fake = Factory()
    ns = dict(os=os, Path=Path, SDK_JOINT_NAMES=SDK_JOINT_NAMES, sim_utils=fake, ArticulationCfg=fake,
              DelayedPDActuatorCfg=fake, DelayedDCMotorActuatorCfg=fake)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return (ns[name].actuators for name in ("G1_EXPLICIT_CFG", "G1_EXPLICIT_V2_CFG"))


def make_deploy_env(groups, command_max):
    sim_names = list(reversed(POLICY_JOINT_NAMES))
    positions = torch.arange(JOINT_DIM).float().unsqueeze(0)
    by_name = {name: NS(cfg=cfg, joint_names=[j for j in sim_names if j in cfg.joint_names_expr])
               for name, cfg in reversed(list(groups.items()))}
    action = NS(_joint_names=list(POLICY_JOINT_NAMES), _offset=positions.flip((-1,)), _scale=0.25, cfg=NS(clip=None))
    terms = [NS(scale=scale, history_length=HISTORY, flatten_history_dim=True, clip=None) for _, _, scale in POLICY_TERMS]
    return NS(
        scene={"robot": NS(joint_names=sim_names, actuators=by_name, data=NS(default_joint_pos=positions,
                           default_joint_stiffness=positions + 10, default_joint_damping=positions + 20))},
        action_manager=NS(get_term=lambda _: action),
        observation_manager=NS(active_terms={"policy": [name for name, _, _ in POLICY_TERMS]},
                               _group_obs_term_cfgs={"policy": terms}),
        command_manager=NS(get_term=lambda _: NS(cfg=NS(limit_ranges=NS(**dict(zip(COMMAND_AXES, command_max)))))),
        step_dt=0.02,
    )


def test_deploy_yaml_envelope_is_atomic_finite_and_uses_sdk_order():
    v1, v2 = resolved_motor_groups()
    keys = {"velocity_limit", "saturation_effort"}
    assert not keys.intersection(deploy_config(make_deploy_env(v1, COMMAND_MAX)))
    env = make_deploy_env(v2, COMMAND_MAX_V2)
    exported = yaml.safe_load(yaml.safe_dump(deploy_config(env), sort_keys=False))
    assert exported["joint_names"] == list(SDK_JOINT_NAMES)
    expected = {joint: (group.velocity_limit, group.saturation_effort)
                for group in v2.values() for joint in group.joint_names_expr}
    for index, joint in enumerate(SDK_JOINT_NAMES):
        assert (exported["velocity_limit"][index], exported["saturation_effort"][index]) == expected[joint]
    assert tuple(tuple(exported["commands"]["base_velocity"]["ranges"][axis]) for axis in COMMAND_AXES) == COMMAND_MAX_V2
    assert keys.issubset(exported)
    assert all(len(exported[key]) == JOINT_DIM and all(math.isfinite(x) and x > 0.0 for x in exported[key])
               for key in keys)  # deploy_cpp 的包络解析契约。

    for key, invalid in (("velocity_limit", None), ("velocity_limit", math.inf), ("saturation_effort", math.nan),
                         ("saturation_effort", 0.0)):
        motor = env.scene["robot"].actuators["W4010-25"]
        saved = getattr(motor.cfg, key)
        setattr(motor.cfg, key, invalid)
        assert not keys.intersection(deploy_config(env))
        setattr(motor.cfg, key, saved)
    env.scene["robot"].actuators.pop("W4010-25")
    assert not keys.intersection(deploy_config(env))
