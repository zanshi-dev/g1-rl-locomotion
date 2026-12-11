"""CPU AMP data, replay, discriminator and checkpoint contracts."""

import math
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from tensordict import TensorDict

from g1_locomotion.algos.amp_discriminator import AMPDiscriminator, AMPReplayBuffer, RunningMeanStd
from g1_locomotion.algos.amp_motion_loader import AMPMotionLoader
from g1_locomotion.algos.estimator_amp_ppo import EstimatorAmpPPO
from g1_locomotion.algos.estimator_runner import EstimatorRunner
from g1_locomotion.contracts import (
    AMP_KEY_BODIES, AMP_STATE_DIM, CRITIC_DIM_V2, JOINT_DIM, POLICY_DIM, POLICY_JOINT_NAMES,
)
from g1_locomotion.mdp.symmetry_g1 import mirror_amp_state_77
from g1_locomotion.tasks.agent_cfg import RoughBaselineV2RunnerCfg
from g1_locomotion.utils.export_deploy import export_onnx, load_cpu_policy

ROOT = Path(__file__).resolve().parents[2]
AMP_METRICS = {"amp_disc_loss", "amp_gp_loss", "amp_expert_acc", "amp_policy_acc", "amp_style_reward"}


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def write_clip(path, offset, count, fps=50.0):
    rng = np.random.default_rng(7)
    joints = rng.permutation(JOINT_DIM)
    body_names = ("pelvis", *AMP_KEY_BODIES, "torso_link")
    bodies = rng.permutation(len(body_names))
    frame = offset + np.arange(count, dtype=np.float32)
    q = frame[:, None] + np.arange(JOINT_DIM, dtype=np.float32)
    qdot = q * -0.125
    root = np.column_stack((2.0 * frame, -frame, frame * 0.001 + 0.75))
    keys = np.arange(12, dtype=np.float32).reshape(4, 3) * 0.125
    pos = np.broadcast_to(root[:, None, :], (count, len(body_names), 3)).copy()
    pos[:, 1:5] += keys
    quat = np.zeros((count, len(body_names), 4), dtype=np.float32)
    quat[..., 0] = 1.0
    linear = np.column_stack((frame * 0.1, 0.05 * frame, frame * 0.0))
    angular = linear * -0.25
    lin = np.zeros_like(pos)
    ang = np.zeros_like(pos)
    lin[:, 0], ang[:, 0] = linear, angular
    np.savez(path, fps=np.array([fps]), joint_names=np.array(POLICY_JOINT_NAMES)[joints],
             body_names=np.array(body_names)[bodies], joint_pos=q[:, joints], joint_vel=qdot[:, joints],
             body_pos_w=pos[:, bodies], body_quat_w=quat[:, bodies],
             body_lin_vel_w=lin[:, bodies], body_ang_vel_w=ang[:, bodies])
    expected = np.column_stack((q, qdot, np.tile(keys.flatten(), (count, 1)), linear, angular, root[:, 2]))
    return torch.from_numpy(expected)


def test_motion_loader_order_boundaries_and_symmetry(tmp_path):
    second = write_clip(tmp_path / "z_second.npz", 80, 4)
    first = write_clip(tmp_path / "a_first.npz", 10, 3)
    plain = AMPMotionLoader(tmp_path, use_symmetry=False)
    expected = torch.cat((first[:-1], second[:-1]))
    expected_next = torch.cat((first[1:], second[1:]))
    assert plain.num_clips == 2 and plain.num_transitions == 5
    torch.testing.assert_close(plain.states, expected, rtol=0, atol=1e-6)
    torch.testing.assert_close(plain.next_states, expected_next, rtol=0, atol=1e-6)
    assert torch.equal(plain.next_states[:, 0] - plain.states[:, 0], torch.ones(5))
    mirrored = AMPMotionLoader(tmp_path)
    assert mirrored.num_clips == 2 and mirrored.num_transitions == 10
    assert torch.equal(mirrored.states, torch.cat((plain.states, mirror_amp_state_77(plain.states))))
    assert torch.equal(mirrored.next_states, torch.cat((plain.next_states, mirror_amp_state_77(plain.next_states))))
    states, next_states = plain.sample(64)
    assert states.shape == next_states.shape == (64, AMP_STATE_DIM)
    assert torch.equal(next_states[:, 0] - states[:, 0], torch.ones(64))


def test_motion_loader_rejects_wrong_fps_or_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="No expert motion"):
        AMPMotionLoader(tmp_path)
    write_clip(tmp_path / "wrong_rate.npz", 1, 3, fps=30)
    with pytest.raises(ValueError, match=r"wrong_rate\.npz: expected fps 50, got 30"):
        AMPMotionLoader(tmp_path)


def test_motion_loader_real_cleaned_transitions():
    directory = ROOT / "logs/motion/lafan1_gmr/50hz_v2"
    if not list(directory.glob("*.npz")):
        pytest.skip("cleaned LAFAN1 motion assets are not installed")
    loader = AMPMotionLoader(directory)
    assert loader.num_clips > 0 and loader.num_transitions > 0
    assert loader.states.shape == loader.next_states.shape == (loader.num_transitions, AMP_STATE_DIM)
    assert loader.states.isfinite().all() and loader.next_states.isfinite().all()


def test_replay_wrap_oversize_and_checkpoint_state():
    replay = AMPReplayBuffer(state_dim=1, capacity=4)
    with pytest.raises(ValueError, match="requires data"):
        replay.sample(1)
    replay.insert(torch.empty(0, 1), torch.empty(0, 1))
    assert replay.size == 0
    for first, stop in ((0, 3), (3, 5), (5, 13)):
        values = torch.arange(first, stop, dtype=torch.float32)[:, None]
        replay.insert(values, values + 100)
        assert replay.size == min(stop, replay.capacity)
        assert replay.states[:replay.size, 0].sort().values.tolist() == list(range(max(0, stop - 4), stop))
    state, next_state = replay.sample(48)
    assert (state >= 9).all() and torch.equal(next_state - state, torch.full_like(state, 100))
    restored = AMPReplayBuffer(state_dim=1, capacity=4)
    restored.load_state_dict(replay.state_dict())
    new = torch.tensor([[90.0]])
    for buffer in (replay, restored):
        buffer.insert(new, new + 1)
    assert torch.equal(restored.states, replay.states) and torch.equal(restored.next_states, replay.next_states)


def test_rms_welford_warmup_and_clamp():
    rng = torch.Generator().manual_seed(14)
    values = 12_000.0 + torch.randn(23, 2 * AMP_STATE_DIM, dtype=torch.float64, generator=rng) * 0.2
    rms = RunningMeanStd()
    rms.initialize_from_batch(values[:4])
    assert rms.count.item() == 4
    rms.update(values[4:15])
    rms.update(values[15:])
    variance, mean = torch.var_mean(values, dim=0, correction=0)
    torch.testing.assert_close(rms.mean, mean, rtol=0, atol=1e-11)
    torch.testing.assert_close(rms.var, variance, rtol=0, atol=1e-11)
    assert rms.count.item() == 23
    assert torch.equal(rms.normalize(values[:1] + 100), torch.full_like(values[:1], 10.0))
    assert torch.equal(rms.normalize(values[:1] - 100), torch.full_like(values[:1], -10.0))


def test_discriminator_rewards_and_optimizer_groups():
    disc = AMPDiscriminator(hidden_dims=(16, 8))
    s = torch.zeros(6, AMP_STATE_DIM)
    sn = torch.ones_like(s)
    disc.rms.initialize_from_batch(torch.cat((s, sn), dim=-1))
    saved = {key: value.clone() for key, value in disc.rms.state_dict().items()}
    with torch.no_grad():
        disc.logit.weight.zero_()
    for logit, expected in ((1.0, 1.0), (0.0, 0.75), (-1.0, 0.0), (10.0, 0.0)):
        with torch.no_grad():
            disc.logit.bias.fill_(logit)
        scaled, raw = disc.predict_style_reward(s, sn, 1.5, 0.02)
        assert torch.equal(raw, torch.full_like(raw, expected))
        assert torch.all((scaled >= 0) & (scaled <= 0.03))
        torch.testing.assert_close(scaled, raw * 0.03)
        assert not scaled.requires_grad
    assert all(torch.equal(value, saved[key]) for key, value in disc.rms.state_dict().items())
    groups = {id(param): group["weight_decay"] for group in disc.param_groups() for param in group["params"]}
    assert len(groups) == len(list(disc.parameters()))
    for name, param in disc.named_parameters():
        assert groups[id(param)] == (0.0 if name.endswith("bias") else 1e-2 if name.startswith("logit") else 1e-4)


@pytest.mark.parametrize("input_noise_std", [0.0, 0.20])
def test_r1_has_finite_nonzero_gradients_for_trunk_and_logit(input_noise_std):
    torch.manual_seed(21)
    disc = AMPDiscriminator(hidden_dims=(12, 8))
    s, sn, e, en = (torch.randn(16, AMP_STATE_DIM) for _ in range(4))
    inputs = (s, sn, e, en)
    params = (disc.trunk[0].weight, disc.logit.weight)
    torch.manual_seed(22)
    without_gp, metrics0 = disc.compute_loss(*inputs, gp_weight=0.0, input_noise_std=input_noise_std)
    grad0 = torch.autograd.grad(without_gp, params)
    torch.manual_seed(22)
    with_gp, metrics = disc.compute_loss(*inputs, gp_weight=10.0, input_noise_std=input_noise_std)
    grad = torch.autograd.grad(with_gp, params)
    assert metrics0["amp_gp_loss"] == 0.0
    assert metrics["amp_gp_loss"] > 0 and metrics["amp_disc_loss"] > 0
    torch.testing.assert_close(with_gp.detach(), metrics["amp_gp_loss"] + metrics["amp_disc_loss"])
    assert disc.rms.count.item() == 2 * (len(s) + len(e))
    for plain, penalized in zip(grad0, grad, strict=True):
        penalty = penalized - plain
        assert torch.isfinite(penalty).all() and penalty.norm() > 1e-6


def test_discriminator_adds_independent_noise_after_normalization(monkeypatch):
    torch.manual_seed(23)
    disc = AMPDiscriminator(hidden_dims=(12, 8))
    s, sn, e, en = (torch.randn(16, AMP_STATE_DIM) for _ in range(4))
    expert, policy = torch.cat((e, en), dim=-1), torch.cat((s, sn), dim=-1)
    clean_rms = RunningMeanStd()
    clean_rms.update(torch.cat((expert, policy)))
    original_randn_like = torch.randn_like
    noise = []

    def draw(x):
        noise.append(original_randn_like(x))
        return noise[-1]

    inputs = []
    monkeypatch.setattr(torch, "randn_like", draw)
    disc.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    disc.compute_loss(s, sn, e, en, input_noise_std=0.20)
    assert len(noise) == len(inputs) == 2
    assert not torch.equal(noise[0], noise[1])
    assert inputs[0].is_leaf and inputs[0].requires_grad
    for raw, sample, actual in zip((expert, policy), noise, inputs, strict=True):
        torch.testing.assert_close(actual, clean_rms.normalize(raw) + 0.20 * sample, rtol=0, atol=0)
    for key, value in clean_rms.state_dict().items():
        assert torch.equal(value, disc.rms.state_dict()[key])

    disc.predict_style_reward(s, sn, style_weight=2.5, step_dt=0.02)
    assert len(noise) == 2
    assert torch.equal(inputs[-1], clean_rms.normalize(policy))


class CpuEnv:
    num_envs, num_actions = 4, JOINT_DIM

    def __init__(self, amp_dim=AMP_STATE_DIM):
        self.amp_dim = amp_dim

    def get_observations(self):
        n = self.num_envs
        data = {"policy": torch.randn(n, POLICY_DIM), "critic": torch.randn(n, CRITIC_DIM_V2),
                "estimator_gt": torch.randn(n, 3)}
        if self.amp_dim is not None:
            data["amp"] = torch.randn(n, self.amp_dim)
        return TensorDict(data, batch_size=[n])


def amp_runner(motion_dir, use_amp_symmetry, env=None, **amp_overrides):
    cfg = RoughBaselineV2RunnerCfg(num_steps_per_env=2)
    cfg.policy.update(actor_hidden_dims=[24, 12], critic_hidden_dims=[24, 12])
    cfg.algorithm.update(class_name="EstimatorAmpPPO", num_learning_epochs=1, num_mini_batches=2)
    if motion_dir is not None:
        cfg.algorithm["amp_cfg"] = dict(motion_dir=str(motion_dir), use_amp_symmetry=use_amp_symmetry,
                                        disc_hidden_dims=(24, 12), disc_batch_size=6, replay_capacity=19)
        cfg.algorithm["amp_cfg"].update(amp_overrides)
    runner = EstimatorRunner(CpuEnv() if env is None else env, cfg.to_dict())
    runner.logger_type = cfg.logger  # CPU 夹具不调用会设置 logger_type 的 learn()。
    return runner


@pytest.mark.parametrize("enabled_symmetry", [True, False])
def test_amp_runner_rollout_update_resume_and_export(tmp_path, monkeypatch, enabled_symmetry):
    torch.manual_seed(9)
    write_clip(tmp_path / "a.npz", 0.1, 8)
    write_clip(tmp_path / "b.npz", 2.0, 7)
    runner = amp_runner(tmp_path, enabled_symmetry)
    alg = runner.alg
    assert alg.amp_discriminator.rms.count.item() == (26 if enabled_symmetry else 13)
    policy_before = next(alg.policy.actor.parameters()).detach().clone()
    disc_before = alg.amp_discriminator.logit.weight.detach().clone()
    raw_samples = []
    valid_sources, valid_targets = [], []
    obs = runner.env.get_observations()
    for step in range(2):
        rewards = torch.tensor([0.9, 0.7, 0.5, 0.3])
        dones = torch.tensor([False, True, step == 0, False])
        original = rewards.clone()
        with torch.inference_mode():
            alg.act(obs)
            original_amp = obs["amp"].clone()
            next_obs = runner.env.get_observations()
            next_obs["amp"][dones] = 20_000.0
            s, sn = original_amp[~dones], next_obs["amp"][~dones]
            scaled, raw = alg.amp_discriminator.predict_style_reward(s, sn, alg.style_weight, alg.step_dt)
            raw_samples.append(raw)
            valid_sources.append(s)
            valid_targets.append(sn)
            obs["amp"].fill_(19_000.0)  # 模拟仿真复用观测缓冲；act 必须缓存独立副本。
            alg.process_env_step(next_obs, rewards, dones, {})
            obs = next_obs
        assert torch.equal(rewards, original)
        stored = alg.storage.rewards[step].flatten()
        assert torch.equal(stored[dones], original[dones])
        torch.testing.assert_close(stored[~dones], original[~dones] + scaled, atol=0, rtol=0)
    with torch.inference_mode():
        alg.compute_returns(obs)
    assert alg.amp_replay.size == 5
    assert torch.equal(alg.amp_replay.states[:5], torch.cat(valid_sources))
    assert torch.equal(alg.amp_replay.next_states[:5], torch.cat(valid_targets))
    assert alg.amp_discriminator.rms.count.item() == (26 if enabled_symmetry else 13)

    original_loss = alg.amp_discriminator.compute_loss
    seen = []

    def check_batch(s, sn, e, en, gp_weight, *, input_noise_std):
        width = alg.disc_batch_size
        assert len(s) == len(e) == width * (2 if enabled_symmetry else 1)
        if enabled_symmetry:
            assert torch.equal(s[width:], mirror_amp_state_77(s[:width]))
            assert torch.equal(sn[width:], mirror_amp_state_77(sn[:width]))
        seen.append(len(s))
        assert input_noise_std == 0.0
        return original_loss(s, sn, e, en, gp_weight, input_noise_std=input_noise_std)

    monkeypatch.setattr(alg.amp_discriminator, "compute_loss", check_batch)
    metrics = alg.update()
    assert seen == ([12, 12] if enabled_symmetry else [6, 6])
    assert AMP_METRICS | {"value_function", "surrogate", "entropy", "estimator_vel_mse", "symmetry"} <= metrics.keys()
    assert all(math.isfinite(value) for value in metrics.values())
    assert metrics["amp_style_reward"] == pytest.approx(torch.cat(raw_samples).double().mean().item())
    assert torch.equal(alg._amp_style_stats, torch.zeros_like(alg._amp_style_stats))
    assert not torch.equal(next(alg.policy.actor.parameters()), policy_before)
    assert not torch.equal(alg.amp_discriminator.logit.weight, disc_before)

    checkpoint = tmp_path / "checkpoint.pt"
    runner.save(checkpoint, infos={"tag": "amp-cpu"})
    restored = amp_runner(tmp_path, enabled_symmetry)
    assert restored.load(checkpoint, map_location="cpu")["tag"] == "amp-cpu"
    other = restored.alg
    for key, value in alg.amp_discriminator.state_dict().items():
        assert torch.equal(other.amp_discriminator.state_dict()[key], value)
    assert other.amp_replay.size == alg.amp_replay.size
    assert torch.equal(other.amp_replay.states[:5], alg.amp_replay.states[:5])
    assert len(other.amp_optimizer.state) == len(alg.amp_optimizer.state) > 0
    for lhs, rhs in zip(other.amp_optimizer.state.values(), alg.amp_optimizer.state.values(), strict=True):
        for key in rhs:
            assert torch.equal(lhs[key], rhs[key])
    inputs = (*alg.amp_replay.sample(7), alg.style_weight, alg.step_dt)
    assert all(torch.equal(lhs, rhs) for lhs, rhs in zip(
        other.amp_discriminator.predict_style_reward(*inputs), alg.amp_discriminator.predict_style_reward(*inputs),
        strict=True,
    ))
    if not enabled_symmetry:
        without_optimizer = amp_runner(tmp_path, False)
        without_optimizer.load(checkpoint, load_optimizer=False, map_location="cpu")
        assert not without_optimizer.alg.amp_optimizer.state
        assert torch.equal(without_optimizer.alg.amp_discriminator.logit.weight, alg.amp_discriminator.logit.weight)
        without_amp = amp_runner(None, False, env=CpuEnv(None))
        without_amp.load(checkpoint, load_optimizer=False, map_location="cpu")
        assert without_amp.alg.amp_state_dict() is None

    loaded = load_cpu_policy(checkpoint)
    with torch.inference_mode():
        torch.testing.assert_close(loaded.act_inference(obs), alg.policy.act_inference(obs), rtol=0, atol=0)
    onnx_path = tmp_path / "policy.onnx"
    assert export_onnx(loaded, onnx_path) < 1e-5
    graph = onnx.load(onnx_path).graph
    assert [(x.name, [d.dim_value for d in x.type.tensor_type.shape.dim]) for x in [*graph.input, *graph.output]] == [
        ("obs", [1, POLICY_DIM]), ("actions", [1, JOINT_DIM]),
    ]
    names = [n.name for n in graph.node] + [x.name for x in graph.initializer]
    assert not any(token in name.lower() for name in names for token in ("discriminator", "logit", "amp", "rms"))


def test_amp_update_forwards_discriminator_noise(tmp_path, monkeypatch):
    write_clip(tmp_path / "a.npz", 0.1, 8)
    alg = amp_runner(tmp_path, False, disc_input_noise_std=0.20).alg
    s, sn = alg.amp_loader.sample(6)
    alg.amp_replay.insert(s, sn)
    original_loss = alg.amp_discriminator.compute_loss
    seen = []

    def check_noise(*args, input_noise_std):
        seen.append(input_noise_std)
        return original_loss(*args, input_noise_std=input_noise_std)

    monkeypatch.setattr(alg.amp_discriminator, "compute_loss", check_noise)
    assert alg._update_discriminator().isfinite().all()
    assert seen == [0.20]


@pytest.mark.parametrize("invalid", [-0.1, float("nan"), float("inf"), -float("inf")])
def test_discriminator_noise_std_rejects_invalid_values(tmp_path, invalid):
    disc = AMPDiscriminator(hidden_dims=(12, 8))
    batch = torch.zeros(1, AMP_STATE_DIM)
    with pytest.raises(ValueError, match="input_noise_std must be finite and nonnegative"):
        disc.compute_loss(batch, batch, batch, batch, input_noise_std=invalid)
    assert disc.rms.count.item() == 0
    with pytest.raises(ValueError, match="disc_input_noise_std must be finite and nonnegative"):
        amp_runner(tmp_path, False, disc_input_noise_std=invalid)


def test_runner_amp_validation_and_disabled_mode(tmp_path):
    for shape in (None, AMP_STATE_DIM - 1):
        with pytest.raises(ValueError, match=r"Expected amp \[num_envs, 77\]"):
            amp_runner(tmp_path, False, env=CpuEnv(shape))
    runner = amp_runner(None, False, env=CpuEnv(None))
    alg = runner.alg
    assert isinstance(alg, EstimatorAmpPPO) and not alg.amp_enabled
    assert alg.amp_state_dict() is None
    with torch.inference_mode():
        for _ in range(2):
            alg.act(runner.env.get_observations())
            obs = runner.env.get_observations()
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
        alg.compute_returns(obs)
    assert not AMP_METRICS.intersection(alg.update())
