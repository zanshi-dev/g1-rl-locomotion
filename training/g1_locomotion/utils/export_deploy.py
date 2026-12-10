"""Export the C++ deployment contract, with a simulator-free ONNX path."""

import math
from pathlib import Path
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from rsl_rl.modules import ActorCritic

from g1_locomotion.algos.estimator_actor_critic import EstimatorActorCritic, ExportableEstimatorPolicy
from g1_locomotion.contracts import (
    COMMAND_AXES, HISTORY, JOINT_DIM, JOINT_IDS_MAP, POLICY_DIM, POLICY_JOINT_NAMES,
    POLICY_TERMS, SDK_JOINT_NAMES,
)


def _obs_groups():
    return {"policy": ["policy"], "critic": ["critic"]}


def _linear_weights(weights, prefix):
    tensors = [(int(key.split(".")[1]), value) for key, value in weights.items()
               if key.startswith(prefix + ".") and key.endswith(".weight") and value.ndim == 2]
    return [value for _, value in sorted(tensors)]


def _infer_export_config(weights):
    actor, critic = _linear_weights(weights, "actor"), _linear_weights(weights, "critic")
    if not actor or not critic or actor[-1].shape[0] != JOINT_DIM:
        raise ValueError("Unrecognized RSL-RL checkpoint architecture")
    # 兼容未附带元数据的同架构 ELU checkpoint。
    return {
        "policy_class": "EstimatorActorCritic" if "vel_head.weight" in weights else "ActorCritic",
        "critic_dim": critic[0].shape[1],
        "policy_kwargs": {
            "actor_hidden_dims": [layer.shape[0] for layer in actor[:-1]],
            "critic_hidden_dims": [layer.shape[0] for layer in critic[:-1]],
            "activation": "elu",
            "noise_std_type": "log" if "log_std" in weights else "scalar",
            "actor_obs_normalization": any(key.startswith("actor_obs_normalizer.") for key in weights),
            "critic_obs_normalization": any(key.startswith("critic_obs_normalizer.") for key in weights),
        },
    }


def load_cpu_policy(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = saved["model_state_dict"]
    cfg = (saved.get("infos") or {}).get("g1_export")
    if cfg is None:
        cfg = _infer_export_config(weights)
    policy_class = {"ActorCritic": ActorCritic, "EstimatorActorCritic": EstimatorActorCritic}[cfg["policy_class"]]
    groups = cfg.get("obs_groups", _obs_groups())
    obs = {"policy": torch.zeros(1, POLICY_DIM)}
    if groups["critic"] == ["critic"]:
        obs["critic"] = torch.zeros(1, cfg["critic_dim"])
    policy = policy_class(obs, groups, JOINT_DIM, **cfg["policy_kwargs"])
    policy.load_state_dict(weights)
    return policy.eval()


def verify_onnx(exportable, path, tolerance=1e-5):
    graph = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(graph)
    if any(item.data_location == onnx.TensorProto.EXTERNAL for item in graph.graph.initializer):
        raise ValueError("ONNX weights must be embedded in a single file")
    if not any(item.domain in ("", "ai.onnx") and item.version == 18 for item in graph.opset_import):
        raise ValueError("Expected ONNX opset 18")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if ([(x.name, x.shape, x.type) for x in inputs] != [("obs", [1, POLICY_DIM], "tensor(float)")]
            or [(x.name, x.shape, x.type) for x in outputs] != [("actions", [1, JOINT_DIM], "tensor(float)")]):
        raise ValueError("Invalid ONNX tensor contract")

    generator = torch.Generator(device="cpu").manual_seed(20261203)
    samples = torch.randn(16, 1, POLICY_DIM, generator=generator)
    samples[0].zero_()
    changes = []
    with torch.no_grad():
        for sample in samples:
            expected = exportable(sample).numpy()
            actual = session.run(["actions"], {"obs": sample.numpy()})[0]
            if not (np.isfinite(expected).all() and np.isfinite(actual).all()):
                raise RuntimeError("Non-finite action during ONNX verification")
            changes.append(float(np.abs(expected - actual).max()))
    difference = max(changes)
    if not difference < tolerance:
        raise RuntimeError(f"ONNX parity failed: max_abs_diff={difference:.9g} >= {tolerance}")
    return difference


def export_onnx(policy, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    module = ExportableEstimatorPolicy(policy).cpu().eval()
    # 先在临时文件完成检查，仅发布通过 PyTorch/ORT 一致性校验的 ONNX。
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".g1-onnx-") as directory:
        draft = Path(directory) / path.name
        with torch.no_grad():
            torch.onnx.export(
                module, (torch.zeros(1, POLICY_DIM, dtype=torch.float32),), str(draft),
                input_names=["obs"], output_names=["actions"], opset_version=18,
                dynamo=False, external_data=False,
            )
        difference = verify_onnx(module, draft)
        draft.replace(path)
    return difference


def _motor_envelope(robot):
    sdk_names = set(SDK_JOINT_NAMES)
    motor_limits = {}
    for actuator in getattr(robot, "actuators", {}).values():
        stall = getattr(actuator.cfg, "saturation_effort", None)
        configured_speed = getattr(actuator.cfg, "velocity_limit", None)
        if stall is None or configured_speed is None:
            continue
        names = actuator.joint_names
        speeds = ([configured_speed] * len(names) if isinstance(configured_speed, (int, float))
                  else actuator.velocity_limit[0].detach().cpu().tolist())
        for name, speed in zip(names, speeds, strict=True):
            if name not in sdk_names:
                continue
            if name in motor_limits or not all(math.isfinite(value) and value > 0.0 for value in (speed, stall)):
                return {}
            motor_limits[name] = (float(speed), float(stall))
    # C++ 启用包络需要两份完整且同为 SDK 序的数组。
    if motor_limits.keys() != sdk_names:
        return {}
    return {
        "velocity_limit": [motor_limits[name][0] for name in SDK_JOINT_NAMES],
        "saturation_effort": [motor_limits[name][1] for name in SDK_JOINT_NAMES],
    }


def deploy_config(env):
    robot = env.scene["robot"]
    sim_index = {name: index for index, name in enumerate(robot.joint_names)}
    sdk_indices = [sim_index[name] for name in SDK_JOINT_NAMES]
    policy_indices = [sim_index[name] for name in POLICY_JOINT_NAMES]
    action = env.action_manager.get_term("JointPositionAction")
    # order 必须从实际动作项确认，再导出 SDK 增益和 Policy 目标角的两个空间。
    if tuple(action._joint_names) != POLICY_JOINT_NAMES:
        raise ValueError("Action order disagrees with Policy joint contract")
    if tuple(env.observation_manager.active_terms["policy"]) != tuple(name for name, _, _ in POLICY_TERMS):
        raise ValueError("Policy term order disagrees with ONNX contract")

    def row(tensor, indices):
        return tensor[0, indices].detach().cpu().tolist()

    def action_values(value):
        if isinstance(value, torch.Tensor):
            return value[0].detach().cpu().tolist()
        return [float(value)] * JOINT_DIM

    ranges = env.command_manager.get_term("base_velocity").cfg.limit_ranges
    action_clip = None if action.cfg.clip is None else action._clip[0].detach().cpu().tolist()
    policy_term_cfgs = env.observation_manager._group_obs_term_cfgs["policy"]
    observations = {}
    for (name, width, expected_scale), term in zip(POLICY_TERMS, policy_term_cfgs, strict=True):
        scale = term.scale
        if isinstance(scale, torch.Tensor):
            scale = scale.detach().cpu().tolist()
        scales = scale if isinstance(scale, (list, tuple)) else [1.0 if scale is None else scale] * width
        if len(scales) != width or not all(abs(value - expected_scale) < 1e-7 for value in scales):
            raise ValueError(f"Policy term {name} has unexpected scale")
        if term.history_length != HISTORY or not term.flatten_history_dim:
            raise ValueError(f"Policy term {name} must export flattened history of length {HISTORY}")
        observations[name] = {
            "params": {"command_name": "base_velocity"} if name == "velocity_commands" else {},
            "scale": [float(x) for x in scales], "clip": None if term.clip is None else list(term.clip),
            "history_length": term.history_length,
        }

    return {
        "joint_names": list(SDK_JOINT_NAMES), "joint_ids_map": list(JOINT_IDS_MAP),
        "step_dt": float(env.step_dt),
        "stiffness": row(robot.data.default_joint_stiffness, sdk_indices),
        "damping": row(robot.data.default_joint_damping, sdk_indices),
        "default_joint_pos": row(robot.data.default_joint_pos, policy_indices),
        "commands": {"base_velocity": {"ranges": {axis: list(getattr(ranges, axis)) for axis in COMMAND_AXES}}},
        "actions": {"JointPositionAction": {"joint_names": list(POLICY_JOINT_NAMES),
                                            "scale": action_values(action._scale),
                                            "offset": action_values(action._offset), "clip": action_clip}},
        "observations": observations,
        **_motor_envelope(robot),
    }


def export_deploy(env, policy, run_dir):
    run_dir = Path(run_dir)
    cfg = deploy_config(env)
    onnx_path = run_dir / "exported/policy.onnx"
    difference = export_onnx(policy, onnx_path)
    yaml_path = run_dir / "params/deploy.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return onnx_path, yaml_path, difference
