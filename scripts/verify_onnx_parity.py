#!/usr/bin/env python3
"""Compare Python and C++ CPU ONNX inference on identical float32 samples."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnxruntime as ort


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=root / "policies/day1_smoke/exported/policy.onnx")
    parser.add_argument("--cpp-bin", type=Path, default=root / "deploy_cpp/build/test_onnx_parity")
    args = parser.parse_args()
    if not args.cpp_bin.is_file():
        parser.error(f"C++ executable missing: {args.cpp_bin}; build deploy_cpp first")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    session = ort.InferenceSession(str(args.policy), options, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].name != "obs"
            or inputs[0].shape != [1, 480] or inputs[0].type != "tensor(float)"
            or outputs[0].name != "actions" or outputs[0].shape != [1, 29]
            or outputs[0].type != "tensor(float)"):
        raise AssertionError("Expected float32 obs [1,480] -> actions [1,29]")

    seed = 20261203
    # 文件无头，连续存储 16 个 [1,480] 样本；两侧读取完全相同的 float32 字节。
    samples = np.random.default_rng(seed).standard_normal((16, 1, 480)).astype(np.float32)
    python_actions = np.concatenate([session.run(["actions"], {"obs": sample})[0] for sample in samples])
    with tempfile.TemporaryDirectory(prefix="g1_onnx_parity_") as directory:
        input_path = Path(directory) / "observations.f32"
        output_path = Path(directory) / "actions.f32"
        samples.tofile(input_path)
        subprocess.run([str(args.cpp_bin.resolve()), str(args.policy.resolve()), str(input_path), str(output_path)], check=True)
        cpp_actions = np.fromfile(output_path, dtype=np.float32)
    if cpp_actions.size != 16 * 29:
        raise AssertionError(f"Expected 464 C++ output floats, got {cpp_actions.size}")
    cpp_actions = cpp_actions.reshape(16, 29)
    if not (np.isfinite(python_actions).all() and np.isfinite(cpp_actions).all()):
        raise AssertionError("Non-finite inference output")
    max_abs_diff = float(np.max(np.abs(python_actions - cpp_actions)))
    print(f"Python ONNX Runtime {ort.__version__}; seed={seed}; samples={len(samples)}")
    print(f"max_abs_diff={max_abs_diff:.9g}; required < 1e-5")
    if not max_abs_diff < 1e-5:
        raise AssertionError(f"ONNX parity FAILED: {max_abs_diff} >= 1e-5")
    print("ONNX parity PASSED")


if __name__ == "__main__":
    main()
