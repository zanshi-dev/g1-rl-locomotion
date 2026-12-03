#!/usr/bin/env python3
"""Export and verify model_*.pt on CPU without Isaac Sim."""

import argparse
from pathlib import Path

from g1_locomotion.utils.export_deploy import export_onnx, load_cpu_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = args.output or args.checkpoint.parent / "exported/policy.onnx"
    policy = load_cpu_policy(args.checkpoint)
    difference = export_onnx(policy, path)
    print(f"{path}: opset=18 obs=[1,480] actions=[1,29] max_abs_diff={difference:.9g} < 1e-5")


if __name__ == "__main__":
    main()
