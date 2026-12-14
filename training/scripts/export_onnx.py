#!/usr/bin/env python3
"""Export and verify model_*.pt on CPU without Isaac Sim."""

import argparse
from pathlib import Path
import shutil

from g1_locomotion.utils.export_deploy import export_onnx, load_cpu_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--deploy-config", type=Path,
                        help="Bundle the actual run's deployment YAML with this checkpoint's ONNX.")
    args = parser.parse_args()
    initial = args.checkpoint.parent / "params/deploy_initial.yaml"
    config = args.deploy_config or (initial if initial.is_file() else None)
    directory = args.checkpoint.parent / "exported"
    path = args.output or (directory / args.checkpoint.stem / "policy.onnx" if config else directory / "policy.onnx")
    if config is not None:
        if not config.is_file():
            parser.error(f"deployment configuration unavailable: {config}")
        paired = path.with_name("deploy.yaml")
        if path.exists() or paired.exists():
            parser.error(f"checkpoint output bundle already exists: {path.parent}")
    policy = load_cpu_policy(args.checkpoint)
    difference = export_onnx(policy, path)
    if config is not None:
        shutil.copyfile(config, paired)
    print(f"{path}: opset=18 obs=[1,480] actions=[1,29] max_abs_diff={difference:.9g} < 1e-5")


if __name__ == "__main__":
    main()
