#!/usr/bin/env python3
"""Validate 50 Hz tracking archives and report their G1 locomotion coverage."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from g1_model import POLICY_JOINT_NAMES, WRIST_NAMES
from g1_locomotion.contracts import AMP_KEY_BODIES, COMMAND_MAX_V2

FPS = 50
AXES = ("vx", "vy", "wz")
PERCENTILES = (0, 5, 25, 50, 75, 95, 100)


def inspect_segment(path):
    with np.load(path, allow_pickle=False) as data:
        if np.asarray(data["fps"]).item() != FPS:
            raise ValueError(f"{path}: expected {FPS} Hz")
        joints, bodies = data["joint_names"], data["body_names"]
        if (joints.dtype.kind != "U" or joints.shape != (29,) or tuple(joints) != POLICY_JOINT_NAMES
                or bodies.dtype.kind != "U" or bodies.shape != (30,) or len(set(bodies)) != 30
                or bodies[0] != "pelvis" or not set(AMP_KEY_BODIES).issubset(bodies)):
            raise ValueError(f"{path}: unexpected policy joint order or body names")
        frames = data["joint_pos"].shape[0]
        if not 4 * FPS + 1 <= frames <= 25 * FPS + 1:
            raise ValueError(f"{path}: segment frame count must span 4–25 s")
        arrays = {}
        for key, shape in (
            ("joint_pos", (frames, 29)), ("joint_vel", (frames, 29)),
            ("body_pos_w", (frames, 30, 3)), ("body_quat_w", (frames, 30, 4)),
            ("body_lin_vel_w", (frames, 30, 3)), ("body_ang_vel_w", (frames, 30, 3)),
        ):
            value = data[key]
            if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"{path}: {key} must have shape {shape} and finite float32 values")
            arrays[key] = value
        quats = arrays["body_quat_w"]
        if not np.allclose(np.linalg.norm(quats, axis=-1), 1.0, atol=1e-6, rtol=0.0):
            raise ValueError(f"{path}: non-unit body quaternion")
        root_rot = Rotation.from_quat(quats[:, 0, [1, 2, 3, 0]])
        # 覆盖率使用与 Actor 同一机身坐标系。腕部高度为相对骨盆的局部 Z。
        lin_b = root_rot.inv().apply(arrays["body_lin_vel_w"][:, 0])
        ang_b = root_rot.inv().apply(arrays["body_ang_vel_w"][:, 0])
        pos = arrays["body_pos_w"].astype(np.float64)
        wrists = [bodies.tolist().index(name) for name in WRIST_NAMES]
        wrist_z = np.einsum("tfi,ti->tf", pos[:, wrists] - pos[:, :1], root_rot.as_matrix()[:, :, 2])
        return np.column_stack((lin_b[:, :2], ang_b[:, 2])), wrist_z


def quantiles(values):
    return {f"p{p:02d}": float(value) for p, value in zip(PERCENTILES, np.percentile(values, PERCENTILES))}


def overlap_pct(observed_low, observed_high, low, high):
    return 100 * max(0.0, min(high, observed_high) - max(low, observed_low)) / (high - low)


def coverage(directory):
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise ValueError(f"{directory}: no NPZ segments")
    motions = [inspect_segment(path) for path in paths]
    commands = np.concatenate([motion[0] for motion in motions])
    wrists = np.concatenate([motion[1] for motion in motions])
    in_envelope = np.ones(len(commands), dtype=bool)
    axes = {}
    for axis, values, (low, high) in zip(AXES, commands.T, COMMAND_MAX_V2):
        stats = quantiles(values)
        inside = (values >= low) & (values <= high)
        in_envelope &= inside
        axes[axis] = dict(percentiles=stats, target=[low, high], in_envelope_pct=100 * float(inside.mean()),
                          span_overlap_pct=overlap_pct(stats["p00"], stats["p100"], low, high),
                          p05_p95_overlap_pct=overlap_pct(stats["p05"], stats["p95"], low, high))
    return dict(segment_count=len(paths), total_duration_s=(len(commands) - len(paths)) / FPS,
                frames=len(commands), fps=FPS, axes=axes, all_axes_in_envelope_pct=100 * float(in_envelope.mean()),
                wrist_local_z_m={name: quantiles(values) for name, values in zip(WRIST_NAMES, wrists.T)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="defaults to coverage_report.json in --input-dir")
    args = parser.parse_args()
    try:
        report = coverage(args.input_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    output = args.output or args.input_dir / "coverage_report.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['segment_count']} schema-valid segments, {report['total_duration_s']:.2f} s")
    for axis, row in report["axes"].items():
        stats = row["percentiles"]
        print(f"{axis}: P05/P50/P95={stats['p05']:.4f}/{stats['p50']:.4f}/{stats['p95']:.4f}, "
              f"target span coverage={row['span_overlap_pct']:.2f}%, "
              f"P05–P95 coverage={row['p05_p95_overlap_pct']:.2f}%, "
              f"in envelope={row['in_envelope_pct']:.2f}%")
    print(f"All axes in envelope: {report['all_axes_in_envelope_pct']:.2f}%")
    for name, stats in report["wrist_local_z_m"].items():
        print(f"{name} local z, P05/P50/P95/max: "
              f"{stats['p05']:.4f}/{stats['p50']:.4f}/{stats['p95']:.4f}/{stats['p100']:.4f} m")
    print(output)


if __name__ == "__main__":
    main()
