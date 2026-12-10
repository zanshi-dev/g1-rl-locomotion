#!/usr/bin/env python3
"""Ground, score and export raw GMR G1 pickles as 50 Hz whole_body_tracking NPZ."""

import argparse
from fnmatch import fnmatchcase
from hashlib import sha256
import json
from pathlib import Path
import pickle
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from g1_model import (DEFAULT_URDF, FOOT_NAMES, WRIST_NAMES, G1Model, POLICY_JOINT_NAMES,
                      ROOT, named_order, resolve_urdf)
from g1_locomotion.contracts import VERIFIED_G1_URDF_SHA256

FPS = 50
DT = 1 / FPS
GROUND_PERCENTILE = 20
DEFAULT_MJCF = ROOT / "assets/g1/g1_29dof.xml"
TRIM_FRAMES = 2
MIN_FRAMES, MAX_FRAMES = 4 * FPS + 1, 25 * FPS + 1
TARGET_FRAMES = 20 * FPS + 1
TIMESTEP_LIMITS = {
    "joint_speed_rad_s": 20.0, "root_speed_mps": 3.5, "joint_limit_excess_rad": 0.02,
    "pelvis_height_m": 0.55, "forward_speed_mps": 2.2, "wrist_local_z_m": 0.18,
}
SEGMENT_LIMITS = {
    "penetration_p95_m": 0.020, "penetration_max_m": 0.040,
    "stance_interior_slip_mean_mps": 0.12, "stance_interior_slip_p95_mps": 0.25,
    "joint_limit_violation_ratio": 0.0,
}
STANCE_HEIGHT_M, STANCE_VERTICAL_MPS = 0.015, 0.15
GROUND_NEAR_M, GROUND_SPEED_MPS = 0.035, 0.25


def continuous_quaternions(quats):
    flips = np.where(np.sum(quats[:-1] * quats[1:], axis=-1, keepdims=True) < 0, -1, 1)
    return np.concatenate((quats[:1], quats[1:] * np.cumprod(flips, axis=0)), axis=0)


def resample(raw, fallback_names):
    fps = float(np.asarray(raw["fps"]).item())
    pos, rot, joints = (np.asarray(raw[key], dtype=np.float64) for key in ("root_pos", "root_rot", "dof_pos"))
    n = len(pos)
    if (not np.isfinite(fps) or fps <= 0 or n < 2 * TRIM_FRAMES + 2 or pos.shape != (n, 3)
            or rot.shape != (n, 4) or joints.shape != (n, 29)):
        raise ValueError("invalid GMR fps, root_pos, root_rot or dof_pos shape")
    if not all(np.isfinite(arr).all() for arr in (pos, rot, joints)):
        raise ValueError("GMR kinematics contain NaN/Inf")
    names = raw.get("joint_names", fallback_names)
    if names is None:
        raise ValueError("missing joint_names; supply --source-mjcf for an upstream GMR pickle")
    joints = joints[:, named_order(names, POLICY_JOINT_NAMES)]
    # GMR upstream root_rot 是 xyzw；显式标记 wxyz 的输入先转到 SciPy / Pinocchio 约定。
    order = raw.get("quaternion_order", "xyzw")
    if order == "wxyz":
        rot = rot[:, [1, 2, 3, 0]]
    elif order != "xyzw":
        raise ValueError(f"unsupported quaternion order: {order!r}")
    if np.any(np.linalg.norm(rot, axis=-1) < 1e-12):
        raise ValueError("zero root quaternion")
    trim = slice(TRIM_FRAMES, -TRIM_FRAMES)
    pos, rot, joints = pos[trim], rot[trim], joints[trim]
    original = np.arange(len(pos)) / fps
    ticks = np.arange(int(np.floor(original[-1] * FPS + 1e-9)) + 1) * DT
    if len(ticks) < 2:
        raise ValueError("trajectory too short to resample at 50 Hz")
    # 保持严格 20 ms 网格；仅吸收最后一个采样时刻的浮点舍入误差。
    ticks = np.minimum(ticks, original[-1])
    return (CubicSpline(original, pos)(ticks), Slerp(original, Rotation.from_quat(rot))(ticks),
            CubicSpline(original, joints)(ticks), fps)


def smooth(vel):
    padded = np.pad(vel, ((1, 1), (0, 0)), mode="edge")
    return (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4


def centered_velocity(values):
    return smooth(np.gradient(values, DT, axis=0, edge_order=2 if len(values) > 2 else 1))


def angular_velocity(rotations):
    # 相邻姿态之差取 SO(3) 对数，在世界系做中心差分，避免四元数符号翻转造成速度尖峰。
    delta = (rotations[1:] * rotations[:-1].inv()).as_rotvec() / DT
    return smooth(np.concatenate((delta[:1], (delta[:-1] + delta[1:]) / 2, delta[-1:])))


def sole_pads(mjcf):
    root = ET.parse(mjcf).getroot()
    feet = []
    for name in FOOT_NAMES:
        body = root.find(f".//worldbody//body[@name='{name}']")
        if body is None:
            raise ValueError(f"MJCF missing foot body {name}")
        spheres = [geom for geom in body.findall("geom")
                   if geom.get("type", "sphere") == "sphere" and geom.get("size") and geom.get("pos")]
        centers = np.asarray([[float(x) for x in geom.attrib["pos"].split()] for geom in spheres])
        radii = np.asarray([float(geom.attrib["size"].split()[0]) for geom in spheres])
        if not len(radii) or not np.isclose(np.min(centers[:, 2] - radii), -0.035, atol=1e-6, rtol=0):
            raise ValueError(f"{name} MJCF sole must be 0.035 m below ankle-roll origin in the flat pose")
        feet.append((centers, radii))
    return feet


def kinematics(g1, root_pos, root_rot, joints, pads):
    q = g1.configurations(root_pos, continuous_quaternions(root_rot.as_quat()), joints)
    v = np.empty((len(q), g1.model.nv))
    # free-flyer 的线速度与角速度在根局部系；输出帧速度统一取世界方向。
    v[:, :3] = root_rot.inv().apply(centered_velocity(root_pos))
    v[:, 3:6] = root_rot.inv().apply(angular_velocity(root_rot))
    v[:, g1.v_indices] = centered_velocity(joints)
    shape = (len(q), len(g1.body_ids))
    pos = np.empty((*shape, 3))
    quat = np.empty((*shape, 4))
    lin_vel, ang_vel = np.empty_like(pos), np.empty_like(pos)
    sole_z = np.empty((len(q), 2))
    sole_vel = np.empty((len(q), 2, 3))
    foot_columns = [g1.body_names.index(name) for name in FOOT_NAMES]
    for t, (qt, vt) in enumerate(zip(q, v)):
        pin.forwardKinematics(g1.model, g1.data, qt, vt)
        pin.updateFramePlacements(g1.model, g1.data)
        for i, frame in enumerate(g1.body_ids):
            pose = g1.data.oMf[frame]
            velocity = pin.getFrameVelocity(g1.model, g1.data, frame, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            pos[t, i] = pose.translation
            quat[t, i] = pin.Quaternion(pose.rotation).coeffs()
            lin_vel[t, i], ang_vel[t, i] = velocity.linear, velocity.angular
        for foot, (i, (centers, radii)) in enumerate(zip(foot_columns, pads)):
            pose = g1.data.oMf[g1.body_ids[i]]
            offsets = centers @ pose.rotation.T
            offsets[:, 2] -= radii
            lowest = int(np.argmin(offsets[:, 2]))
            sole_z[t, foot] = pos[t, i, 2] + offsets[lowest, 2]
            sole_vel[t, foot] = lin_vel[t, i] + np.cross(ang_vel[t, i], offsets[lowest])
    arrays = {
        "joint_pos": joints, "joint_vel": v[:, g1.v_indices],
        "body_pos_w": pos, "body_quat_w": continuous_quaternions(quat)[..., [3, 0, 1, 2]],
        "body_lin_vel_w": lin_vel, "body_ang_vel_w": ang_vel,
    }
    if not all(np.isfinite(arr).all() for arr in (*arrays.values(), sole_z, sole_vel)):
        raise ValueError("FK or derived velocities contain NaN/Inf")
    return arrays, sole_z, sole_vel

def runs(mask):
    """Yield half-open intervals on a single Boolean timeline."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    yield from zip(edges[::2].tolist(), edges[1::2].tolist())


def windows(start, stop):
    if stop - start <= MAX_FRAMES:
        yield start, stop
    else:
        count = (stop - start + TARGET_FRAMES - 1) // TARGET_FRAMES
        bounds = np.linspace(start, stop, count + 1, dtype=int).tolist()
        yield from zip(bounds[:-1], bounds[1:])


def local_ground(sole_z, sole_vel):
    # 从双足近地下包络筛出低速样本。没有可用地面参考的候选段单独记拒绝原因。
    baseline = np.percentile(sole_z.min(axis=1), GROUND_PERCENTILE)
    ground_samples = (sole_z <= baseline + GROUND_NEAR_M) & (
        np.linalg.norm(sole_vel, axis=-1) <= GROUND_SPEED_MPS)
    return float(np.percentile(sole_z[ground_samples], GROUND_PERCENTILE)) if ground_samples.any() else None


def float32_joint_positions(joints, lower, upper):
    # 限位在 float32 舍入后仍须合法。用同一导出位置重新做 FK 和关节速度差分。
    lo, hi = lower.astype(np.float32), upper.astype(np.float32)
    lo = np.where(lo < lower, np.nextafter(lo, np.float32(np.inf)), lo)
    hi = np.where(hi > upper, np.nextafter(hi, np.float32(-np.inf)), hi)
    return np.clip(joints, lo, hi).astype(np.float32).astype(np.float64)


def slip_metrics(sole_z, sole_vel):
    speed = np.linalg.norm(sole_vel[..., :2], axis=-1)
    raw = (sole_z <= 0.02) & (np.abs(sole_vel[..., 2]) <= 0.25)
    strict = (sole_z <= STANCE_HEIGHT_M) & (np.abs(sole_vel[..., 2]) <= STANCE_VERTICAL_MPS)
    # 每足独立保留连续支撑内部。三个连续帧为最小支撑计数，首尾冲击样本均去掉。
    interior = np.zeros_like(strict)
    interior[1:-1] = strict[:-2] & strict[1:-1] & strict[2:]
    result = {}
    for key, samples in (("raw_support", speed[raw]), ("stance_interior", speed[interior])):
        result[f"{key}_samples"] = int(samples.size)
        result[f"{key}_slip_mean_mps"] = float(samples.mean()) if samples.size else None
        result[f"{key}_slip_p95_mps"] = float(np.percentile(samples, 95)) if samples.size else None
    return result


def segment_metrics(arrays, sole_z, sole_vel, g1):
    penetration = np.maximum(0.0, -sole_z.min(axis=1))
    joints = arrays["joint_pos"]
    violation = (joints < g1.lower) | (joints > g1.upper)
    return dict(penetration_p95_m=float(np.percentile(penetration, 95)),
                penetration_max_m=float(penetration.max()),
                joint_limit_violation_ratio=float(violation.mean()), **slip_metrics(sole_z, sole_vel))


def clean_clip(path, g1, pads, fallback_names, output):
    with path.open("rb") as stream:
        raw = pickle.load(stream)
    pos, rot, joints_raw, source_fps = resample(raw, fallback_names)
    joints = float32_joint_positions(joints_raw, g1.lower, g1.upper)

    # 在未限幅、未平滑的序列上检测尖峰。相邻帧速度也参与，避免中心差分抵消尖峰。
    qdot = np.abs(np.diff(joints_raw, axis=0)) / DT
    root_step_speed = np.linalg.norm(np.diff(pos, axis=0), axis=1) / DT
    root_vel_b = rot.inv().apply(np.gradient(pos, DT, axis=0))
    limits = TIMESTEP_LIMITS
    bad_joint_step = qdot.max(axis=1) > limits["joint_speed_rad_s"]
    bad_root_step = root_step_speed > limits["root_speed_mps"]
    bad_step = bad_joint_step | bad_root_step
    joint_excess = np.maximum(g1.lower - joints_raw, joints_raw - g1.upper)
    moving, sole_z, sole_vel = kinematics(g1, pos, rot, joints, pads)
    wrists = [g1.body_names.index(name) for name in WRIST_NAMES]
    wrist_offsets = moving["body_pos_w"][:, wrists] - pos[:, None, :]
    wrist_z = np.einsum("tfi,ti->tf", wrist_offsets, rot.as_matrix()[:, :, 2])
    violation = {
        "joint_speed": np.r_[False, bad_joint_step] | np.r_[bad_joint_step, False],
        "root_speed": np.r_[False, bad_root_step] | np.r_[bad_root_step, False],
        "joint_limits": joint_excess.max(axis=1) > limits["joint_limit_excess_rad"],
        "forward_speed": root_vel_b[:, 0] > limits["forward_speed_mps"],
        "wrist_height": wrist_z.max(axis=1) > limits["wrist_local_z_m"],
    }
    good = ~(np.r_[False, bad_step] | np.r_[bad_step, False] | violation["joint_limits"]
             | violation["forward_speed"] | violation["wrist_height"])
    info = dict(source=str(path), source_fps=source_fps, trimmed_frames_per_end=TRIM_FRAMES, frames_50hz=len(pos),
                frame_violations={key: int(mask.sum()) for key, mask in violation.items()},
                discarded_short_runs=0, segments=[])
    info["frame_violations"]["pelvis_height"] = 0

    def evaluate(start, stop):
        if stop - start < MIN_FRAMES:
            info["discarded_short_runs"] += 1
            return
        window = slice(start, stop)
        ground = local_ground(sole_z[window], sole_vel[window])
        if ground is not None:
            low = pos[window, 2] - ground < limits["pelvis_height_m"]
            if low.any():
                info["frame_violations"]["pelvis_height"] += int(low.sum())
                for a, b in runs(~low):
                    evaluate(start + a, start + b)
                return
        index = len(info["segments"])
        row = dict(index=index, start_frame_50hz=start, stop_frame_50hz_exclusive=stop,
                   frames=stop - start, duration_s=(stop - start - 1) / FPS)
        info["segments"].append(row)
        if ground is None:
            row.update(status="rejected", rejected_by=["ground_reference_missing"])
            return

        # 分段后独立重算差分及 FK，导出速度不会跨越分割点。
        arrays, z, v = kinematics(g1, pos[window], rot[window], joints[window], pads)
        ground = local_ground(z, v)
        if ground is None:
            row.update(status="rejected", rejected_by=["ground_reference_missing"])
            return
        if np.any(pos[window, 2] - ground < limits["pelvis_height_m"]):
            # 子段端点重算后地面估计可略变，仍按最终地面重新切掉低骨盆姿态。
            low = pos[window, 2] - ground < limits["pelvis_height_m"]
            info["frame_violations"]["pelvis_height"] += int(low.sum())
            info["segments"].pop()
            for a, b in runs(~low):
                evaluate(start + a, start + b)
            return
        arrays["body_pos_w"][..., 2] -= ground
        metrics = segment_metrics(arrays, z - ground, v, g1)
        rejected = [key for key, limit in SEGMENT_LIMITS.items() if metrics[key] is None or metrics[key] > limit]
        if np.abs(arrays["joint_vel"]).max() > limits["joint_speed_rad_s"]:
            rejected.append("segment_joint_speed")
        if np.linalg.norm(arrays["body_lin_vel_w"][:, 0], axis=1).max() > limits["root_speed_mps"]:
            rejected.append("segment_root_speed")
        if rot[window].inv().apply(arrays["body_lin_vel_w"][:, 0])[:, 0].max() > limits["forward_speed_mps"]:
            rejected.append("segment_forward_speed")
        row.update(metrics, ground_offset_m=-ground, status="rejected" if rejected else "accepted",
                   rejected_by=rejected)
        if not rejected:
            target = output / f"{path.stem}_seg{index:03d}.npz"
            arrays = {key: value.astype(np.float32) for key, value in arrays.items()}
            np.savez_compressed(target, **arrays, fps=np.array([FPS], dtype=np.int32),
                                joint_names=np.array(POLICY_JOINT_NAMES), body_names=np.array(g1.body_names))
            row["output"] = target.name

    for start, stop in runs(good):
        for a, b in windows(start, stop):
            evaluate(a, b)
    info["status"] = "accepted" if any(row["status"] == "accepted" for row in info["segments"]) else "rejected"
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="directory of locally produced GMR pickles")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF, help="G1 MJCF with sphere sole pads")
    parser.add_argument("--source-mjcf", type=Path, help="exact GMR source MJCF for pickles without joint_names")
    parser.add_argument("--exclude-prefixes", nargs="*", default=["aiming*"])
    verification = parser.add_mutually_exclusive_group()
    verification.add_argument("--require-verified-urdf", dest="verify_urdf", action="store_true", default=True)
    verification.add_argument("--allow-unverified-urdf", dest="verify_urdf", action="store_false")
    args = parser.parse_args()
    patterns = [value if any(char in value for char in "*?[") else f"{value}*" for value in args.exclude_prefixes]
    all_sources = sorted(args.input_dir.rglob("*.pkl"))
    excluded = [path for path in all_sources if any(fnmatchcase(path.stem, p) for p in patterns)]
    sources = [path for path in all_sources if path not in excluded]
    if not sources or len({source.stem for source in sources}) != len(sources):
        parser.error("input directory must contain selected PKL files with distinct names")
    report_path = args.output_dir / "cleaning_report.json"
    if report_path.exists() or any(args.output_dir.glob("*.npz")):
        parser.error("choose an output directory without previous NPZ files or cleaning_report.json")
    try:
        urdf, digest = resolve_urdf(args.urdf, args.verify_urdf)
        g1 = G1Model(urdf)
        mjcf = args.mjcf.expanduser().resolve(strict=True)
        pads = sole_pads(mjcf)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    fallback = None
    if args.source_mjcf:
        fallback = [joint.attrib["name"] for joint in ET.parse(args.source_mjcf).findall(".//worldbody//joint")
                    if joint.get("type", "hinge") == "hinge"]
        named_order(fallback, POLICY_JOINT_NAMES)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(fps=FPS, urdf=str(urdf), urdf_sha256=digest, urdf_verified=digest == VERIFIED_G1_URDF_SHA256,
                  mjcf=str(mjcf), mjcf_sha256=sha256(mjcf.read_bytes()).hexdigest(),
                  ground_percentile=GROUND_PERCENTILE, excluded_sources=[str(p) for p in excluded],
                  ground_near_m=GROUND_NEAR_M, ground_speed_mps=GROUND_SPEED_MPS,
                  stance_height_m=STANCE_HEIGHT_M, stance_vertical_speed_mps=STANCE_VERTICAL_MPS,
                  frame_limits=TIMESTEP_LIMITS, segment_limits=SEGMENT_LIMITS, clips=[])
    for source in sources:
        try:
            item = clean_clip(source, g1, pads, fallback, args.output_dir)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, EOFError, pickle.UnpicklingError) as error:
            item = dict(source=str(source), status="error", error=str(error), segments=[])
            print(f"ERROR {source.name}: {error}", file=sys.stderr)
        report["clips"].append(item)
        counts = {status: sum(row["status"] == status for row in item["segments"])
                  for status in ("accepted", "rejected")}
        print(f"{source.stem}: {counts['accepted']} accepted, {counts['rejected']} rejected segments", flush=True)
    for status in ("accepted", "rejected"):
        report[status] = sum(row["status"] == status for clip in report["clips"] for row in clip["segments"])
    report["error"] = sum(clip["status"] == "error" for clip in report["clips"])
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['accepted']} accepted, {report['rejected']} rejected, {report['error']} errors: {report_path}")
    return int(report["error"] > 0 or report["accepted"] == 0)


if __name__ == "__main__":
    raise SystemExit(main())
