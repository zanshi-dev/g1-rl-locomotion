#!/usr/bin/env python3
"""Check G1 joint reflection, CAD offsets and six-body FK against the verified URDF."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

from g1_model import DEFAULT_URDF, FOOT_NAMES, WRIST_NAMES, G1Model, POLICY_JOINT_NAMES, resolve_urdf
from g1_locomotion.contracts import AMP_KEY_MIRROR_PERM, KEY_POS_MIRROR_SIGN, joint_mirror_map
from symmetry_g1 import mirror_joints

TOLERANCE = 1e-12
CAD_OFFSET_M = 1e-5
SHOULDERS = ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint")
HAND_NAMES = ("left_rubber_hand", "right_rubber_hand")
REFLECT = np.diag(KEY_POS_MIRROR_SIGN)


def audit_joints(urdf, g1):
    names = POLICY_JOINT_NAMES
    permutation, signs = joint_mirror_map(names)
    joints = {joint.attrib["name"]: joint for joint in ET.parse(urdf).findall("joint")}
    axes = []
    for name in names:
        joint = joints[name]
        if joint.get("type") != "revolute":
            raise ValueError(f"{name} must be a revolute joint")
        axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
        if axis.shape != (3,) or not np.isfinite(axis).all() or abs(np.linalg.norm(axis) - 1) >= TOLERANCE:
            raise ValueError(f"{name} must have a finite unit axis")
        axes.append(axis)
    axis_error = np.linalg.norm(-np.asarray(axes) @ REFLECT
                                - np.asarray(axes)[list(permutation)] * np.asarray(signs)[:, None], axis=1)
    print(f"Layer 1: {len(axes)} revolute axes, max residual {axis_error.max():.17g}")
    placements = [g1.model.jointPlacements[j] for j in g1.joint_ids]
    cad_ok = True
    for i, (name, peer) in enumerate(zip(names, permutation)):
        error = np.linalg.norm(REFLECT @ placements[i].translation - placements[peer].translation)
        if error > TOLERANCE:
            print(f"Layer 2: {name} ↔ {names[peer]}, origin asymmetry {error:.17g} m")
        expected = CAD_OFFSET_M if name in SHOULDERS else 0.0
        cad_ok &= abs(error - expected) < TOLERANCE
    print(f"Layer 2: {'PASS' if cad_ok else 'FAIL'}, {len(placements)} CAD joint origins")
    return bool(axis_error.max() < TOLERANCE and cad_ok)


def audit_fk(g1, samples, seed):
    rng = np.random.default_rng(seed)
    names = POLICY_JOINT_NAMES
    bodies = (*FOOT_NAMES, *WRIST_NAMES, *HAND_NAMES)
    frame_ids = [g1.frame_id(name) for name in bodies]
    shoulder_ids = [g1.model.getJointId(name) for name in SHOULDERS]
    body_peers = [*AMP_KEY_MIRROR_PERM, 5, 4]
    # 在原姿态与镜像姿态都合法的限位交集内采样。
    mirrored_limits = (mirror_joints(g1.lower, names), mirror_joints(g1.upper, names))
    lower = np.maximum(g1.lower, np.minimum(*mirrored_limits))
    upper = np.minimum(g1.upper, np.maximum(*mirrored_limits))
    if np.any(lower >= upper):
        raise ValueError("a joint has no legal interval shared by both poses")
    joints = rng.uniform(lower, upper, size=(samples, len(names)))
    root = rng.uniform((-1, -1, 0.6), (1, 1, 1.1), size=(samples, 3))
    rotation = Rotation.random(samples, random_state=rng).as_matrix()
    q = g1.configurations(root, Rotation.from_matrix(rotation).as_quat(), joints)
    mirrored = g1.configurations(root @ REFLECT, Rotation.from_matrix(REFLECT @ rotation @ REFLECT).as_quat(),
                                 mirror_joints(joints, names))

    def positions(config):
        pin.framesForwardKinematics(g1.model, g1.data, config)
        world = np.array([g1.data.oMf[frame].translation for frame in frame_ids])
        shoulders = np.array([g1.data.oMi[joint].translation for joint in shoulder_ids])
        # 扣除肩关节原点后保留世界方向，单独衡量姿态相关误差。
        relative = world[2:] - shoulders[[0, 1, 0, 1]]
        return world, relative

    world_max, relative_max = np.zeros(6), np.zeros(4)
    for original, flipped in zip(q, mirrored):
        world, relative = positions(original)
        world_flipped, relative_flipped = positions(flipped)
        world_max = np.maximum(world_max, np.linalg.norm(world_flipped - world[body_peers] @ REFLECT, axis=1))
        relative_max = np.maximum(relative_max,
                                  np.linalg.norm(relative_flipped - relative[[1, 0, 3, 2]] @ REFLECT, axis=1))
    for i, name in enumerate(bodies):
        extra = f", shoulder-relative residual {relative_max[i - 2]:.17g} m" if i >= 2 else ""
        print(f"Layer 3: {name}, world error {world_max[i]:.17g} m{extra}")
    return bool(np.all(world_max[:2] < TOLERANCE) and np.all(relative_max < TOLERANCE)
                and np.all(world_max[2:] <= CAD_OFFSET_M + TOLERANCE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    try:
        urdf, digest = resolve_urdf(args.urdf)
        g1 = G1Model(urdf)
        print(f"URDF: {urdf} ({digest})")
        joints_ok = audit_joints(urdf, g1)
        fk_ok = audit_fk(g1, args.samples, args.seed)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    passed = joints_ok and fk_ok
    print(f"{'PASS' if passed else 'FAIL'}: {args.samples} poses, seed={args.seed}")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
