"""G1 sagittal reflection in an explicitly named joint order."""

import numpy as np
from g1_locomotion.contracts import joint_mirror_map


def mirror_joints(positions, joint_names):
    permutation, signs = joint_mirror_map(joint_names)
    return np.asarray(positions)[..., list(permutation)] * signs
