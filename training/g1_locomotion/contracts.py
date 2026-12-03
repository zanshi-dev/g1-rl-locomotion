"""Framework-independent observation layout, ordering and deployment constants."""

SDK_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
# p -> s，来自 Day 1 导出配置。显式指定 Policy 序，不依赖 PhysX 的内部排列。
JOINT_IDS_MAP = (0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11,
                 17, 24, 18, 25, 19, 26, 20, 27, 21, 28)
POLICY_JOINT_NAMES = tuple(SDK_JOINT_NAMES[s] for s in JOINT_IDS_MAP)
JOINT_DIM = len(POLICY_JOINT_NAMES)
POLICY_TERMS = (
    ("base_ang_vel", 3, 0.2),
    ("projected_gravity", 3, 1.0),
    ("velocity_commands", 3, 1.0),
    ("joint_pos_rel", JOINT_DIM, 1.0),
    ("joint_vel_rel", JOINT_DIM, 0.05),
    ("last_action", JOINT_DIM, 1.0),
)
HISTORY = 5
LATEST_DIM = sum(dim for _, dim, _ in POLICY_TERMS)
POLICY_DIM = HISTORY * LATEST_DIM
HEIGHT_SHAPE = (11, 9)
HEIGHT_DIM = HEIGHT_SHAPE[0] * HEIGHT_SHAPE[1]
HEIGHT_CENTER = HEIGHT_DIM // 2
DR_NAMES = ("mass_delta", "com_dx", "com_dy", "com_dz", "friction", "kp_scale", "kd_scale",
            "push_dvx", "push_dvy", "push_dvz")
DR_NOMINAL = (0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
CRITIC_DIM = LATEST_DIM + 3 + 2 + HEIGHT_DIM + len(DR_NAMES)
ESTIMATOR_GT_DIM = 3
ACTION_SCALE = 0.25
COMMAND_START = ((-0.3, 0.5), (-0.2, 0.2), (-0.5, 0.5))
COMMAND_MAX = ((-0.8, 1.2), (-0.5, 0.5), (-1.0, 1.0))
COMMAND_AXES = ("lin_vel_x", "lin_vel_y", "ang_vel_z")
