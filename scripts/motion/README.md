# LAFAN1 → G1 29-DoF

在 Task C 环境安装 GMR、Pinocchio、SciPy 和 GMR 默认的 DAQP 求解器。解压 LAFAN1，准备 SHA-256 与训练契约一致的 `g1_29dof.urdf`。 [GMR](https://github.com/YanjieZe/GMR) · [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)

```bash
lafan=/path/to/lafan1
urdf=/home/zanshi/third_party/unitree_g1_urdf/g1_29dof.urdf
motions=logs/motion/lafan1_gmr
python scripts/motion/retarget_lafan1_gmr.py --lafan1-dir "$lafan" --output-dir "$motions/raw"
python scripts/motion/check_g1_mirror_fk.py --urdf "$urdf" --samples 256 --seed 42
python scripts/motion/clean_and_export_npz.py --input-dir "$motions/raw" --output-dir "$motions/50hz_v2" --urdf "$urdf"
python scripts/motion/audit_motion_coverage.py --input-dir "$motions/50hz_v2"
```

- **输入**。默认选取 `walk1–4`、`run1–2`、`sprint1` 的所有可用受试者。`--include-aiming` 允许 GMR 额外重定向 `aiming1–2`。清洗默认排除 `aiming*`，用 `--exclude-prefixes` 设置自己的排除规则。缺少 `joint_names` 的 GMR PKL 可用 `--source-mjcf` 提供原始关节顺序。
- **URDF 与镜像**。默认路径优先取 `G1_URDF_PATH`，其次取 `$UNITREE_ROS_DIR/robots/g1_description/g1_29dof.urdf`。`--require-verified-urdf` 默认开启，`--allow-unverified-urdf` 可显式切换。报告保存真实路径与哈希。严格 FK 检查依次核对 29 个反射轴和静态关节原点，再验证双足世界位置及双腕、双手的肩原点相对位置，门槛为 `1e-12 m`。双肩的静态 10 µm CAD 偏差单独核对。
- **逐帧切分**。裁掉原始 30 Hz 序列的首尾各 2 帧，以 CubicSpline 和 Slerp 重采样至 50 Hz。按关节速度 > 20 rad/s、根线速 > 3.5 m/s、越界 > 0.02 rad、相对地面骨盆高度 < 0.55 m、机身前向速度 > 2.2 m/s 或腕部局部 Z > 0.18 m 切分。保留 4–25 s 连续段，超过 25 s 的段按约 20 s 分块。微小越界裁剪到 float32 可表示的合法区间，分段重算速度和 FK。
- **对地与过滤**。MJCF 碰撞球定义平放时离踝连杆原点 35 mm 的实际鞋底。每段取低速近地鞋底样本的第 20 百分位作为地面，候选样本总速率 ≤ 0.25 m/s，且鞋底在初始下包络上方 35 mm 以内。逐帧取双足最大穿模，筛选 P95 ≤ 20 mm、最大 ≤ 40 mm。单足鞋底离地 ≤ 15 mm 且竖直速率 ≤ 0.15 m/s 连续满足至少 3 帧，去掉支撑首尾后计算世界系 XY 滑移，筛选均值 ≤ 0.12 m/s、P95 ≤ 0.25 m/s，同时要求导出关节越界率为 0。报告另保留离地 ≤ 20 mm、竖直速率 ≤ 0.25 m/s 的全支撑采样滑移。
- **输出与覆盖率**。`<clip>_seg<idx>.npz` 使用 29 个 Policy 序关节、30 个活动刚体（骨盆在前）、世界系 WXYZ 和 float32 轨迹。两份 JSON 记录逐段过滤及全目录覆盖。覆盖使用机身系 vx/vy/wz，分别报告观测极值跨度、P05–P95 跨度与目标区间的重叠比例，以及实际样本落在包络内的比例。时长按每段 `(帧数 − 1) / 50` 求和。 [whole_body_tracking MotionLoader](https://github.com/HybridRobotics/whole_body_tracking/blob/main/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py)
