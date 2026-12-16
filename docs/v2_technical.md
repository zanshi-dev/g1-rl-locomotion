# v2 技术说明

## 训练与部署的观测契约

Isaac Lab 2.3.0 与 RSL-RL 3.0.1 运行 PPO，训练通过非对称 Actor–Critic 分离可部署输入与仿真特权输入。训练物理步长 5 ms，4 步执行一次策略。MuJoCo 物理步长 2 ms，10 步执行一次策略。两端策略频率均为 50 Hz。

| 路径 | 维度 | 内容 |
| --- | ---: | --- |
| Policy 单帧 | 96 | 机身角速度 3、投影重力 3、速度指令 3、相对关节位置 29、关节速度 29、上次动作 29 |
| Policy 历史 | 480 | 逐观测项拼接 5 帧，最旧在前，reset 后首帧回填 |
| Estimator | 3 + 16 | 从 480D 历史估计机身线速度及 latent |
| Actor 内部输入 | 115 | 最新 96D、3D 估计速度、16D latent |
| Critic v2 | 213 | 96D 单帧加机身线速度 3、足接触 2、高程 99、DR 13 |
| AMP 单帧 | 77 | 关节位置 29、关节速度 29、双足双腕骨盆系关键点 12、骨盆连杆原点局部线速度 3、局部角速度 3、相对地面高度 1 |
| 判别器转移 | 154 | 相邻两帧按 `[s_t, s_{t+1}]` 拼接 |
| ONNX 输出 | 29 | Policy 顺序的确定性动作 |

训练期真值速度用于 Estimator 监督，Critic 的特权观测只参与价值估计。部署 Actor 的 480D 输入来自本体感知和指令。Estimator 与 Actor 一起导出，推理端只需 `obs [1,480] → actions [1,29]`，float32、Opset 18、权重内嵌。骨盆连杆原点与 CoM 的线速度在旋转时可能不同。AMP 的速度参考点由 77D 契约确定。历史矩阵和后续双参考点诊断分别保留原口径。

Isaac 仿真中用投影重力和相对地形的骨盆高度判定摔倒，C++ 评估也使用投影重力与地面射线。观测和速度误差使用各自契约定义的机身坐标系。可核对 `training/g1_locomotion/contracts.py`、`mdp/observations.py`、`mdp/amp_state.py` 和 `algos/estimator_actor_critic.py`。

## PPO、AMP 与对称性

BaselineV2 使用任务奖励、PPO 和 Estimator。H3 AmpFull 加入 AMP，判别器以专家转移和策略 replay 为样本，输入经过 RMS 归一化。合法转移的原始风格项为 `max(0, 1 - 0.25 * (logit - 1)^2)`，按 Style 权重及策略步长缩放后加到任务奖励。结束回合的转移通过 done mask 过滤。训练机制、奖励项和任务配置的准确来源是 `algos/estimator_amp_ppo.py`、`algos/amp_discriminator.py`、`tasks/v2_cfgs.py` 和 `tasks/agent_cfg.py`。

AmpFull 对 PPO 应用镜像数据增强和镜像损失，并对 AMP 转移应用镜像。AmpNoSym 同时关闭这些机制。镜像实现按关节名、左右映射、符号和反射坐标变换处理。示例比较采用同一仿真工况，AmpFull 与 AmpNoSym 的差异只支持这个联合配置比较。对称性检查源于 `mdp/symmetry_g1.py`、`scripts/motion/check_g1_mirror_fk.py`。H3 配置、训练产物及后续离线诊断可分别追溯至 H3 冻结提交和候选证据索引。

## 专家运动处理

LAFAN1 原始约 30 Hz 运动由 GMR 重定向到 G1。Pinocchio 用正式 29-DoF URDF 验证关节、镜像和关键点 FK，并参与导出。清洗裁短原始首尾，使用 CubicSpline/Slerp 重采样至 50 Hz，按人体动作和机器人物理阈值切分，再逐段计算速度、验证关节范围、足底穿透和滑移，得到本次训练使用的 125 段 NPZ。速度差分由 `scripts/motion/clean_and_export_npz.py` 定义，段边界内独立处理。训练载入时按 77D 排列构造双帧样本。详细处理命令和参数见源码 `scripts/motion/README.md`。URDF 与 NPZ 哈希由历史 manifest 提供。

## 电机外特性与 Sim2Sim

两端通过显式 PD 将位置目标转换为扭矩。训练 v2 电机模拟包含速度–力矩限幅、延迟以及 Coulomb/黏性摩擦和 armature 随机化。C++ 以实际 actuator/关节名绑定关节，按 YAML 和 XML 力矩上限应用四象限外特性。速度同向驱动力矩从 stall torque 随速率上升衰减，反向制动受 XML 力矩上限约束。机器人 SDK DFS 序 `s` 用于关节名与 PD，Policy BFS 序 `p` 用于动作、默认位置和缩放，通过 `s = joint_ids_map[p]` 映射。详见 `training/g1_locomotion/assets/{delayed_dc_motor,dc_motor_math}.py` 和 `deploy_cpp/src/{deploy_config,mujoco_sim}.cpp`。

## H4 复盘与证据外推边界

H4-B 使用冻结 v1.2 组合配置，包含双核跟踪奖励、结构化指令与支撑交替奖励。H4-A 是支撑项权重为零的同方案配置，正式 checkpoint 缺失。v1.2 修复 H4 推扰时的 Link/CoM 速度一致性，源码和 Gate 0 探针各自保留。训练和筛选任务使用不同入口，实际训练日志与每个 checkpoint 的评估有效性单独保存。

同一 H4-B run02 的 1000、1500、2000、3499 四个 checkpoint 均在 MuJoCo 完成 11 个 10 秒固定命令。四个 checkpoint 的 +0.5 m/s 指令有实际前向速度，并出现持续同步跳跃。五核心项无一达到 30% 稳态目标轴有符号完成率，8 个纯平移项无一达到 4 次有效支撑切换。正式训练退出码为 0 且完成标记存在。筛选由确定性 ONNX 闭环完成，功能门槛字段未设置，原始退出码 0 代表评估执行有效。

目前所有仿真结论均为单 Seed 描述。H3 与 H4 的训练配置和评估版本不同，H4 的结果无法辨识单独一个奖励或组件的贡献；H4 完整 21 工况能效与抗扰数据缺失。真机部署未完成。机械 CoT 以模型机械功率为分子，电池或供电系统未测量。历史同指令对照保留实际速率大小及窗口，等速机械能效对照尚缺。
