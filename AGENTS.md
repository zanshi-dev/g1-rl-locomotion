# g1-rl-locomotion 工程规范

## 目录结构
- `training/`: 云端 Isaac Lab v2.3.0 + RSL-RL 3.0.1 独立训练包 `g1_locomotion`（不改外部 `unitree_rl_lab`）
- `deploy_cpp/`: 本地 C++17 MuJoCo + ONNX Runtime Sim2Sim（零 `unitree_sdk2`/ROS2 依赖）
- `assets/g1/`: Unitree G1 29-DoF MJCF 模型
- `policies/`: 导出产物（`policy.onnx` + `deploy.yaml`）
- `scripts/`: 跨端校验与评测脚本
- `.ref_api/`: 云端 `rsl_rl 3.0.1` 与 `unitree_rl_lab` 只读参考源码

## 硬性红线
1. **Actor 零特权泄露**：`policy` 观测仅含本体感知与历史帧；严禁出现绝对高度、世界四元数、世界速度、高程、接触、DR 参数。
2. **坐标系与摔倒判定**：速度奖励与跟踪误差仅用机身系；姿态与摔倒判定仅用 Yaw 解耦 `projected_gravity` + 相对地形骨盆高度（复杂地形严禁世界 Z）。
3. **双关节索引空间**：`stiffness/damping/joint_names` 按 SDK DFS 序 `s`；`default_joint_pos/scale/offset/obs/actions` 按 Policy BFS 序 `p`；唯一映射 `s = joint_ids_map[p]`；MuJoCo 严禁硬编码下标。
4. **ONNX 契约**：单文件 `policy.onnx`（Opset 18，无 external data），输入 `obs [1,480]`（term-major 5 帧最旧优先，首帧回填），输出 `actions [1,29]`，`deploy.yaml` 与 `deploy_cpp` 完全兼容。
5. **代码规范**：严禁缩放动作/力矩或加兜底 PD 掩盖 Sim2Sim 异常；严禁 `stage1_xxx` 碎片脚本；严禁免责/审计类模板文档；关键物理/数学代码附简明中文注释。
