# Unitree G1 RL Locomotion

基于 Isaac Lab 训练 Unitree G1 29 自由度人形机器人的速度跟踪策略，并用 C++17、ONNX Runtime 和 MuJoCo 进行确定性闭环仿真。当前为 v2.0.0 候选版。默认部署策略为 **BaselineV2**。

| 策略 | 定位 | 本地部署 |
| --- | --- | --- |
| BaselineV2 | 默认仿真部署策略 | `scripts/deploy_baseline_v2.sh` |
| H3 AmpFull | 拟人步态与机械能效研究 | 成对的 ONNX 和部署 YAML |
| H3 AmpNoSym | PPO 对称增强、镜像损失及 AMP 镜像的联合消融 | 成对的 ONNX 和部署 YAML |
| H4-B | 失败实验与物理诊断复盘 | 最终 ONNX 用于复盘 |
| H4-A | 支撑项权重为零的配置对照 | 无正式训练模型 |

## 本地启动

依赖 C++17 编译器、CMake、yaml-cpp、Eigen3、GLFW、OpenGL、MuJoCo 3.3.6、ONNX Runtime 1.22.0 CPU。依赖与测试 fixture 准备见[复现命令](docs/v2_reproduction.md)。

```bash
cmake -S deploy_cpp -B deploy_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build deploy_cpp/build -j4
scripts/deploy_baseline_v2.sh --headless --standup-mode direct --duration 3 --cmd 0.5 0 0
```

入口默认从 `policies/v2_baseline_v2_seed42/` 读取训练原始目录布局。若使用候选包，将 `G1_MODEL_DIR` 指向其中的 `models/BaselineV2`。需要交互时传 `--gui`。默认吊带起立，按 Enter 进入策略控制。C++ 控制链沿用冻结版本。

## 系统与证据

![Isaac Lab 训练、专家数据和 MuJoCo 部署架构](docs/figures/v2/system_architecture.png)

![观测和动作维度](docs/figures/v2/observation_contract.png)

- [技术文档](docs/v2_technical.md)说明 PPO/AMP、速度估计、对称性、专家处理、电机外特性、物理口径及已知边界。
- [复现命令](docs/v2_reproduction.md)包括 CPU 构建、推理 parity、固定指令、历史数据重绘与 Isaac 训练命令。
- [视频方案](docs/v2_video.md)给出 82 秒分镜及现有 C++ 录制命令。
- [历史 84 组矩阵](docs/figures/v2/matrix_84_tracking_heatmap.png)、[13 个正向工况](docs/figures/v2/forward_13_comparison.png)、[H3 训练与课程](docs/figures/v2/h3_training_curriculum.png)、[H4-B 四个 checkpoint](docs/figures/v2/h4_speed_gait.png)。候选证据包另含逐条数据和原始来源索引。

H3 和 H4 的正式曲线均来自各策略的 Seed 42 单次运行。H4-B 的四个受检 checkpoint 在五项核心筛选中均为 0/5 达到 30% 稳态完成率。H4-A 缺少训练对照。BaselineV2 历史训练退出状态仅留有 `RUNNING`，checkpoint、最终迭代标量、导出及本次独立部署测试各有记录。真机部署未完成。 v1.1 的旧矩阵与演示可在 Git 标签 `v1.1.0` 查看。
