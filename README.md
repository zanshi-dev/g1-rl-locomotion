# Unitree G1 RL Locomotion

Unitree G1 29-DoF 人形机器人强化学习运动控制（v2.0.0）。基于 Isaac Lab 2.3、RSL-RL 3.0、PPO、非对称 Actor–Critic 与 HIMLoco 风格速度估计器，实现全向运动控制、粗糙地形行走和多方向外力抗扰，并开展 AMP 步态能效研究、对称增强消融及足端接触步态诊断。通过 C++17 / ONNX Runtime 在 MuJoCo 中实现 50 Hz 策略推理与 500 Hz 物理仿真闭环。项目包含四组正式训练、84 组历史仿真评测与 44 次独立步态筛查。

[观看 82 秒演示视频（1280×720 @ 50 fps）](media/v2/g1_demo_interview_cn.mp4) · [v2.0.0 发布资产](https://github.com/zanshi-dev/g1-rl-locomotion/releases/tag/v2.0.0) · [版本冻结记录](docs/v2_release.md) · [v1.1.0 历史版本](https://github.com/zanshi-dev/g1-rl-locomotion/releases/tag/v1.1.0)


https://github.com/user-attachments/assets/96cc19d4-54f7-4cb4-9404-f9d155d7469e


<table>
  <tr>
    <th width="50%">全向运动策略与外力抗扰</th>
    <th width="50%">AMP 步态与机械能效</th>
  </tr>
  <tr>
    <td><img src="media/v2/push_recovery.gif" width="480" alt="全向运动策略 200 N 外力抗扰"></td>
    <td><img src="media/v2/amp_energy_comparison.gif" width="480" alt="全向运动策略与 AMP 策略前进对照"></td>
  </tr>
  <tr>
    <td>默认部署策略 <code>BaselineV2</code> 完整运行 <b>21/21</b> 历史工况；100 / 150 / 200 N 三档推扰各测一次均未跌倒。</td>
    <td>0.5 m/s 前进指令下，AMP 策略机械 CoT 降低 <b>55.8%</b>，力矩变化率 RMS 降低 <b>51.5%</b>。</td>
  </tr>
</table>

<details>
<summary>82 秒演示视频章节索引</summary>

全部运动画面来自 C++ 离屏录制，保持 1.0× 仿真时间及原生 HUD；图中统计来自冻结评测。

- `00:02–00:16` 全向运动控制与状态机：辅助起立、前进、慢跑、后退、横移、转向与急停阻尼状态切换。
- `00:16–00:27` 电机建模与复杂地形适应：初始策略和改进策略的粗糙地形对照。
- `00:27–00:37` 多方向外力抗扰测试：200 N 周期性推扰，4 次脉冲、每次 0.15 s。
- `00:37–00:50` AMP 步态优化与机械能效：0.5 m/s 前进对照与 13 种前进工况统计。
- `00:50–01:01` 对称性增强与转向跟踪：含/不含对称增强的 AMP 策略及课程曲线。
- `01:01–01:17` 奖励优化与异常步态诊断：同步跳跃反例、倒走及四个训练检查点复盘。

</details>

## 系统架构

![系统架构](docs/figures/fig0_system_architecture.svg)

*基础训练与部署架构。v2 新增四象限电机约束、AMP 动作数据管线与接触级步态诊断。* [v2 完整架构](docs/figures/v2/system_architecture.png) [观测与接口契约详图](docs/figures/v2/showcase_v11/observation_contract.png)

## 算法与物理对齐

- **非对称 Actor–Critic 与速度估计器**。单帧本体观测与速度指令共 96D，按 term-major 拼接 5 帧得到 480D 历史输入。估计器输出 3D 机身线速度和 16D latent，与最新 96D 观测组成 115D Actor 输入，输出 29D 动作。Critic 使用 213D 仿真特权观测，包括线速度、足端接触、地形高程及域随机化参数。估计器与 Actor 一体导出，接口为 `obs [1,480] → actions [1,29]`；16 个一致性样本的 PyTorch → ONNX Runtime 最大绝对误差小于 `2.4e-6`。
- **四象限电机外特性与域随机化**。训练端以 5 ms 物理步长运行，引入执行器延迟、速度相关力矩包络、库仑/黏性摩擦与电枢惯量随机化。部署端以 2 ms 物理步长执行显式 PD 与速度相关力矩限幅，每 10 个物理步更新一次 ONNX 动作目标。
- **解耦课程与左右对称增强**。平移（XY）和偏航（Yaw）分别进行课程评估和升级。按关节名、左右映射、符号及坐标反射建立镜像契约，在 PPO 镜像增强与损失项、AMP 状态转移中复用。
- **GMR + Pinocchio 专家数据与 AMP**。LAFAN1 动作经 GMR 重定向、Pinocchio FK 校验、50 Hz 重采样、分段切分及物理阈值过滤，形成 125 段专家轨迹。AMP 判别器输入为相邻双帧 154D（单帧 77D），只在训练期参与奖励计算，不进入 C++ 推理图。
- **接触级步态诊断**。基于 500 Hz 原生足端接触力，以 20/5 N 滞回阈值和 60 ms 连续单足支撑判据统计有效支撑切换，同时检测双足同步跳跃。

## 消融实验与性能评估

四组正式训练均采用单随机种子 `42`、4096 个并行环境、每轮 24 步、3500 次迭代，累计 1,376,256,000 环境交互步。历史矩阵为 4 策略 × 21 工况（83 组完整运行，1 组提前跌倒），H4-B 的 44 次筛查单独统计。以下结果均为仿真验证，尚未完成真机部署。

| 策略 | 实验定位 | 最终课程 XY / Yaw | 历史工况完整运行 |
|---|---|---:|---:|
| `BaselineV2` | 默认全向运动策略 | 10 / 10 | 21/21 |
| `AmpFull` | AMP 步态与机械能效研究 | 5 / 10 | 21/21 |
| `AmpNoSym` | PPO / AMP 对称增强联合消融 | 5 / 0 | 21/21 |
| `H4-B` | 奖励优化与异常步态诊断 | 10 / 10 | —（44 次独立筛查） |
| `V1.1` | 初始策略（固定力矩上限） | — | 20/21 |

![平移与偏航课程训练曲线](docs/figures/v2/showcase_v11/curriculum_cn.png)

*含对称增强的 AMP 策略达到偏航课程 10 级，无对称增强组保持在 0 级。* [原版完整训练图](docs/figures/v2/h3_training_curriculum.png)

### 全向运动与地形适应

| 测试 | 结果 |
|---|---|
| 0.6 m/s 粗糙地形 | `BaselineV2` 完整运行 12 s；`V1.1` 于 9.06 s 跌倒。支撑时比对称性指数 SI 分别为 7.89% 和 40.60%。 |
| 100 / 150 / 200 N 外力扰动 | `BaselineV2` 三个工况各测一次均未跌倒；200 N 工况含 4 次 0.15 s 脉冲，冲量大小之和 120 N·s。 |

地形对照反映电机模型、域随机化与对称增强的联合改进，两代力矩限幅口径和实际运行时长不同。部分历史工况放开指令限幅，最终演示未绕过限幅。完整运行仅表示达到测试时长，不等同于全部跟踪或步态指标达标。

![84 组多策略仿真评测矩阵](docs/figures/v2/showcase_v11/matrix_84_tracking_heatmap.png)

*基础全向、参数扰动、粗糙地形、宽速域及外力扰动工况。* [指标定义与技术细节](docs/v2_technical.md)

### AMP 步态能效与对称增强

| 0.5 m/s 前进指令（10 s） | 全向运动策略 `BaselineV2` | AMP `AmpFull` | 相对变化 |
|---|---:|---:|---:|
| 机械 CoT | 0.993 | 0.439 | **−55.8%** |
| 力矩变化率 RMS | 819.5 N·m/s | 397.3 N·m/s | **−51.5%** |
| 估算平均平面速率（由 CoT 反推） | 0.524 m/s | 0.474 m/s | — |

在 13 种前进工况的同指令配对中，`AmpFull` 相对 `BaselineV2` 的机械 CoT 和力矩变化率 RMS 相对变化率中位数分别为 **−46.8%** 和 **−44.2%**。比较并非严格等速，机械 CoT 按关节机械功计算，不代表电池能耗。

高速转向（`vx=0.4 m/s, wz=1.0 rad/s`）时，含对称增强与无对称增强的 AMP 策略偏航 RMSE 分别为 **0.251 / 0.514 rad/s**。这是 PPO 镜像增强及损失项与 AMP 状态转移镜像的联合消融，不拆分单个组件贡献。

![13 种前进工况机械能效对比](docs/figures/v2/showcase_v11/forward_13_cn.png)

*AMP 在前进工况具有机械 CoT 与力矩变化率优势，但低速倒走和横移存在停滞或偏置，因此默认部署仍采用 `BaselineV2`。* [英文原图](docs/figures/v2/forward_13_comparison.png)

### 异常步态诊断与失败复盘（H4-B）

针对 AMP 策略的低速非正向停滞问题，H4-B 测试双核跟踪奖励、降低 AMP 风格权重、结构化指令采样与支撑交替代理的组合。该实验未达到交替步态目标：前进速度接近指令，运动模式却退化为持续双足同步跳跃。

<table>
  <tr>
    <th width="52%">0.5 m/s 前进对照（左 AMP，右奖励优化实验）</th>
    <th width="48%">2–10 s 稳态接触诊断</th>
  </tr>
  <tr>
    <td><img src="media/v2/gait_diagnosis.gif" width="480" alt="交替步态与双足同步跳跃对照"></td>
    <td>
      <b>AmpFull：</b>23 次有效支撑切换，0 次同步跳跃；平均前进速度 0.498 m/s。<br><br>
      <b>H4-B 3499：</b>0 次有效支撑切换，24 次同步跳跃；平均前进速度 0.526 m/s（指令的 105.1%）。<br><br>
      <sub>速度采用骨盆刚体质心的机身系前向分量。</sub>
    </td>
  </tr>
</table>

四个检查点（1000 / 1500 / 2000 / 3499）各执行 11 个固定命令。每个检查点的五项核心工况均为 **0/5** 达到 30% 稳态目标轴有符号完成率门槛，八项纯平移工况均为 **0/8** 达到至少 4 次有效支撑切换。H4-A 未进行正式训练，无法辨识单项奖励贡献。

![奖励优化实验四检查点诊断](docs/figures/v2/showcase_v11/gait_cn.png)

*平均速度与存活时长不足以识别双足步态退化，需结合足端接触序列进行闭环验收。* [英文原图](docs/figures/v2/h4_speed_gait.png)

## 复现

### 本地构建与运行

系统依赖：C++17 编译器、CMake、yaml-cpp、Eigen3、GLFW、OpenGL、MuJoCo 3.3.6 与 ONNX Runtime 1.22.0 CPU 版。

从 [v2.0.0 Release](https://github.com/zanshi-dev/g1-rl-locomotion/releases/tag/v2.0.0) 下载 `g1_policies_v2.0.0.zip`，解压后校验文件。在仓库根目录执行（将示例依赖路径替换为本机实际路径）：

```bash
# 在仓库根目录，模型 ZIP 放于当前目录
mkdir -p release_assets/policies
unzip -q g1_policies_v2.0.0.zip -d release_assets/policies
(cd release_assets/policies && sha256sum -c SHA256SUMS)
export G1_MODEL_DIR="$PWD/release_assets/policies/models/BaselineV2"

cmake -S deploy_cpp -B deploy_cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DMUJOCO_ROOT=/path/to/mujoco-3.3.6 \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-1.22.0
cmake --build deploy_cpp/build -j4

# 独立验收使用的两个基础闭环工况
bash scripts/deploy_baseline_v2.sh --headless --standup-mode direct --cmd 0 0 0 --duration 3
bash scripts/deploy_baseline_v2.sh --headless --standup-mode direct --cmd 0.5 0 0 --duration 3
```

独立源码目录中的两项测试均完整运行 3 s。前进工况 ONNX CPU 平均推理耗时 45.30 μs、P99 286.29 μs（单机实测，仅推理耗时）。

公开模型包仅包含 `BaselineV2` 及配套配置；AMP 研究权重、原始训练 checkpoint、专家动作数据和 day1 CTest fixture 不包含在公开资产中。因此基础部署不要求私有 fixture；完整 CTest、历史矩阵重跑和训练复现仍需相应资产。

### 实验图表复现

下载 `g1_results_v2.0.0.zip`，在仓库根目录执行（需要 NumPy、Matplotlib）：

```bash
mkdir -p release_assets/results
unzip -q g1_results_v2.0.0.zip -d release_assets/results
(cd release_assets/results && sha256sum -c SHA256SUMS)
python scripts/v2_release_report.py --package "$PWD/release_assets/results" --plot-only
```

此流程使用七份冻结统计 CSV 重绘原版报告图，不重新运行历史实验。

### 文档索引

- [技术架构与实验指标](docs/v2_technical.md)
- [环境配置与完整归档复现指南](docs/v2_reproduction.md)
- [演示视频分镜与剪辑契约](docs/v2_video.md)
- [版本冻结与发布记录](docs/v2_release.md)

## 第三方资产

G1 MJCF、网格及配套图像来自 Unitree Robotics 的 `unitree_mujoco`；动作数据管线基于 Ubisoft LAFAN1，经 GMR 与 Pinocchio 离线处理。原始及重定向动作数据不随本项目发布。

[上游 G1 资产](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1) · [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) · [第三方声明](THIRD_PARTY_NOTICES.md)

## 开源许可

- 原创代码与文档：[Apache-2.0](LICENSE)。
- v2.0.0 公开 BaselineV2 策略及配置：Apache-2.0，许可文本随模型包附带。
- v1.1.0 历史预训练策略：[原模型许可证](docs/MODEL_LICENSE.txt)。
- Unitree G1 资产：[BSD-3-Clause](assets/g1/LICENSE)。
- 其他第三方资产与依赖保留其原有许可；AMP 权重暂不公开分发。
