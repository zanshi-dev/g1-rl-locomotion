# Unitree G1 29-DoF RL Locomotion (`v2.0.0`)

面向 **Unitree G1（29-DoF）** 的端到端强化学习双足运动控制与跨引擎 Sim2Sim 部署工程。系统覆盖 **Isaac Lab 2.3 + RSL-RL 3.0 并行训练**、**GMR + Pinocchio 动作重定向与 50 Hz 数据清洗**、**AMP 与速度估计器集成及对称增强消融**、**500 Hz 足端接触步态诊断**，以及 **C++17 / ONNX Runtime / MuJoCo 闭环仿真部署**。

![Platform](https://img.shields.io/badge/Robot-Unitree_G1_29--DoF-1f6feb)
![Training](https://img.shields.io/badge/Train-Isaac_Lab_2.3_%7C_RSL--RL_3.0-2da44e)
![Deploy](https://img.shields.io/badge/Deploy-C%2B%2B17_%7C_ONNX_50Hz_%7C_MuJoCo_500Hz-8250df)
![Scope](https://img.shields.io/badge/Verification-Simulation_Only_%28Seed_42%29-d29922)

> **默认可部署策略：`BaselineV2`（全向运动策略）**
> 在速度相关力矩约束下完整运行 **21/21** 历史仿真工况（含粗糙地形与 100 / 150 / 200 N 外力抗扰）；部署接口 **`obs [1, 480] → actions [1, 29]`**，50 Hz 策略推理 / 500 Hz 物理仿真。16 个一致性测试样本中，PyTorch → ONNX Runtime 最大绝对误差 **`< 2.4e-6`**。完整运行不等于所有跟踪或步态指标均达标；未进行真机验证。

---

## 演示总览

<p align="center">
  <a href="media/v2/g1_demo_interview_cn.mp4"><img src="media/v2/push_recovery.gif" width="88%" alt="Unitree G1 全向运动策略多方向外力抗扰演示" /></a>
  <br />
  <sub><b>默认全向运动策略（BaselineV2）多方向外力抗扰测试</b>：100 / 150 / 200 N 三个工况各测试一次均未跌倒；200 N 工况包含 4 次持续 0.15 s 外力扰动，冲量大小之和 120 N·s（保留实时速度指令、速度反馈与控制状态 HUD）。</sub>
</p>

### 完整工程演示视频（82 秒，1280×720 @ 50 fps）

- **视频文件**：[`media/v2/g1_demo_interview_cn.mp4`](media/v2/g1_demo_interview_cn.mp4)（中文工程字幕，保留英文专业术语和原生 HUD；1.0× 仿真时间，叠加实验指标来自冻结评估数据。）

| 时间轴 | 章节 | 演示内容与核心量化摘要 |
| :---: | :--- | :--- |
| `00:02–00:16` | **01｜全向运动控制与状态机** | 辅助起立 → 前进 → 慢跑 → 后退 → 横移 → 原地转向 → 急停阻尼状态切换，实时展示指令/反馈/状态 HUD |
| `00:16–00:27` | **02｜电机建模与复杂地形适应** | `BaselineV2`（完成 12 s，支撑时比对称性指数 SI `7.89%`）vs `V1.1`（`9.06 s` 跌倒，SI `40.60%`），电机模型 + 域随机化 + 对称增强联合改进 |
| `00:27–00:37` | **03｜多方向外力抗扰测试** | `BaselineV2` 在 100 / 150 / 200 N 三工况均未跌倒；200 N 工况 4 次 `0.15 s` 脉冲，冲量大小之和 `120 N·s` |
| `00:37–00:50` | **04｜AMP 步态优化与机械能效** | `0.5 m/s` 前进对照：机械 CoT `0.993 → 0.439`（`−55.8%`）、力矩变化率 RMS `819.5 → 397.3 N·m/s`（`−51.5%`）；附 13 种前进工况能效分布图 |
| `00:50–01:01` | **05｜对称性增强与转向跟踪** | `AmpFull` vs `AmpNoSym`：高速转向偏航 RMSE `0.251` vs `0.514 rad/s`，偏航课程终值 `10/10` vs `0/10`；附平移与偏航课程训练曲线 |
| `01:01–01:17` | **06｜奖励优化与异常步态诊断** | `H4-B` 失败案例：平均前进速度为指令的 `105.1%`，却出现双足同步跳跃（`0` 次切换 / `24` 次同步跳）；500 Hz 接触滞回定量诊断与多检查点复盘 |

---

## 核心策略定位与总览

本仓库明确区分**默认部署策略**、**专项消融研究策略**与**失败诊断案例**，不混用口径：

| 策略 | 工程角色 | 训练课程终值 (XY / Yaw) | 21 工况完整运行 | 关键结论与适用边界 |
| :--- | :--- | :---: | :---: | :--- |
| **`BaselineV2`** | **默认部署策略（推荐）** | `10 / 10` · `10 / 10` | **21 / 21** | 全向运动策略，粗糙地形 `12 s` 完整运行，100/150/200 N 外力抗扰全部未跌倒 |
| **`AmpFull`** | AMP 拟人步态与能效研究 | `5 / 10` · `10 / 10` | 21 / 21 | 13 种前进工况相对 `BaselineV2` 机械 CoT 相对变化率中位数 `−46.8%`、力矩变化率 RMS 相对变化率中位数 `−44.2%`；但低速非正向存在停滞/偏置，**不作为默认全向部署策略** |
| **`AmpNoSym`** | 对称性联合消融对照 | `5 / 10` · `0 / 10` | 21 / 21 | 关闭 PPO 镜像增强及损失项、AMP 转移镜像后，偏航课程保持 `0` 级，高速转向 RMSE 约为对照的 2.05 倍 |
| **`H4-B`** | **奖励优化失败案例分析** | `10 / 10` · `10 / 10` | —（44 次独立筛查） | 4 个检查点均 `0/5` 核心工况达到 30% 完成率筛查门槛，正向 `0.5 m/s` 出现双足同步跳跃，仅用于异常步态诊断复盘 |
| **`V1.1`** | 初始基线参考（固定力矩上限） | — | 20 / 21 | 粗糙地形 `9.06 s` 跌倒，支撑时比对称性指数 SI `40.60%`（历史 v1.1 静态限幅口径） |

上述完整运行数来自历史 84 组矩阵；其中部分历史工况绕过了指令限幅，不能视为已验证全部部署指令范围。最终演示录像未绕过限幅。

---

## 系统架构与部署契约

- **三端模型与动力学契约**：Isaac Lab v2 训练、Pinocchio 离线重定向清洗使用 29-DoF URDF，MuJoCo 部署使用项目 `assets/g1/g1_29dof.xml`；按关节名、顺序及坐标约定进行映射。训练 v2 电机模拟包含延迟、四象限速度相关 DC 电机力矩包络、库仑/粘性摩擦及电枢惯量域随机化；C++ 端执行显式 PD 与速度相关力矩约束。
- **训练与部署算法解耦**：速度估计器保留在 Actor 导出图中；Critic 特权信息（213 维）与 AMP 判别器仅在训练期计算，导出 ONNX 维持 **`[1, 480] → [1, 29]`**。AMP 判别器不进入 C++ 推理图；未单独测量其相对推理时延开销。
- **Pinocchio + GMR 50 Hz 专家数据底座**：LAFAN1 经 GMR 重定向与 Pinocchio FK 校验、重采样、分段切分及足底穿透和滑移检查，得到本次训练使用的 **125 段** 50 Hz `.npz` 专家数据。AMP 单帧 77D，相邻双帧构成 154D 判别器输入。

<p align="center">
  <img src="docs/figures/v2/system_architecture.png" width="49%" alt="系统总架构" />
  <img src="docs/figures/v2/observation_contract.png" width="49%" alt="观测与部署接口契约" />
</p>

---

## 核心实验与诊断分析

### 1. 默认全向策略与复杂地形 / 抗扰表现（`BaselineV2` vs `V1.1`）

- **工况覆盖**：`BaselineV2` 完整运行全部 **21/21** 历史仿真工况（基础全向 M1、参数扰动 M2、粗糙地形 M3、宽速域 M4、多方向冲量 M5）。
- **粗糙地形与对称性差异**：在 `0.6 m/s` 粗糙地形下，`BaselineV2` 完成全部 `12 s` 测试、支撑时比对称性指数 SI **`7.89%`**；初始 `V1.1` 策略于 **`9.06 s`** 跌倒、SI **`40.60%`**。*（电机模型、域随机化与对称增强联合改进，两代力矩限幅口径和实际运行时长不同；非单因素消融。）*
- **多方向外力抗扰**：`100 / 150 / 200 N` 三个工况各测试一次均未跌倒，其中 `200 N` 工况包含 4 次持续 `0.15 s` 的多方向外力脉冲，冲量大小之和 `120 N·s`。未单独验证恢复判据。

<p align="center">
  <img src="docs/figures/v2/matrix_84_tracking_heatmap.png" width="88%" alt="84 组多策略仿真评测追踪热力图" />
</p>

---

### 2. AMP 步态优化、机械能效与对称性消融（`AmpFull` vs `BaselineV2` / `AmpNoSym`）

<p align="center">
  <img src="media/v2/amp_energy_comparison.gif" width="88%" alt="全向运动策略与含对称增强 AMP 策略 0.5 m/s 前进对照" />
  <br />
  <sub><b>左右分屏对照（前进速度指令 0.5 m/s，10 s 测试）</b>：左为全向运动策略（<code>BaselineV2</code>），右为含对称增强 AMP 策略（<code>AmpFull</code>）。</sub>
</p>

| 0.5 m/s 前进工况指标（10 s） | 全向运动策略 (`BaselineV2`) | AMP 策略 (`AmpFull`) | 相对变化 |
| :--- | :---: | :---: | :---: |
| **机械 CoT** | `0.993` | **`0.439`** | **`−55.8%`** |
| **力矩变化率 RMS** | `819.5 N·m/s` | **`397.3 N·m/s`** | **`−51.5%`** |
| **估算平均平面速率** *(由 CoT 反推)* | `0.524 m/s` | `0.474 m/s` | — |

- **13 种前进工况统计**：在全部 `13/13` 可比前进工况同指令配对中，`AmpFull` 相对 `BaselineV2` 的**机械 CoT 相对变化率中位数为 `−46.8%`**（`−46.84%`），**力矩变化率 RMS 相对变化率中位数为 `−44.2%`**（`−44.18%`）。
- **对称性增强联合消融（`AmpFull` vs `AmpNoSym`）**：高速转向（`vx = 0.4 m/s, wz = 1.0 rad/s`）偏航角速度 RMSE 在无对称增强组为 **`0.514 rad/s`**，在含对称增强组为 **`0.251 rad/s`**；最终偏航课程等级分别为 **`0/10`** 与 **`10/10`**。

> **口径提示**：① 上述对照采用相同速度指令，但两组实际平均速度存在差异（非严格等速对照）；② 机械 CoT 基于关节机械功率计算，不代表真机电池实际能耗；③ 对称性对比属于 PPO 镜像增强及损失项与 AMP 状态转移镜像的联合消融，单 Seed 42。

<p align="center">
  <img src="docs/figures/v2/forward_13_comparison.png" width="49%" alt="13 种前进工况机械 CoT 与力矩变化率对比" />
  <img src="docs/figures/v2/h3_training_curriculum.png" width="49%" alt="训练与课程学习曲线" />
</p>

[中文机械能效图](docs/figures/v2/showcase_cn/forward_13_cn.png) · [中文平移与偏航课程图](docs/figures/v2/showcase_cn/curriculum_cn.png)

---

### 3. 失败案例分析：奖励优化实验与异常步态诊断（`H4-B`）

针对 `AmpFull` 在低速倒走/横移上的停滞问题，`H4-B` 测试了组合调整（双核跟踪奖励 + 降低 AMP 风格权重 + 结构化指令采样 + 支撑交替代理）。**该实验未实现预设步态目标**，500 Hz 接触物理诊断识别出双足同步跳跃退化现象：

<p align="center">
  <img src="media/v2/gait_diagnosis.gif" width="88%" alt="AMP 策略与奖励优化实验策略 0.5 m/s 前进异常步态诊断对照" />
  <br />
  <sub><b>异常步态物理诊断对照（前进指令 0.5 m/s，统计区间 2–10 s）</b>：左为含对称增强 AMP 策略（交替步行），右为奖励优化实验策略（<code>H4-B</code>，退化为双足同步跳跃）。</sub>
</p>

| 0.5 m/s 前进稳态指标（2–10 s） | AMP 策略 (`AmpFull`) | 奖励优化实验策略 (`H4-B 3499`) | 诊断结论 |
| :--- | :---: | :---: | :--- |
| **有效支撑切换** *(20/5 N 滞回 + 60 ms)* | **`23` 次** | **`0` 次** | 未形成交替步态 |
| **双足同步跳跃** | **`0` 次** | **`24` 次** | 退化为持续同步跳跃 |
| **CoM 平均前进速度** | `0.498 m/s` | `0.526 m/s` (`105.1%`) | **仅凭平均速度无法识别该步态异常** |

表中 CoM 速度采用评测契约中的骨盆刚体质心速度，并非整机质心速度。

- **定量诊断方法**：在 500 Hz 物理仿真原生接触力序列上采用 **`20 / 5 N` 接触力滞回阈值**与 **`60 ms` 连续单脚支撑有效判定**，结合同步非支撑完整跳跃检测，对 `1000 / 1500 / 2000 / 3499` 四个检查点执行 44 次确定性闭环筛查（全部契约有效、无跌倒）。
- **核心复盘结论**：四个检查点各有 **`0/5`** 核心工况达到 30% 稳态目标轴有符号完成率筛查门槛，各有 **`0/8`** 纯平移工况达到至少 4 次有效支撑切换。平均速度、回报曲线与存活率不足以单独评价双足步态质量，需要结合足端接触级物理验收指标。H4-A 无正式训练对照，不能定位单个奖励项的因果贡献。

<p align="center">
  <img src="docs/figures/v2/h4_speed_gait.png" width="88%" alt="H4-B 四检查点速度与步态诊断汇总" />
</p>

[中文奖励优化实验评估图](docs/figures/v2/showcase_cn/gait_cn.png)

---

## 快速开始（C++17 / MuJoCo 部署与校验）

依赖 C++17、CMake、yaml-cpp、Eigen3、GLFW、OpenGL、MuJoCo 3.3.6、ONNX Runtime 1.22.0 CPU。先准备冻结候选包中的模型与测试 fixture；模型和依赖获取方式见[复现指南](docs/v2_reproduction.md)。以下为本地已取得候选包的复现示例，不表示模型已经公开分发。

```bash
# 1. 指定本地解压的冻结候选包和依赖路径
export RC=/path/to/extracted/v2_release_candidate
export G1_MODEL_DIR="$RC/models/BaselineV2"
mkdir -p policies/day1_smoke/{exported,params}
cp -n "$RC/models/ctest-day1_smoke/policy.onnx" policies/day1_smoke/exported/policy.onnx
cp -n "$RC/models/ctest-day1_smoke/deploy.yaml" policies/day1_smoke/params/deploy.yaml

# 2. 构建 C++17 推理与 MuJoCo 仿真器（Release）
cmake -S deploy_cpp -B deploy_cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DMUJOCO_ROOT=/path/to/mujoco-3.3.6 \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-1.22.0
cmake --build deploy_cpp/build -j4
ctest --test-dir deploy_cpp/build --output-on-failure

# 3. 运行默认全向策略（BaselineV2）
bash scripts/deploy_baseline_v2.sh --headless --standup-mode direct --cmd 0.5 0 0 --duration 10
```

82 秒演示及 3 张 GIF 使用独立录制、剪辑工具复现，具体工具、输入数据及命令见[视频分镜与剪辑契约](docs/v2_video.md)。

---

## 文档索引

- 技术架构与实验数据说明：[`docs/v2_technical.md`](docs/v2_technical.md)
- 环境配置与复现指南：[`docs/v2_reproduction.md`](docs/v2_reproduction.md)
- 演示视频分镜与剪辑契约：[`docs/v2_video.md`](docs/v2_video.md)
- 版本冻结记录：[`docs/v2_release.md`](docs/v2_release.md)
- 历史基线版本：Tag `v1.1.0`
- 第三方资产与许可证：[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)

所有正式训练对照为单 Seed 42；四组正式训练共 1,376,256,000 个环境交互步。历史矩阵 84 条中 83 条完整运行，1 条提前跌倒；H4 的 44 次功能筛查独立统计。BaselineV2 历史退出码仅保留 `RUNNING`，最终 checkpoint、导出与部署已分别核验。尚未完成真机验证、严格等速机械能效对照或电池能耗测试。
