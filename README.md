# Unitree G1 RL Locomotion

Unitree G1 29-DoF 人形机器人强化学习运动控制。基于 Isaac Lab、PPO、非对称 Actor-Critic 与 HIMLoco 风格速度估计器，实现全向速度跟踪、粗糙地形盲走和扰动鲁棒性控制。通过 C++17 + ONNX Runtime 完成 MuJoCo Sim2Sim 闭环部署，包含五组独立训练策略、四组受控消融及 65 项仿真评测。所有演示均来自 C++ 部署管线。

https://github.com/user-attachments/assets/68a701ac-ef27-4a06-bd1f-d8b549a3b135

[下载原画质演示视频（Release）](https://github.com/zanshi-dev/g1-rl-locomotion/releases/tag/v1.1.0)

<table>
  <tr>
    <th width="50%">粗糙地形盲走</th>
    <th width="50%">足端净空奖励消融</th>
  </tr>
  <tr>
    <td><img src="https://github.com/user-attachments/assets/dde8ea8b-0cfc-4915-b17b-416ecfbaec89" width="480" alt="Full 在 MuJoCo 粗糙地形上盲走"></td>
    <td><img src="https://github.com/user-attachments/assets/dbbb0699-cff9-4120-9642-9523a9e6f076" width="480" alt="Full 与 NoClearance 在平地转向工况中的同步对比"></td>
  </tr>
  <tr>
    <td>仅依赖本体感知与历史观测，实现 Isaac Lab 训练策略在 MuJoCo 中的粗糙地形盲走。</td>
    <td>移除足端净空奖励（<code>feet_clearance</code>）后，相对 Full，平地转向角速度跟踪 RMSE 增加 109.9%，粗糙地形平均最大抬脚高度下降 43.5%。</td>
  </tr>
</table>

## 系统架构

![System Architecture](docs/figures/fig0_system_architecture.svg)

*Isaac Lab 并行训练、ONNX 策略导出与 C++17 MuJoCo Sim2Sim 闭环部署。*

## 算法与物理对齐

- **Asymmetric Actor–Critic**。Actor 输入 480 维，由 96 维本体感知与指令按 term-major 拼接 5 帧历史，首帧回填、最旧帧在前。Critic 输入 210 维，额外使用机身线速度、足接触、地形扫描和 DR 参数。Actor 零特权泄露。
- **HIMLoco 风格速度估计器**。480 维历史编码为机身线速度估计与 16 维 `latent z`。Actor 拼接最新 96 维、`v_hat.detach()` 和 `z`，速度头由训练期真值监督。估计器与 Actor 一起导出为单一计算图，`obs [1,480] → actions [1,29]`。
- **显式 PD**。Isaac Lab 用 `DelayedPDActuatorCfg`，以 5 ms 物理步训练，随机延迟 0–2 个物理步。MuJoCo 以 2 ms 物理步执行 PD，每 10 步更新一次 ONNX 动作目标。关节力矩限幅按模型执行器和关节约束解析。
- **课程**。地形课程积分全回合机身 XY 速率和指令速率，以路程比、速度跟踪与实际摔倒状态升降级。指令课程跨 reset 批次累计，每满 1000 步且至少 256 个实际回合才评估。晋级要求至少 256 个半回合样本、75% 存活率，XY/Yaw 得分门槛分别为 0.78/0.60。
- **跨引擎契约**。Policy 序目标关节通过 `s = joint_ids_map[p]` 对齐 SDK 序 Kp/Kd，MuJoCo 用 `mj_name2id` 解析实际地址。跟踪误差使用机身系速度。摔倒条件为重力投影倾角大于 1.05 rad，或骨盆距下方地形小于 0.35 m，倾角与 Yaw 解耦。训练与 M2 负载工况均选 `torso_link`。

## 消融实验与性能评估

五组均在干净的 `2b32040` 工作树上独立重训。Full 末轮地形等级 6.31、XY 等级 10，线速度估计 XYZ RMSE 为 0.126 / 0.095 / 0.105 m/s。Symmetric 的 XY 等级停在 2，其余四组达到 10。训练曲线来自原始 TensorBoard，其中 NoClearance 的回报定义少一项抬脚奖励。

![五组训练曲线与 Full 线速度估计误差](docs/figures/fig1_training_curves.png)

| 受控对照 | MuJoCo 结果 |
|---|---|
| 速度估计器 · Full → NoEstimator | M2/M3 平均 vx RMSE **0.092 → 0.105 m/s**，平均 wz RMSE **0.183 → 0.239 rad/s**，力矩触顶均为 **1/8** 工况。 |
| Critic 特权信息 · NoEstimator → Symmetric | M2/M3 平均 vx RMSE **0.105 → 0.149 m/s**，平均 wz RMSE **0.239 → 0.254 rad/s**，力矩触顶工况从 **1/8** 增至 **7/8**。 |
| 跨引擎 DR · Full → NoDR | M2 20 ms 延迟的 wz RMSE **0.347 → 0.560 rad/s**（**+61.4%**），Kp×0.85 的平均摆动净空 **2.82 → 1.27 cm**。M3 的 vx RMSE **0.087 → 0.129 m/s**，峰值力矩利用率均为 **100%**。 |
| 足端净空奖励 · Full → NoClearance | M1/yaw 的 wz RMSE **0.211 → 0.443 rad/s**（**+109.9%**）。M3 的平均摆动净空 **3.50 → 1.79 cm**，完整摆动周期的平均峰值净空 **4.353 → 2.458 cm**（**−43.5%**）。 |

实验设定为单 seed（`seed=42`）、每组 4096 envs、3000 iters、294,912,000 env steps，五组合计 1,474,560,000 env steps。全部 65 条运行达到协议时长（M1 10 s，M2 15 s，M3 12 s）。平均 RMSE 为各工况 RMSE 的等权算术平均。变化百分比用完整精度计算，分母为对应 Full 工况的指标值。 [冻结评测 JSON](docs/eval/results.json)

![三组受控消融的 MuJoCo 分组对照](docs/figures/fig2_ablation_mujoco.png)

- **标称与 OOD**。NoDR 的 M1 平均 vx RMSE 为 0.056 m/s，Full 为 0.101 m/s。Full 在 20 ms 延迟和粗糙地形对照中误差更低。Symmetric 相对 NoEstimator 的 M1 平均 vx RMSE 从 0.095 降到 0.071 m/s，同时 M2/M3 的 vx、wz 误差与触顶频次上升。
- **净空与平地波动**。去掉净空奖励后，M1 四个零 Yaw 指令平移工况的平均 wz RMSE 从 0.175 降到 0.109 rad/s，M1 的平均摆动净空由 3.59 降到 1.03 cm。NoClearance 在 M1/yaw 中的完整摆动周期数为零，峰值净空记为缺值，逐样本平均摆动净空为 0.98 cm。
- **Yaw 课程**。原始 TensorBoard 显示五组 3000 轮内均停在 0 级。晋级按 reset 窗口的有效回合统计，需满足上文样本量、存活率与 0.60 跟踪门槛。
- **ONNX 推理耗时**。Full 的 13 个工况中，CPU `Session.Run` 的工况均值再取等权平均为 **36.96 µs**，最高单工况 P99 为 **130.4 µs**。控制循环还包括观测、PD 和物理步进。
- **ONNX 导出一致性**。五组训练结束时的 PyTorch/ONNX 最大绝对差由原始导出日志记录，Full 为 `2.86e−6`，NoEstimator 为 `4.77e−6`，Symmetric 为 `3.81e−6`，NoDR 为 `2.38e−6`，NoClearance 为 `1.91e−6`。

![五策略十三工况的跟踪与净空矩阵](docs/figures/fig3_ood_matrix_heatmap.png)

矩阵以 M1 最大指令幅值 `[0.5 m/s, 0.3 m/s, 0.5 rad/s]` 归一化三轴 RMSE，取三轴 RMS。净空层以 cm 展示完整摆动周期的峰值均值。▲ 表示任一时刻至少一个关节力矩触顶，Symmetric 为 **11/13**。 [CSV](docs/eval/results.csv)、[JSON](docs/eval/results.json)、[逐工况对照表](docs/eval/comparison.md)

## 复现

### 本地构建与交互

系统依赖为 CMake、C++17 编译器、yaml-cpp、Eigen3、GLFW、OpenGL。MuJoCo 3.3.6 解压到 `deploy_cpp/third_party/mujoco/`，ONNX Runtime 1.22.0 CPU 版解压到 `deploy_cpp/third_party/onnxruntime/`。以下命令在仓库根目录执行。 [C++ 构建说明](deploy_cpp/README.md#构建与运行) · [MuJoCo 3.3.6](https://github.com/google-deepmind/mujoco/releases/tag/3.3.6) · [ONNX Runtime C++ 发行包说明](https://onnxruntime.ai/docs/get-started/with-cpp)

本地运行策略前，将已训练导出从训练机器或运行备份恢复到 `logs/<variant>_v2_seed42/`，保留同一运行的 `exported/policy.onnx` 与 `params/deploy.yaml`。Git clone 提供代码与评测结果，策略文件由训练产物提供。下方给出训练与 checkpoint 的 CPU 导出命令。

```bash
cmake -S deploy_cpp -B deploy_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build deploy_cpp/build -j
ctest --test-dir deploy_cpp/build --output-on-failure

python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy onnxruntime matplotlib pandas tensorboard
run=logs/full_v2_seed42
python scripts/verify_onnx_parity.py --policy "$run/exported/policy.onnx"
deploy_cpp/build/g1_sim2sim --model assets/g1/scene_29dof.xml \
  --policy "$run/exported/policy.onnx" --config "$run/params/deploy.yaml" --gui
```

GUI 默认吊带辅助起立。按 Enter 进入 `RL_WALK`，W/S、A/D、Q/E 调整 vx/vy/wz，Space 将速度指令归零，P 施加 +Y 方向 100 N、0.15 s 的骨盆推扰，Backspace 进入仅关节阻尼的 `E_STOP`，R 重置。

### 下载预训练策略

五组预训练 ONNX 策略及配套部署配置已发布至 [v1.1.0 Release](https://github.com/zanshi-dev/g1-rl-locomotion/releases/tag/v1.1.0)。
模型压缩包约 7.05 MiB，无需重新训练。

```bash
bash scripts/download_policies.sh
```

下载脚本自动校验 SHA-256，将模型安装至 `logs/` 下对应目录，不会覆盖已有训练产物。

按照 [C++ 部署说明](deploy_cpp/README.md) 完成构建后，可直接运行 Full 策略：

```bash
deploy_cpp/build/g1_sim2sim \
    --model assets/g1/scene_29dof.xml \
    --policy logs/full_v2_seed42/exported/policy.onnx \
    --config logs/full_v2_seed42/params/deploy.yaml \
    --duration 10 \
    --cmd 0.5 0 0
```

### 演示视频

完成上述 C++ 构建并准备 `logs/{full,nodr,noclearance}_v2_seed42/` 的三组预训练导出。录制需要带 `libx264`、`drawtext` 的 FFmpeg、ffprobe、Fontconfig 和 Noto Sans CJK SC（Ubuntu 包 `fonts-noto-cjk`）。隐藏 GLFW 窗口需要可用的 OpenGL 显示上下文，可使用 WSLg、X11 或 Xvfb（如 `xvfb-run -a bash scripts/record_demo.sh`）。

```bash
bash scripts/record_demo.sh
```

脚本用现有策略按仿真时间锁步录制，每 10 个物理步读回一帧。输出 `media/g1_demo_75s_v2.mp4`、`media/demo_rough_v2.gif`、`media/demo_ablation_v2.gif` 和 `media/ablation_candidates/` 下的三个候选 GIF。主视频为 75 s、1280×720、50 fps，两张 GIF 为 960×540。500 Hz 物理与 50 Hz 推理为仿真调度频率。

单段录制使用 `--record <out.mp4>`。录制模式下，`--duration` 为包含起立与急停在内的仿真总时长，`--cmd-script` 按 20 ms 网格指定从录制起点计时的 `时间:vx,vy,wz` 或末尾的 `时间:estop`。

```bash
run=logs/full_v2_seed42
deploy_cpp/build/g1_sim2sim --model assets/g1/scene_29dof.xml \
  --policy "$run/exported/policy.onnx" --config "$run/params/deploy.yaml" \
  --record /tmp/g1_walk.mp4 --duration 6 --standup-mode harness \
  --cmd-script '1:0.5,0,0;3:0,0.3,0;5:estop'
```

### 云端训练与 CPU 导出

在 Isaac Lab v2.3.0 环境中安装训练包，设置 Unitree ROS 资产路径。各任务启动时记录 `params/run_meta.json`，训练结束后写出 `exported/policy.onnx` 和 `params/deploy.yaml`。

```bash
export UNITREE_ROS_DIR=/root/sj-tmp/work/unitree_ros
python -m pip install -e training
for variant in Full NoEstimator Symmetric NoDR NoClearance; do
  run="logs/${variant,,}_v2_seed42"
  python training/scripts/train.py --headless \
    --task "G1-Locomotion-Rough-${variant}-v0" \
    --seed 42 --num-envs 4096 --max-iterations 3000 --log-dir "$run"
done
```

将五组运行目录拷回本地 `logs/`。在 CPU 环境中可用 checkpoint 复导出单文件 ONNX，脚本同时校验 PyTorch 与 ONNX 的输出。

```bash
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.0 torchvision==0.22.0
python -m pip install -e training
python training/scripts/export_onnx.py logs/full_v2_seed42/model_2999.pt --output /tmp/g1_full_v2.onnx
```

### 完整评测与出图

```bash
args=()
for variant in Full NoEstimator Symmetric NoDR NoClearance; do
  run="logs/${variant,,}_v2_seed42"
  args+=("$variant=$run/exported/policy.onnx:$run/params/deploy.yaml")
done
eval_dir=$(mktemp -d logs/ablation_eval.XXXXXXXX)
python3 scripts/eval_matrix.py --output-dir "$eval_dir" "${args[@]}"
.venv/bin/python scripts/plot_ablation_report.py --results "$eval_dir/results.csv"
```

独立重画归档数据时，默认读取 `docs/eval/results.csv` 与 `logs/*_v2_seed42/events.out.tfevents.*`，输出三张 300 DPI PNG 至 `docs/figures/`。

## 第三方资产

G1 MJCF、网格与配套图像来自 Unitree Robotics 的 `unitree_mujoco`。本地粗糙地形场景通过 MJCF include 引用该模型。 [上游 G1 资产](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1) · [随附的上游许可证](assets/g1/LICENSE)

## 开源许可

- 原创代码及文档：[Apache-2.0](LICENSE)。
- 预训练策略：[Apache-2.0](docs/MODEL_LICENSE.txt)。
- Unitree G1 资产：[BSD-3-Clause](assets/g1/LICENSE)。
- 第三方资产及依赖说明：[Third-Party Notices](THIRD_PARTY_NOTICES.md)。
