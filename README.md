# G1 Rough Locomotion

Unitree G1 29-DoF 粗糙地形速度跟踪。云端训练全向策略，单文件 ONNX 在本地 CPU 上闭环运行，使用同一套 M1/M2/M3 工况比较五个独立重训策略。

```text
+-------------------------------------+    +--------------------------+    +-----------------------------------+
| Cloud: Isaac Lab v2.3.0 + RSL-RL     |    | policy.onnx (opset 18)   |    | Local: C++17 MuJoCo + ORT CPU     |
| 3.0.1 / PhysX 200 Hz / policy 50 Hz  | -> | deploy.yaml              | -> | explicit PD 500 Hz / ONNX 50 Hz   |
+-------------------------------------+    +--------------------------+    +-----------------------------------+
```

## 算法与物理对齐

- **Asymmetric Actor–Critic**。Actor 输入 480 维，由 96 维本体感知与指令按 term-major 拼接 5 帧历史，首帧回填、最旧帧在前。Critic 输入 210 维，额外使用机身线速度、足接触、地形扫描和 DR 参数。Actor 零特权泄露。
- **HIMLoco 风格速度估计器**。480 维历史编码为机身线速度估计与 16 维 `latent z`。Actor 拼接最新 96 维、`v_hat.detach()` 和 `z`，速度头由训练期真值监督。估计器与 Actor 一起导出为单一计算图，`obs [1,480] → actions [1,29]`。
- **显式 PD**。Isaac Lab 用 `DelayedPDActuatorCfg`，以 5 ms 物理步训练，随机延迟 0–2 个物理步。MuJoCo 以 2 ms 物理步执行 PD，每 10 步更新一次 ONNX 动作目标。关节力矩限幅按模型执行器和关节约束解析。
- **课程**。地形课程积分全回合机身 XY 速率和指令速率，以路程比、速度跟踪与实际摔倒状态升降级。指令课程跨 reset 批次累计，每满 1000 步且至少 256 个实际回合才评估。晋级要求至少 256 个半回合样本、75% 存活率，XY/Yaw 得分门槛分别为 0.78/0.60。
- **跨引擎契约**。Policy 序目标关节通过 `s = joint_ids_map[p]` 对齐 SDK 序 Kp/Kd，MuJoCo 用 `mj_name2id` 解析实际地址。跟踪误差使用机身系速度。摔倒条件为重力投影倾角大于 1.05 rad，或骨盆距下方地形小于 0.35 m，倾角与 Yaw 解耦。训练与 M2 负载工况均选 `torso_link`。

## Stage 4 消融

五组在 `2b32040` 上独立重训。Full 末轮地形等级 6.31、XY 等级 10，线速度估计 XYZ RMSE 为 0.126 / 0.095 / 0.105 m/s。Symmetric 的 XY 等级停在 2，其余四组达到 10。NoClearance 的回报少一项抬脚奖励。

![五组训练曲线与 Full 线速度估计误差](docs/figures/fig1_training_curves.png)

| 受控对照 | MuJoCo 结果 |
|---|---|
| 架构与估计器 · Full → NoEstimator → Symmetric | M2/M3 平均 vx RMSE **0.092 → 0.105 → 0.149 m/s**，平均 wz RMSE **0.183 → 0.239 → 0.254 rad/s**。力矩触顶 **1 → 1 → 7 / 8** 工况。 |
| 跨引擎 DR · Full → NoDR | M2 20 ms 的 wz RMSE **0.347 → 0.560 rad/s**，Kp×0.85 的平均摆动净空 **2.82 → 1.27 cm**，M3 的 vx RMSE **0.087 → 0.129 m/s**，M3 峰值力矩利用率均为 **100%**。 |
| 物理奖励 · Full → NoClearance | M1/M3 平均摆动净空分别为 **3.59 / 3.50 → 1.03 / 1.79 cm**，M1/yaw 的 wz RMSE **0.211 → 0.443 rad/s**。 |

实验设定为 `seed=42, 4096 envs, 3000 iters, 1.47B env steps`。每轮每环境 24 步，每组 294.912M env steps，1.47B 为五组合计。全部 65 条运行达到协议时长，M1 每工况 10 s，M2 为 15 s，M3 为 12 s。各工况等权汇总。

![三组受控消融的 MuJoCo 分组对照](docs/figures/fig2_ablation_mujoco.png)

- **标称与 OOD**。NoDR 的 M1 平均 vx RMSE 为 0.056 m/s，Full 为 0.101 m/s。Full 在 20 ms 延迟和粗糙地形对照中误差更低。Symmetric 相对 NoEstimator 的 M1 平均 vx RMSE 从 0.095 降到 0.071 m/s，同时 M2/M3 的 vx、wz 误差与触顶频次上升。Critic 对称性的归因使用 **NoEstimator ↔ Symmetric**，估计器的归因使用 **Full ↔ NoEstimator**。
- **净空与平地波动**。去掉净空奖励后，M1 四个平移工况的无指令 Yaw RMSE 从 0.175 降到 0.109 rad/s，平均摆动净空降低。M1/yaw 的 NoClearance 没有完整摆动周期，仍有 0.98 cm 的逐样本平均摆动净空。
- **Yaw 课程**。五组 3000 轮内的 Yaw 等级均为 0。门控要求持续时间合格回合的平均 Yaw 跟踪得分达到 0.60。末轮用日志 `track_ang_vel_z / (0.75 × alive / 0.15)` 估算的整体得分为 0.511–0.589，Full 为 0.555。实际门控按窗口内有效回合计分。
- **部署延迟**。Full 的 13 个工况均值等权平均为 **36.96 µs**，最大单工况 P99 为 **130.4 µs**，均来自 CPU ONNX 推理计时。

![五策略十三工况的跟踪与净空矩阵](docs/figures/fig3_ood_matrix_heatmap.png)

矩阵以 M1 最大指令幅值 `[0.5 m/s, 0.3 m/s, 0.5 rad/s]` 归一化三轴 RMSE，取三轴 RMS。净空层以 cm 展示完整摆动周期的峰值均值。▲ 表示任一时刻至少一个关节力矩触顶，Symmetric 为 **11/13**。 [CSV](docs/eval/results.csv)、[JSON](docs/eval/results.json)、[逐工况对照表](docs/eval/comparison.md)

## 复现

### 本地构建与交互

系统依赖为 CMake、C++17 编译器、yaml-cpp、Eigen3、GLFW、OpenGL。MuJoCo 3.3.6 与 ONNX Runtime 1.22.0 的发行包放在 `deploy_cpp/third_party/`。以下命令在仓库根目录执行。 [C++ 构建说明](deploy_cpp/README.md#构建与运行)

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

GUI 按 Enter 进入 RL，W/S、A/D、Q/E 调整 vx/vy/wz，Space 归零，P 施加 +Y 方向 100 N、0.15 s 的骨盆推扰，Backspace 急停，R 重置。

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
python3 scripts/eval_matrix.py --output-dir logs/ablation_eval_full "${args[@]}"
.venv/bin/python scripts/plot_ablation_report.py --results logs/ablation_eval_full/results.csv
```

独立重画归档数据时，默认读取 `docs/eval/results.csv` 与 `logs/*_v2_seed42/events.out.tfevents.*`，输出三张 300 DPI PNG 至 `docs/figures/`。
