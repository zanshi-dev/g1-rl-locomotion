# G1 v2 云端训练与 Sim2Sim 评测

在单张 RTX 4090 上使用 Isaac Lab v2.3.0、RSL-RL 3.0.1。云端与 WSL 使用同一仓库 commit。所有命令除标明外均在仓库根目录执行。

## 1. 同步模型与专家运动

从 WSL 同步 `50hz_v2/` 中的 125 段 50 Hz NPZ、正式 `g1_29dof.urdf` 和 URDF 引用的 `meshes/`。将 `CLOUD`、`REMOTE_REPO`、`LOCAL_G1_URDF` 改为实际路径。当前 `assets/g1/meshes/` 包含该 URDF 引用的全部 STL 文件。

```bash
CLOUD=ubuntu@your-4090-host
REMOTE_REPO=/home/ubuntu/work/g1-rl-locomotion
LOCAL_G1_URDF=/home/zanshi/third_party/unitree_g1_urdf/g1_29dof.urdf

rsync -aR -- logs/motion/lafan1_gmr/50hz_v2/ "$CLOUD:$REMOTE_REPO/"
ssh "$CLOUD" mkdir -p "$REMOTE_REPO/logs/g1_urdf/meshes"
rsync -a -- "$LOCAL_G1_URDF" "$CLOUD:$REMOTE_REPO/logs/g1_urdf/g1_29dof.urdf"
rsync -a -- assets/g1/meshes/ "$CLOUD:$REMOTE_REPO/logs/g1_urdf/meshes/"
```

在云端激活 Isaac Lab v2.3.0 的 Python 环境，安装训练包并校验资产。

```bash
python -m pip install -e training
export G1_URDF_PATH="$PWD/logs/g1_urdf/g1_29dof.urdf"
export G1_AMP_MOTION_DIR="$PWD/logs/motion/lafan1_gmr/50hz_v2"

printf '%s  %s\n' e1dc89366bf96aa33ba4ef211884f6d81320ddd2ac6f8b1ad82986e64008be31 \
  "$G1_URDF_PATH" | sha256sum -c -
test "$(find "$G1_AMP_MOTION_DIR" -maxdepth 1 -type f -name '*.npz' | wc -l)" -eq 125
```

临时切换专家数据目录可传 `--motion_dir <path>`，其优先级高于 `G1_AMP_MOTION_DIR`。

## 2. Gate 0 与 Gate 1

**Gate 0** 先启动 Isaac Sim，检查四个 v2 任务的 Gym 注册、配置实例、关键参数和资产。预检成功后自动启动 AmpDebug，以 60 秒为训练快验目标。AmpDebug 使用 64 个环境、20 轮迭代、64 样本判别器批次和 4096 条转移的 replay 容量。验证 rollout、PPO/AMP 更新及 ONNX/YAML 导出完成，检查日志中的 AMP 指标均为有限值。

```bash
python training/scripts/preflight_isaaclab.py --headless --motion_dir "$G1_AMP_MOTION_DIR" && \
time python training/scripts/train.py --task G1-Locomotion-Rough-AmpDebug-v0 \
  --headless --num-envs 64 --max-iterations 20 --seed 42 \
  --motion_dir "$G1_AMP_MOTION_DIR" --log-dir logs/v2_amp_debug_gate0
```

**Gate 1** 使用 AmpFull 和 4096 个环境训练 300 轮。预热后分别检查 `Loss/amp_expert_acc` 和 `Loss/amp_policy_acc` 是否落入 `[0.60, 0.88]`，`Curriculum/cmd_level_yaw` 是否大于 0，以及 `Loss/amp_style_reward` 是否较初期上升且全程为有限值。

```bash
python training/scripts/train.py --task G1-Locomotion-Rough-AmpFull-v0 \
  --headless --num-envs 4096 --max-iterations 300 --seed 42 \
  --log-dir logs/v2_amp_full_gate1
tensorboard --logdir logs/v2_amp_full_gate1 --host 127.0.0.1
```

## 3. 正式训练与 ONNX 导出

三组分别从头训练，统一使用 4096 个环境、seed 42、3500 轮。AmpFull 与 AmpNoSym 共享同一环境，AmpNoSym 同时关闭 PPO 对称增强/镜像损失与 AMP 转移镜像。

```bash
for variant in BaselineV2 AmpFull AmpNoSym; do
  python training/scripts/train.py --task "G1-Locomotion-Rough-${variant}-v0" \
    --headless --num-envs 4096 --max-iterations 3500 --seed 42 \
    --log-dir "logs/v2_${variant}_seed42" || break
done
```

训练完成后，每组产出 `exported/policy.onnx` 与 `params/deploy.yaml`。用 checkpoint 复导 ONNX 时，在装有训练包的 CPU 环境执行下列命令。`deploy.yaml` 取同一次训练的产物。

```bash
for variant in BaselineV2 AmpFull AmpNoSym; do
  run="logs/v2_${variant}_seed42"
  python training/scripts/export_onnx.py "$run/model_3499.pt" \
    --output "$run/exported/policy.onnx" || break
done
```

## 4. 回传 WSL 与完整评测

在 WSL 使用第 1 节的 `CLOUD`、`REMOTE_REPO`，回传策略、部署配置与训练元数据。C++ 依赖和版本见 [部署构建说明](../deploy_cpp/README.md#构建与运行)。

```bash
policies=()
for variant in BaselineV2 AmpFull AmpNoSym; do
  run="logs/v2_${variant}_seed42"
  mkdir -p "$run/exported" "$run/params"
  rsync -a -- "$CLOUD:$REMOTE_REPO/$run/exported/policy.onnx" "$run/exported/"
  rsync -a -- "$CLOUD:$REMOTE_REPO/$run/params/" "$run/params/"
  policies+=("$variant=$run/exported/policy.onnx:$run/params/deploy.yaml")
done

cmake -S deploy_cpp -B deploy_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build deploy_cpp/build -j
python3 scripts/eval_matrix.py --suite v2 --output-dir logs/eval_matrix_v2_seed42 "${policies[@]}"
```

该命令按完整工况时长运行 M1–M5，输出 `results.csv`、`results.json`、`comparison.md` 与各工况运行日志。
