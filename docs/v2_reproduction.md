# v2 复现命令

以下命令在候选源码工作树的根目录执行。先解压候选证据，设置绝对路径 `RC=/path/to/extracted/v2_release_candidate`。冻结引用为 H3 `c4ed0b92099917a0fe6d97010464bac757f5c34e`、H4 v1 `00c3fb5dfa050c194e4cdadbed197def5acdf0fb`、H4 v1.1 `88b81da4a97be8e71ed5d509cc05379f20024134` 和 H4 v1.2 `ccbee86039258ea40ce49ffd11124ec29db301e7`。

## CPU 部署、CTest 与 parity

安装本机 C++17、CMake、yaml-cpp、Eigen3、GLFW、OpenGL。将 MuJoCo 3.3.6、ONNX Runtime 1.22.0 CPU 下载目录填入变量。原官方 CTest 使用 day1 smoke fixture。候选包携带这组文件，另有 BaselineV2 正式部署文件。

```bash
# 在需要补齐 fixture 的新工作树执行。
mkdir -p policies/day1_smoke/{exported,params}
cp -n "$RC/models/ctest-day1_smoke/policy.onnx" policies/day1_smoke/exported/policy.onnx
cp -n "$RC/models/ctest-day1_smoke/deploy.yaml" policies/day1_smoke/params/deploy.yaml

cmake -S deploy_cpp -B deploy_cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DMUJOCO_ROOT=/path/to/mujoco-3.3.6 -DONNXRUNTIME_ROOT=/path/to/onnxruntime-1.22.0
cmake --build deploy_cpp/build -j4
ctest --test-dir deploy_cpp/build --output-on-failure -V

mkdir -p .audit/release_repro
export G1_MODEL_DIR="$RC/models/BaselineV2"
scripts/deploy_baseline_v2.sh --headless --standup-mode direct --duration 3 --cmd 0 0 0 \
  --json-out .audit/release_repro/stand.json
scripts/deploy_baseline_v2.sh --headless --standup-mode direct --duration 3 --cmd 0.5 0 0 \
  --json-out .audit/release_repro/forward.json
python scripts/verify_onnx_parity.py --policy "$G1_MODEL_DIR/policy.onnx" \
  --cpp-bin deploy_cpp/build/test_onnx_parity
```

Checkpoint CPU 复导使用配有 PyTorch CPU、RSL-RL、ONNX、ONNX Runtime 的 Python，正式部署 YAML 取原训练导出。

```bash
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH="$PWD/training"
python training/scripts/export_onnx.py /path/to/BaselineV2/model_3499.pt \
  --output .audit/release_repro/policy_reexport.onnx
python - /path/to/BaselineV2/model_3499.pt "$RC/models/BaselineV2/policy.onnx" <<'PY'
import sys
from g1_locomotion.utils.export_deploy import ExportableEstimatorPolicy, load_cpu_policy, verify_onnx

module = ExportableEstimatorPolicy(load_cpu_policy(sys.argv[1])).cpu().eval()
print(verify_onnx(module, sys.argv[2]))
PY
```

## 历史矩阵与图表

下面的复现命令写入新目录。本次交付重新使用了历史结果和日志。原版矩阵的 C++ 指令驱动入口也保留。

```bash
python scripts/v2_release_report.py --package "$RC" --plot-only

python scripts/v2_release_report.py --package .audit/release_repro/report \
  --project /path/to/original/g1-rl-locomotion \
  --h3-logs /path/to/cloud_archive/extracted/g1-rl-locomotion/logs \
  --h4-screens /path/to/h4_b_seed42_v12_run02_screen \
  --mujoco-python /path/to/python_with_mujoco_3_3_6

python scripts/eval_matrix.py --suite v2 --output-dir .audit/release_repro/matrix \
  "BaselineV2=$RC/models/BaselineV2/policy.onnx:$RC/models/BaselineV2/deploy.yaml" \
  "AmpFull=$RC/models/AmpFull/policy.onnx:$RC/models/AmpFull/deploy.yaml" \
  "AmpNoSym=$RC/models/AmpNoSym/policy.onnx:$RC/models/AmpNoSym/deploy.yaml" \
  "V1.1=$RC/models/V1.1-reference/policy.onnx:$RC/models/V1.1-reference/deploy.yaml"
```

绘图依赖 NumPy、Matplotlib；原始 H3 训练曲线解析还需要 TensorBoard。历史 H4 的固定工况配置位于 `scripts/h4_screen_cases.json`，执行程序为 `scripts/eval_h4.py`。需要原诊断 C++ 和对应 checkpoint 元数据，键值与文件参数见 `python scripts/eval_h4.py --help`。截图和报表可直接使用已有评估结果。

## Isaac 训练归档命令

以下命令描述原训练配置。训练依赖 Isaac Lab 2.3.0/RSL-RL 3.0.1、已核验的 G1 URDF 和 125 个 50 Hz 专家片段。完整准备流程见源码 `docs/v2_cloud_runbook.md` 和 `scripts/motion/README.md`。H3 训练使用 H3 冻结工作树，H4-B 使用 H4 v1.2 冻结工作树。

```bash
python -m pip install -e training
export G1_URDF_PATH=/path/to/g1_29dof.urdf
export G1_AMP_MOTION_DIR=/path/to/50hz_v2
python training/scripts/preflight_isaaclab.py --headless --motion_dir "$G1_AMP_MOTION_DIR"

# H3。每个任务单独从零开始。
for variant in BaselineV2 AmpFull AmpNoSym; do
  python training/scripts/train.py --task "G1-Locomotion-Rough-${variant}-v0" \
    --num-envs 4096 --max-iterations 3500 --seed 42 --headless \
    --log-dir "logs/repro_${variant}_seed42" || break
done

# H4-B。正式 run02 使用同样的环境数、seed 和更新数。
python training/scripts/train.py --task G1-Locomotion-Rough-AmpH4-v0 \
  --num-envs 4096 --max-iterations 3500 --seed 42 --device cuda:0 --headless \
  --log-dir logs/repro_h4_b_seed42
```
