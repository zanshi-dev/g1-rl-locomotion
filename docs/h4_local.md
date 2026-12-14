# H4 v1 本地接口

`G1-Locomotion-Rough-AmpH4-v0` 为 B，`G1-Locomotion-Rough-AmpH4NoSupport-v0` 为 A。两者的 Runner、原始 AMP 专家和部署契约相同。支撑项权重分别为 0.25 和 0。原 H3 的任务 ID 及 `scripts/eval_matrix.py` 保持原有用法。

训练使用现有 `training/scripts/train.py`。授权后，H4 初次实际解析环境会生成 `params/deploy_initial.yaml`，每个 checkpoint 保存后附带 `params/model_<iter>.json`，记录该时刻课程范围、方向暴露和运行阶段。最终导出会核对实际部署 YAML。运行成功仍以监督进程退出码和完成信号为准。

CPU 导出读取实际 checkpoint，自动与它同次运行的 `params/deploy_initial.yaml` 配对。输出为独立的 `exported/model_<iter>/policy.onnx` 和 `deploy.yaml`。也可以通过 `--deploy-config` 明确指定同次运行的 YAML。

```bash
PYTHONPATH=training python training/scripts/export_onnx.py /path/to/run/model_1000.pt
```

扩展 CPU 评估使用 `scripts/eval_h4.py`。诊断二进制来自 H3 冻结提交的 `deploy_cpp/` 加 H3 归档内的 `diagnostics.diff`。应用到独立副本后，使用原 MuJoCo 与 ONNX Runtime 构建。历史源码入口分别为 `h3_diagnostics.zip` 的 `code/common.py`、`code/metrics.py` 及 `h3_gait_validation.zip` 的 `code/contact_modes.py`。已有解包目录可以直接传入。下面的病例文件同时示范固定指令和同一条轨迹中的无 reset 切换。

```json
[
  {"name":"backward", "duration_s":10, "schedule":[[0,-0.3,0,0]]},
  {"name":"switch", "duration_s":10, "schedule":[[0,0.5,0,0],[5,-0.3,0,0]]}
]
```

```bash
PYTHONPATH=training python scripts/eval_h4.py B=/path/to/policy.onnx:/path/to/deploy.yaml \
  --cases /path/to/cases.json --binary /path/to/diagnostic/g1_sim2sim \
  --d1-code /path/to/h3_diagnostics/code --gait-code /path/to/gait_validation/code \
  --output-dir /path/to/new-directory
```

可追加多个模型。可选 `--course-ranges` 提供每个模型在训练日志中的实际范围，格式为模型名映射到 `[[vx_min,vx_max],[vy_min,vy_max],[wz_min,wz_max]]`。未提供历史范围时，OOD 留空。病例可以显式设置 `bypass_yaml_limits`，同时保留实际命令及限幅状态。默认 direct reset，harness 仅用于固定指令并单列。另可开启 `--verify-diagnostic` 对比关闭与打开记录时的控制摘要。支撑代理从相邻 50 Hz 步离线计算，独立于 500 Hz 事件。若原生尾帧只有位姿，最后一个奖励时刻标为缺测。
