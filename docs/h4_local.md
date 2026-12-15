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

省略 `--cases` 会运行 `scripts/h4_screen_cases.json` 中的 11 个确定性工况。每条 10 s，分别报告 0–2 s 和 2–10 s，核心五项有单独标记。自定义病例仍支持固定命令及连续切换。训练继续决策使用确定性 ONNX 闭环结果。

`--course-ranges` 读取模型名到实际 `params/model_<iter>.json` 的路径或对象映射。默认识别同次运行目录中的 checkpoint 导出及快照。外部配对时在元数据中提供匹配的 `onnx_sha256`。只有能识别同一 checkpoint 时才从 `effective_config.sampling.live_ranges` 标记 in-domain/OOD。其余标记 `unknown`。范围比较基于请求命令，YAML 限幅的实际值单独记录。

结果区分指标计算、契约与功能达标。病例可配置 `"functional_thresholds":[{"phase":1,"window":"steady","metric":"com_completion_vx","min":0.7}]`。未配置门槛的功能判定留空，已识别的真实摔倒计为功能失败。批量退出 1 表示有契约异常，退出 2 表示契约有效但有显式功能门槛未达到。原始轨迹、报告和可计算的诊断结果保留，截断轨迹仅用有观测的区间计算。

默认 direct reset，harness 仅用于固定指令并单列。开启 `--verify-diagnostic` 会比较记录开关的控制摘要。支撑代理由相邻 50 Hz 步离线计算，500 Hz 事件独立报告。若原生尾帧只有位姿，最后一个奖励时刻留空。

## Gate 0 验证需求

- Gate 0-A 使用 H4-B、64 环境、20 轮，核对真实配置、四核奖励、77D/154D AMP、480D 输入、213D Critic、ONNX 导出、有限值和完成标记。在无额外控制步时，方向统计应共 30,720 样本、614.4 env·s。
- Gate 0-B 使用独立短探针，覆盖局部 reset、主动 timeout、真实终止、同值重采样、命令切换、推扰后根状态缓存、未重置环境历史和奖励时刻接触缓存。20 轮正常采集仅对应 9.6 s 控制时间，timeout 需主动触发。
