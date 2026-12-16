# 82 秒演示录制方案

画面以现有 C++ MuJoCo 录制为主。图表来自候选包，案例间采用相同画幅、相机与颜色。每个独立物理对照统一取 10 秒原片，片中标出剪辑时间。字幕显示「仿真」「Seed 42」及正在播放的策略名称。

| 成片时间 | 画面 | 策略与命令 | 遥测与字幕 |
| --- | --- | --- | --- |
| 00–08 s | G1 和简化系统架构 | BaselineV2 平地站立 | 480D 历史，50 Hz ONNX，500 Hz 物理 |
| 08–25 s | 默认策略平地闭环，前进和倒走分镜 | BaselineV2，分别 +0.5 / −0.3 m/s | 请求 vx、机身三轴 RMSE、结束原因，保留原播放速度 |
| 25–35 s | 粗糙地形原片 | BaselineV2，+0.6 m/s | M3、相对地形、原窗口时长 |
| 35–50 s | 正向同步并排及 CoT/力矩变化率图 | BaselineV2、AmpFull，+0.5 m/s | 机械 CoT、N·m/s、历史测得平面速率大小；指标是原 10 s M1 统计 |
| 50–60 s | 对称性消融与课程图 | AmpFull、AmpNoSym，+0.5 m/s | PPO 和 AMP 镜像联合消融，课程级和种子 |
| 60–76 s | H4-B 正向同步跳跃、核心倒走、四 checkpoint 图 | H4-B 3499，+0.5 / −0.3 m/s | 历史稳态 CoM 有符号速度、20/5 N 接触定义、60 ms 有效支撑切换、同步跳跃数 |
| 76–82 s | 证据索引、范围和结尾 | 静态图 | 真机部署未完成、H4-A 无正式对照、单 Seed |

## 原片录制

使用部署二进制已有 `--record`。WSLg、X11 或 Xvfb 提供隐藏 GLFW 上下文，FFmpeg 需要 libx264。每段记录视频和原生 JSON，使用 ffprobe 检查分辨率、50 fps 与帧数。以下从候选工作树根目录运行。 `--cmd-script` 支持绝对仿真时间和命令切换，时间为 20 ms 的整数倍。

```bash
mkdir -p .audit/v2_video
binary=deploy_cpp/build/g1_sim2sim
flat=assets/g1/scene_29dof.xml
rough=assets/g1/scene_29dof_rough.xml
out=.audit/v2_video
record() {
  local name=$1 model=$2 scene=$3 duration=$4 schedule=$5
  "$binary" --model "$scene" --policy "$RC/models/$model/policy.onnx" \
    --config "$RC/models/$model/deploy.yaml" --record "$out/$name.mp4" \
    --duration "$duration" --standup-mode direct --cmd-script "$schedule" \
    --json-out "$out/$name.json"
}
record baseline_stand BaselineV2 "$flat" 10 '0:0,0,0'
record baseline_forward BaselineV2 "$flat" 10 '0:0.5,0,0'
record baseline_backward BaselineV2 "$flat" 10 '0:-0.3,0,0'
record baseline_rough BaselineV2 "$rough" 12 '0:0.6,0,0'
record ampfull_forward AmpFull "$flat" 10 '0:0.5,0,0'
record ampnosym_forward AmpNoSym "$flat" 10 '0:0.5,0,0'
record h4_forward H4-B/3499 "$flat" 10 '0:0.5,0,0'
record h4_backward H4-B/3499 "$flat" 10 '0:-0.3,0,0'
record baseline_switch BaselineV2 "$flat" 12 '0:0.5,0,0;6:-0.3,0,0'
ffprobe -v error -show_entries stream=width,height,r_frame_rate,nb_frames "$out/baseline_forward.mp4"
```

原生 JSON 包含存活时长、终止原因、RMSE、机械功率、CoT、力矩变化率、净空及接触汇总。2–10 s 的 H4 数值取自历史诊断 `h4_checkpoint_windows.csv`，在画面标明「归档同工况」。若需要逐帧叠加，使用原有本地 50 Hz 诊断 trace 的 `time`、请求/实际指令、骨盆 CoM 速度、双足接触与力矩，先核对策略 SHA、初始化、窗口及 tick。剪辑沿用 `scripts/record_demo.sh` 的 FFmpeg 做法；该旧脚本的预设素材对应 v1.1。完整 82 秒成片由剪辑环节完成。
