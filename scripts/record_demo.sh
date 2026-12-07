#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
export LC_ALL=C.UTF-8

for tool in ffmpeg ffprobe python3 fc-match; do
  command -v "$tool" >/dev/null || { printf 'Missing %s\n' "$tool" >&2; exit 1; }
done
binary=deploy_cpp/build/g1_sim2sim
[[ -x $binary ]] || { printf 'Build deploy_cpp first\n' >&2; exit 1; }
missing=()
for variant in full nodr noclearance; do
  run="logs/${variant}_v2_seed42"
  for file in "$run/exported/policy.onnx" "$run/params/deploy.yaml"; do
    [[ -s $file ]] || missing+=("$file")
  done
done
if (( ${#missing[@]} )); then
  printf 'Restore the matching pretrained policy and deployment config for each run:\n' >&2
  printf '  %s\n' "${missing[@]}" >&2
  exit 1
fi

font='Noto Sans CJK SC'
if [[ $(fc-match -f '%{family[0]}' "$font") != "$font" ]]; then
  printf 'Install fonts-noto-cjk to render the Chinese subtitles.\n' >&2
  exit 1
fi

flat=assets/g1/scene_29dof.xml
rough=assets/g1/scene_29dof_rough.xml
out="$root/media"
mkdir -p "$out/ablation_candidates"
scratch=$(mktemp -d "$out/.demo-v2.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

# 字幕直接读取冻结 Benchmark。画面的片段时长由剪辑参数单独控制。
python3 - > "$scratch/benchmark.txt" <<'PY'
import json
from pathlib import Path

benchmark = json.loads(Path("docs/eval/results.json").read_text())
rows = {(row["policy"], row["suite"], row["case"]): row for row in benchmark}
for policy, suite, case, metric, scale, unit, label, trend in (
    ("NoDR", "M2", "delay_20ms", "rmse_wz", 1, "rad/s", "偏航角速度（RMSE）", "偏航角速度误差"),
    ("NoClearance", "M3", "rough", "mean_peak_swing_clearance_m", 100, "cm", "平均最大抬脚高度", "平均最大抬脚高度"),
    ("NoClearance", "M1", "yaw", "rmse_wz", 1, "rad/s", "偏航角速度（RMSE）", "偏航角速度误差"),
):
    left, right = rows["Full", suite, case], rows[policy, suite, case]
    for row in (left, right):
        print(f"{label} {row[metric] * scale:.3f} {unit}")
    delta = (right[metric] / left[metric] - 1) * 100
    direction = "增加" if delta >= 0 else "下降"
    print(f"{policy} {trend}{direction} {abs(delta):.1f}%")
PY
mapfile -t scores < "$scratch/benchmark.txt"

ff() {
  ffmpeg -nostdin -hide_banner -loglevel error -y -filter_threads 2 -filter_complex_threads 2 "$@"
}

record() {
  local name=$1 policy=$2 model=$3 duration=$4
  shift 4
  local run="logs/${policy,,}_v2_seed42" status=0
  printf 'Recording %s (%s s)\n' "$name" "$duration"
  "$binary" --model "$model" --policy "$run/exported/policy.onnx" --config "$run/params/deploy.yaml" \
    --record "$scratch/$name.mp4" --duration "$duration" "$@" > "$scratch/$name.log" 2>&1 || status=$?
  # 摔倒后保留 E_STOP 的实拍，不在剪辑前丢弃该条素材。
  if (( status != 0 && status != 2 )); then
    cat "$scratch/$name.log" >&2
    return "$status"
  fi
  sed -n '/^Termination reason:/p' "$scratch/$name.log"
  tail -n 1 "$scratch/$name.log"
}

video=(-an -c:v libx264 -preset veryfast -crf 21 -threads 2 -pix_fmt yuv420p -g 100 -r 50)
stamp="drawtext=font='$font':text='1.0× 仿真时间回放 | C++17 | ONNX 50Hz | Physics 500Hz':expansion=none:fontsize=16:fontcolor=white:x=w-tw-17:y=12"
stamp_box="drawbox=x=iw-566:y=0:w=566:h=36:color=0x10141b:t=fill,$stamp"

label() {
  local text=$1 size=$2 x=$3 y=$4 color=${5:-white}
  printf "drawtext=font='%s':text='%s':expansion=none:fontsize=%s:fontcolor=%s:x=%s:y=%s" \
    "$font" "$text" "$size" "$color" "$x" "$y"
}

tag() {
  local text=$1 enable=$2 color=$3
  printf "%s:box=1:boxcolor=%s:boxborderw=9:enable='%s'" "$(label "$text" 22 'w-tw-22' 60)" "$color" "$enable"
}

caption() {
  local source=$1 target=$2 title=$3 detail=$4 extra=${5:-}
  # 中央裁切做 1.25 倍取景，从原帧复制 HUD，保留其时间和速度读数。
  local view='[0:v]split[wide][hudsrc];[wide]crop=1024:576:128:92,scale=1280:720,setsar=1[scene];[hudsrc]crop=400:106:0:0[hud];[scene][hud]overlay=0:0'
  local footer="drawbox=x=0:y=642:w=iw:h=78:color=0x10141b@0.95:t=fill,$(label "$title" 26 28 650),$(label "$detail" 17 28 685 0xc2cede)"
  ff -i "$scratch/$source.mp4" -filter_complex "$view,$stamp_box,$footer$extra" \
    "${video[@]}" "$scratch/$target.mp4"
}

panel() {
  local input=$1
  # 两侧用相同的裁切、比例和 HUD 位置，基准时钟仍来自录制帧。
  printf '[%s:v]setpts=PTS-STARTPTS,split[v%s][h%s];[v%s]crop=1024:640:128:72,scale=640:400,setsar=1[s%s];[h%s]crop=400:106:0:0,scale=226:60[hud%s];[s%s][hud%s]overlay=0:0[p%s]' \
    "$input" "$input" "$input" "$input" "$input" "$input" "$input" "$input" "$input" "$input"
}

pair() {
  local left=$1 right=$2 target=$3 context=$4 other=$5 row=$6 length=$7
  local layout='[p0][p1]hstack=inputs=2:shortest=1,pad=1280:720:0:116:color=0x10141b,drawbox=x=639:y=116:w=2:h=400:color=0x10141b:t=fill'
  local header="$(label '04 / 消融实验对比' 29 24 26),$stamp,$(label "$context" 19 24 75 0xc2cede)"
  local names="$(label 'Full（完整策略）' 23 24 561),$(label "$other" 23 664 561)"
  local metrics="$(label "${scores[row]}" 20 24 601),$(label "${scores[row+1]}" 20 664 601)"
  local footer="$(label '完整评测结果 / Benchmark' 18 24 530 0xc2cede),drawbox=x=24:y=645:w=1232:h=1:color=0x5b6673:t=fill,$(label "${scores[row+2]}" 22 24 668)"
  ff -i "$scratch/$left.mp4" -i "$scratch/$right.mp4" -t "$length" \
    -filter_complex "$(panel 0);$(panel 1);$layout,$header,$names,$metrics,$footer" \
    "${video[@]}" "$scratch/$target.mp4"
}

record walk_rough Full "$rough" 12 --cmd 0.6 0 0
record fsm Full "$flat" 20 --standup-mode harness \
  --cmd-script '1:0.5,0,0;4:-0.3,0,0;7:0,0.3,0;10:0,-0.3,0;13:0,0,0.5;16:0,0,0;17:estop'
record payload Full "$flat" 6 --cmd 0.5 0 0 --payload-mass 3.5 --payload-body torso_link
record friction Full "$flat" 7 --cmd 0.5 0 0 --friction 0.35
record push Full "$flat" 7 --cmd 0.5 0 0 --push-force 120 --push-interval 3 --push-duration 0.15
record full_delay Full "$flat" 15 --cmd 0.5 0 0 --action-delay-ms 20
record nodr_delay NoDR "$flat" 15 --cmd 0.5 0 0 --action-delay-ms 20
record no_clearance NoClearance "$rough" 12 --cmd 0.6 0 0
record full_yaw Full "$flat" 10 --cmd 0 0 0.5
record no_clearance_yaw NoClearance "$flat" 10 --cmd 0 0 0.5

# 原始 HUD 红标由仿真外力状态驱动。按帧读取红标，并从结束帧续标 30 帧。
ff -i "$scratch/push.mp4" -vf 'crop=4:4:1268:68,scale=1:1:flags=area,format=rgb24' \
  -c:v rawvideo -threads 1 -f rawvideo "$scratch/push.rgb"
python3 - "$scratch/push.rgb" > "$scratch/push_timing.txt" <<'PY'
from itertools import groupby
from pathlib import Path
import sys

rgb = Path(sys.argv[1]).read_bytes()
active = [r > 70 and r > 2 * g and r > 2 * b for r, g, b in zip(rgb[::3], rgb[1::3], rgb[2::3])]
pulses = []
for state, group in groupby(range(len(active)), active.__getitem__):
    if state:
        frames = list(group)
        pulses.append((frames[0], frames[-1]))
if len(pulses) != 2 or any(last - first + 1 not in (7, 8) for first, last in pulses):
    sys.exit(f"Unexpected force markers in render: {pulses}")
print("+".join(f"between(n,{first},{last})" for first, last in pulses))
print("+".join(f"between(n,{last+1},{last+30})" for _, last in pulses))
PY
mapfile -t pulse < "$scratch/push_timing.txt"

ff -f lavfi -i 'color=c=0x10141b:s=1280x720:r=50:d=1' -vf \
  "$stamp,$(label 'Unitree G1 RL Locomotion' 51 66 302),$(label 'Isaac Lab 强化学习  /  C++17 MuJoCo 跨引擎部署' 26 68 390 0xc2cede)" \
  "${video[@]}" "$scratch/00_intro.mp4"
caption walk_rough 01_rough '01 / 粗糙地形盲走' 'Full（完整策略）  |  粗糙地形  |  vx = 0.60 m/s'
fsm_tags=",$(tag '吊带辅助起立' 'lt(t,1)' '0x10141b@0.92'),$(tag '零速度指令 | RL_WALK 闭环控制' 'gte(t,16)*lt(t,17)' '0x10141b@0.92'),$(tag 'E_STOP | 仅关节阻尼' 'gte(t,17)' '0x10141b@0.92')"
caption fsm 02_fsm '02 / 状态机与全向速度跟踪' 'FSM  |  吊带辅助  →  RL_WALK  →  E_STOP' "$fsm_tags"
caption payload 03_payload '03 / 扰动鲁棒性测试' '躯干额外负载 +3.5 kg'
caption friction 04_friction '03 / 扰动鲁棒性测试' '低摩擦地面 μ = 0.35'
push_tags=",$(tag '外力推扰 | 120 N × 0.15 s' "${pulse[0]}" '0xa02b15'),$(tag '推扰后响应 / Post-push response' "${pulse[1]}" '0x10141b@0.92')"
caption push 05_push '03 / 扰动鲁棒性测试' '水平推扰 120 N × 0.15 s' "$push_tags"
pair full_delay nodr_delay 06_delay '20 ms 动作延迟  |  评测片段' NoDR 0 11
pair walk_rough no_clearance 07_clearance '粗糙地形抬脚高度  |  评测片段' NoClearance 3 11
pair full_yaw no_clearance_yaw yaw_preview '原地转向  |  wz = +0.50 rad/s  |  评测片段' NoClearance 6 10

# 1 秒片头 + 12 秒粗糙路 + 20 秒 FSM + 20 秒 M2 + 22 秒同屏。
for name in 00_intro 01_rough 02_fsm 03_payload 04_friction 05_push 06_delay 07_clearance; do
  printf "file '%s.mp4'\n" "$name"
done > "$scratch/concat.txt"
ff -f concat -safe 1 -i "$scratch/concat.txt" -c copy -movflags +faststart "$scratch/g1_demo_75s_v2.mp4"
if (( $(wc -c < "$scratch/g1_demo_75s_v2.mp4") >= 30000000 )); then
  ff -i "$scratch/g1_demo_75s_v2.mp4" -c:v libx264 -preset veryfast -crf 26 -threads 2 -pix_fmt yuv420p \
    -movflags +faststart "$scratch/compact.mp4"
  mv -- "$scratch/compact.mp4" "$scratch/g1_demo_75s_v2.mp4"
fi
(( $(wc -c < "$scratch/g1_demo_75s_v2.mp4") < 30000000 )) || { printf 'MP4 exceeds 30 MB\n' >&2; exit 1; }

gif() {
  local input=$1 offset=$2 output=$3 setting fps duration colors blur filter
  # 用帧率、色盘和去纹理控制体积，画面始终铺满 960×540。
  for setting in '15 4.8 64 0' '15 4.8 32 0' '12 4.5 24 1' '12 4.0 16 1.5' '12 4.0 12 2'; do
    read -r fps duration colors blur <<< "$setting"
    filter="[0:v]fps=$fps,scale=960:540:flags=lanczos"
    if [[ $blur != 0 ]]; then
      # 只平滑运动区域，保留 HUD 与 Benchmark 字幕的边缘。
      filter+=",split[base][motion];[motion]crop=960:254:0:132,gblur=sigma=$blur[soft];[base][soft]overlay=0:132"
    fi
    ff -ss "$offset" -t "$duration" -i "$scratch/$input.mp4" \
      -filter_complex "$filter,split[a][b];[a]palettegen=max_colors=$colors:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" \
      -gifflags +offsetting+transdiff -final_delay "$(( (100 + fps / 2) / fps ))" -loop 0 "$scratch/$output.gif"
    if (( $(wc -c < "$scratch/$output.gif") < 3000000 )); then return; fi
  done
  printf '%s.gif exceeds 3 MB\n' "$output" >&2
  return 1
}
gif 01_rough 5.8 demo_rough_v2
gif 06_delay 2.8 full_vs_nodr_delay20ms
gif 07_clearance 4.4 full_vs_noclearance_m3
gif yaw_preview 2.4 full_vs_noclearance_m1_yaw
cp -- "$scratch/full_vs_noclearance_m1_yaw.gif" "$scratch/demo_ablation_v2.gif"

python3 - "$scratch" <<'PY'
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
for path in (*root.glob("*.gif"), root / "g1_demo_75s_v2.mp4"):
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames,duration", "-of", "json", str(path),
    ])
    stream, = json.loads(result)["streams"]
    size = (stream["width"], stream["height"])
    duration = float(stream["duration"])
    fps = Fraction(stream["r_frame_rate"])
    frames = int(stream["nb_frames"])
    if path.suffix == ".mp4":
        valid = size == (1280, 720) and (duration, fps, frames) == (75, 50, 3750)
    else:
        # GIF 的帧时长以厘秒交替存储，使用实际帧数和总时长复核。
        valid = size == (960, 540) and 3.98 <= duration <= 6.01 and 11.9 <= frames / duration <= 15.1
    if not valid:
        sys.exit(f"Unexpected format for {path.name}: {stream}")
    print(path.name, path.stat().st_size, stream)
PY

for file in g1_demo_75s_v2.mp4 demo_rough_v2.gif demo_ablation_v2.gif; do
  mv -- "$scratch/$file" "$out/$file"
done
for file in full_vs_nodr_delay20ms full_vs_noclearance_m3 full_vs_noclearance_m1_yaw; do
  mv -- "$scratch/$file.gif" "$out/ablation_candidates/$file.gif"
done
