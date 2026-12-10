#!/usr/bin/env python3
"""Run the v1 or v2 MuJoCo matrix for one or more named policy exports."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
METRICS = (
    "survival_s", "termination", "rmse_vx", "rmse_vy", "rmse_wz", "onnx_mean_us", "onnx_p99_us",
    "peak_torque_sat_ratio", "leg_torque_sat_ratio", "peak_torque_util", "push_impulse_ns",
    "mean_swing_foot_clearance_m", "mean_peak_swing_clearance_m", "max_foot_z_m",
)
V2_METRICS = (
    ("cot", "CoT"),
    ("mech_power_w", "Mechanical power (W)"),
    ("torque_rate_rms", "Torque rate RMS (N·m/s)"),
    ("all_torque_sat_ratio", "All-joint torque sat"),
    ("gait_si_duty_pct", "Duty SI (%)"),
    ("gait_si_grf_pct", "Normal GRF SI (%)"),
    ("foot_slip_mps", "Foot slip (m/s)"),
)


@dataclass(frozen=True)
class Case:
    suite: str
    name: str
    duration: float
    command: tuple[float, float, float]
    options: tuple[str, ...] = ()


def cases():
    for name, command in (
        ("forward", (0.5, 0.0, 0.0)), ("backward", (-0.3, 0.0, 0.0)),
        ("left", (0.0, 0.3, 0.0)), ("right", (0.0, -0.3, 0.0)), ("yaw", (0.0, 0.0, 0.5)),
    ):
        yield Case("M1", name, 10.0, command)
    for name, options in (
        ("payload", ("--payload-mass", "3.5", "--payload-body", "torso_link")),
        ("friction", ("--friction", "0.35")),
        ("kp", ("--kp-scale", "0.85")),
        ("delay_10ms", ("--action-delay-ms", "10")),
        ("delay_20ms", ("--action-delay-ms", "20")),
        ("push_dv", ("--push-dv", "0.5")),
        ("push_force", ("--push-force", "120", "--push-duration", "0.15")),
    ):
        yield Case("M2", name, 15.0, (0.5, 0.0, 0.0), options)
    yield Case("M3", "rough", 12.0, (0.6, 0.0, 0.0))


def cases_v2():
    yield from cases()
    for name, command in (
        ("jog", (1.2, 0.0, 0.0)), ("fast_turn", (0.4, 0.0, 1.0)),
        ("yaw_in_place", (0.0, 0.0, 1.2)), ("side_step", (0.0, 0.5, 0.0)),
        ("fast_backward", (-0.8, 0.0, 0.0)),
    ):
        yield Case("M4", name, 10.0, command, ("--ignore-command-limits",))
    for force in (100, 150, 200):
        yield Case("M5", f"push_{force}n", 15.0, (0.8, 0.0, 0.0), (
            "--ignore-command-limits", "--push-force", str(force),
            "--push-duration", "0.15", "--push-interval", "3.0",
        ))


def policy_spec(value):
    name, separator, export = value.partition("=")
    model, colon, config = export.partition(":")
    if not separator or not colon or not name.strip() or not model or not config:
        raise argparse.ArgumentTypeError("expected name=policy.onnx:deploy.yaml")
    paths = (Path(model).expanduser().resolve(), Path(config).expanduser().resolve())
    for path in paths:
        if not path.is_file():
            raise argparse.ArgumentTypeError(f"file not found: {path}")
    return name, *paths


def run_trial(binary, output, policy, case, quick, policy_id, metrics=METRICS):
    name, onnx_path, yaml_path = policy
    tag = f"p{policy_id:02d}_{case.suite}_{case.name}"
    result = output / f"{tag}.json"
    log = output / f"{tag}.log"
    # 每条试验使用新的结果文件，避免此次程序错误时误读上次 JSON。
    result.unlink(missing_ok=True)
    model = ROOT / "assets/g1" / ("scene_29dof_rough.xml" if case.suite == "M3" else "scene_29dof.xml")
    # M5 快测也保留真实 3 s 推扰周期，至少留出一次完整脉冲和响应窗口。
    quick_duration = {"M3": 6.0, "M5": 4.0}.get(case.suite, 2.0)
    duration = quick_duration if quick else case.duration
    options = case.options
    if quick and case.name in {"push_dv", "push_force"}:
        options += ("--push-interval", "0.5")
    args = [str(binary), "--model", str(model), "--policy", str(onnx_path), "--config", str(yaml_path),
            "--headless", "--duration", str(duration), "--cmd", *map(str, case.command), *options,
            "--json-out", str(result)]
    with log.open("w", encoding="utf-8") as file:
        run = subprocess.run(args, stdout=file, stderr=subprocess.STDOUT, check=False)

    row = {"policy": name, "suite": case.suite, "case": case.name, "duration_s": duration,
           "cmd_vx": case.command[0], "cmd_vy": case.command[1], "cmd_wz": case.command[2],
           "options": list(options), "exit_code": run.returncode, "log": log.name}
    if run.returncode in (0, 2):
        try:
            values = json.loads(result.read_text(encoding="utf-8"))
            row.update({metric: values[metric] for metric in metrics})
            if case.suite == "M5":
                row["impulse_survived"] = (
                    run.returncode == 0 and values["termination"] == "duration_reached"
                    and values["push_impulse_ns"] > 0.0
                )
        except (OSError, ValueError, KeyError, TypeError) as error:
            row.update(termination="invalid_report", error=str(error))
    else:
        row.update(termination="execution_error", error=f"see {log.name}")
    return row


def markdown(rows, suite="v1"):
    def number(row, field):
        value = row.get(field)
        return "—" if value is None else f"{value:.4f}"

    def policy_label(name):
        return name.replace("|", r"\|").replace("\n", " ").replace("\r", " ")

    columns = ("Policy", "Case", "Survival (s)", "Termination", "RMSE vx/vy/wz", "Swing mean (m)",
               "Swing peak mean (m)", "Leg sat", "Peak τ utilization", "Impulse (N·s)")
    if suite == "v2":
        columns += tuple(label for _, label in V2_METRICS)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        name = policy_label(row["policy"])
        error = " / ".join(number(row, field) for field in ("rmse_vx", "rmse_vy", "rmse_wz"))
        data = (name, f'{row["suite"]}/{row["case"]}', number(row, "survival_s"), row["termination"], error,
                number(row, "mean_swing_foot_clearance_m"), number(row, "mean_peak_swing_clearance_m"),
                number(row, "leg_torque_sat_ratio"), number(row, "peak_torque_util"), number(row, "push_impulse_ns"))
        if suite == "v2":
            data += tuple(number(row, field) for field, _ in V2_METRICS)
        lines.append("| " + " | ".join(data) + " |")
    if suite == "v2":
        impulse_trials = [row for row in rows if row["suite"] == "M5"]
        lines += ["", "M5 impulse survival (completed trials with applied pushes)",
                  "", "| Policy | Survived / trials | Survival rate |", "| --- | --- | --- |"]
        for policy in dict.fromkeys(row["policy"] for row in impulse_trials):
            trials = [row for row in impulse_trials if row["policy"] == policy and "impulse_survived" in row]
            survived = sum(row["impulse_survived"] for row in trials)
            rate = f"{survived / len(trials):.1%}" if trials else "—"
            lines.append(f"| {policy_label(policy)} | {survived}/{len(trials)} | {rate} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", type=policy_spec, nargs="+", metavar="NAME=ONNX:YAML")
    parser.add_argument("--binary", type=Path, default=ROOT / "deploy_cpp/build/g1_sim2sim")
    parser.add_argument("--output-dir", type=Path, help="default: logs/eval_matrix (v1) or logs/eval_matrix_v2 (v2)")
    parser.add_argument("--quick", action="store_true", help="shorten all trials and start M2 pushes earlier")
    parser.add_argument("--suite", choices=("v1", "v2"), default="v1",
                        help="v1: M1–M3 (default); v2: add wide-range speed and stepped impulse trials")
    args = parser.parse_args()
    binary = args.binary.resolve()
    default_output = ROOT / "logs" / ("eval_matrix_v2" if args.suite == "v2" else "eval_matrix")
    output = (args.output_dir or default_output).resolve()
    if not binary.is_file():
        parser.error(f"simulator binary not found: {binary}")
    if len({policy[0] for policy in args.policies}) != len(args.policies):
        parser.error("policy names must be distinct")

    runs = output / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    trials = tuple(cases_v2() if args.suite == "v2" else cases())
    metrics = METRICS + tuple(field for field, _ in V2_METRICS) if args.suite == "v2" else METRICS
    rows = [run_trial(binary, runs, policy, case, args.quick, i, metrics)
            for i, policy in enumerate(args.policies, 1) for case in trials]
    (output / "results.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fields = ("policy", "suite", "case", "duration_s", "cmd_vx", "cmd_vy", "cmd_wz", "options", "exit_code",
              "log", "error", *metrics)
    if args.suite == "v2":
        fields += ("impulse_survived",)
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    table = markdown(rows, args.suite)
    (output / "comparison.md").write_text(table, encoding="utf-8")
    print(table, end="")
    print(f"Reports: {output}")
    return int(any("error" in row for row in rows))


if __name__ == "__main__":
    sys.exit(main())
