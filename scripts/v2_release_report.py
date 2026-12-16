#!/usr/bin/env python3
"""Rebuild release tables from historical evidence, or redraw plots from the release CSVs."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RUNS = {"BaselineV2": "v2_baseline_v2_seed42", "AmpFull": "v2_amp_full_seed42",
        "AmpNoSym": "v2_amp_nosym_seed42"}
COLORS = {"BaselineV2": "#22678c", "AmpFull": "#d96632", "AmpNoSym": "#26866e", "V1.1": "#6e6f83"}
CHECKPOINTS = (1000, 1500, 2000, 3499)
TAGS = {"train_reward": "Train/mean_reward", "mean_episode_length_steps": "Train/mean_episode_length",
        "xy_level": "Curriculum/cmd_level_xy", "yaw_level": "Curriculum/cmd_level_yaw",
        "terrain_level": "Curriculum/terrain_levels", "estimator_vel_mse": "Loss/estimator_vel_mse",
        "amp_style_metric": "Loss/amp_style_reward"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def matrix_tables(project, mujoco_python, out):
    source = project / "logs/eval_matrix_v2_seed42"
    rows = read_csv(source / "results.csv")
    reports = json.loads((source / "results.json").read_text())
    key = lambda row: (row["policy"], row["suite"], row["case"])
    assert len(rows) == len(reports) == len({key(row) for row in rows}) == 84
    assert all(count == 21 for count in Counter(row["policy"] for row in rows).values())
    reports = {key(row): row for row in reports}

    # 用相同版本 MuJoCo 读取原 MJCF 的骨盆子树质量和重力，无仿真推进。
    scenes = {"flat": "scene_29dof.xml", "rough": "scene_29dof_rough.xml"}
    weights = {}
    for surface, scene in scenes.items():
        path = project / "assets/g1" / scene
        expression = """
import json, math, sys, mujoco
m = mujoco.MjModel.from_xml_path(sys.argv[1])
pelvis = m.body("pelvis").id
body = m.body("torso_link").id
while body and body != pelvis:
    body = m.body_parentid[body]
assert body == pelvis
print(json.dumps([mujoco.__version__, float(m.body_subtreemass[pelvis]), math.hypot(*m.opt.gravity)]))
"""
        version, mass, gravity = json.loads(subprocess.check_output([mujoco_python, "-c", expression, path]))
        assert version == "3.3.6"
        weights[surface] = {"scene": scene, "sha256": digest(path), "mass_kg": mass, "gravity_m_s2": gravity}
    write_json(out / "matrix_scene_mass.json", {"mujoco": version, "scenes": weights})

    for row in rows:
        report = reports[key(row)]
        stem = Path(row["log"]).stem
        raw_path = source / "runs" / f"{stem}.json"
        raw = json.loads(raw_path.read_text())
        assert int(row["exit_code"]) == report["exit_code"]
        assert raw["termination"] == row["termination"] == report["termination"]
        for field in ("survival_s", "rmse_vx", "rmse_vy", "rmse_wz", "cot", "torque_rate_rms", "mech_power_w"):
            assert raw[field] == report[field] == (float(row[field]) if row[field] else None)
        surface = "rough" if row["suite"] == "M3" else "flat"
        options = report["options"]
        payload = float(options[options.index("--payload-mass") + 1]) if "--payload-mass" in options else 0
        weight = (weights[surface]["mass_kg"] + payload) * weights[surface]["gravity_m_s2"]
        speed = raw["mech_power_w"] / (weight * raw["cot"]) if raw["cot"] and raw["mech_power_w"] else None
        row.update(raw_report=str(raw_path.relative_to(project)), raw_report_sha256=digest(raw_path),
                   time_complete=int(row["exit_code"]) == 0 and row["termination"] == "duration_reached"
                   and math.isclose(float(row["survival_s"]), float(row["duration_s"]), abs_tol=1e-6),
                   loaded_mass_kg=weights[surface]["mass_kg"] + payload,
                   mean_body_planar_speed_m_s_from_cot=speed,
                   signed_mean_vx_m_s=None, signed_mean_vy_m_s=None, signed_mean_wz_rad_s=None,
                   speed_source="inverted archived CoT when available; magnitude only" if speed is not None
                   else "unavailable in archived native report")
    source_paths = [source / f for f in ("results.csv", "results.json", "evaluation.log")]
    write_json(out / "matrix_source_hashes.json",
               {str(path.relative_to(project)): digest(path) for path in source_paths})
    write_csv(out / "matrix_84.csv", rows)
    forward = [r for r in rows if float(r["cmd_vx"]) > 0 and float(r["cmd_vy"]) == float(r["cmd_wz"]) == 0]
    assert len(forward) == 4 * 13
    baseline = {(r["suite"], r["case"]): r for r in forward if r["policy"] == "BaselineV2"}
    fields = ("policy", "suite", "case", "cmd_vx", "options", "duration_s", "survival_s", "termination",
              "time_complete", "rmse_vx", "mean_body_planar_speed_m_s_from_cot", "loaded_mass_kg",
              "cot", "mech_power_w", "torque_rate_rms", "raw_report")
    comparison = []
    for row in forward:
        other = baseline[row["suite"], row["case"]]
        assert all(row[f] == other[f] for f in ("options", "cmd_vx", "cmd_vy", "cmd_wz", "duration_s"))
        deltas = {}
        for field in ("cot", "torque_rate_rms"):
            qualified = row["time_complete"] and other["time_complete"] and row[field] and other[field]
            deltas[f"{field}_relative_change_vs_baseline_pct"] = (
                100 * (float(row[field]) / float(other[field]) - 1) if qualified else None
            )
        comparison.append({f: row[f] for f in fields} | deltas)
    write_csv(out / "forward_13_cot_torque.csv", comparison)
    summaries = []
    for policy in COLORS:
        group = [r for r in comparison if r["policy"] == policy]
        for metric in ("cot", "torque_rate_rms"):
            differences = [r[f"{metric}_relative_change_vs_baseline_pct"] for r in group
                           if r[f"{metric}_relative_change_vs_baseline_pct"] is not None]
            summaries.append({"policy": policy, "metric": metric, "planned_pairs": 13,
                              "comparable_pairs": len(differences), "below_baseline": sum(v < 0 for v in differences),
                              "median_relative_change_pct": median(differences) if differences else None})
    write_csv(out / "forward_13_pair_summary.csv", summaries)


def training_tables(logs, out):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rows, sources = [], []
    for policy, run in RUNS.items():
        (event,) = sorted((logs / run).glob("events.out.tfevents.*"))
        acc = EventAccumulator(str(event), size_guidance={"scalars": 0}).Reload()
        available = acc.Tags()["scalars"]
        metrics = {field: acc.Scalars(tag) for field, tag in TAGS.items() if tag in available}
        steps = sorted({item.step for series in metrics.values() for item in series})
        for name, series in metrics.items():
            assert len(series) == len({item.step for item in series}), (run, name, "duplicate step")
        values = {name: {item.step: item.value for item in series} for name, series in metrics.items()}
        rows.extend({"policy": policy, "iteration": step}
                    | {name: values.get(name, {}).get(step) for name in TAGS} for step in steps)
        log = logs / f"{run}.log"
        status = logs / f"{run}.exitcode"
        sources.append({"policy": policy, "event": str(event.relative_to(logs)), "event_sha256": digest(event),
                        "log": log.name, "log_sha256": digest(log), "recorded_exit_status": status.read_text().strip(),
                        "first_step": min(steps), "last_step": max(steps),
                        "tag_counts": {tag: len(metrics.get(name, ())) for name, tag in TAGS.items()},
                        "last_recorded": {name: vs[-1].value for name, vs in metrics.items()}})
    write_csv(out / "h3_training_curves.csv", rows)
    write_json(out / "h3_training_sources.json", sources)


def h4_tables(source, out):
    rows, summaries, sources = [], [], []
    shared = None
    for number in CHECKPOINTS:
        path = source / f"model_{number}"
        csv_path = path / "eval/windows.csv"
        json_path = path / "eval/results.json"
        meta = json.loads((path / "screen_metadata.json").read_text())
        snap = json.loads((path / f"model_{number}.json").read_text())
        run = json.loads((path / "run_meta.json").read_text())
        results = json.loads(json_path.read_text())
        trials = {trial["case"]: trial for trial in results["trials"]}
        expected = read_csv(csv_path)
        assets = results["assets"]
        policy_assets = assets["policies"][f"H4_{number}"]
        assert meta["samples"] == (number + 1) * 4096 * 24
        assert meta["onnx_sha256"] == policy_assets["onnx_sha256"] == digest(path / "policy.onnx")
        assert policy_assets["yaml_sha256"] == digest(path / "deploy.yaml")
        current = (run["git_commit"], run["task"], run["seed"], assets["binary_sha256"], assets["scene_sha256"],
                   assets["diagnostics_sources"])
        if shared is not None:
            assert current == shared
        shared = current
        assert len(trials) == 11 and len(expected) == 33 and results["summary"]["evaluation_exit_code"] == 0
        assert len({(w["case"], w["window"]) for w in expected}) == 33
        for window in expected:
            trial = trials[window["case"]]
            assert trial["exit_code"] == 0 and trial["evaluation_valid"] and trial["functional_pass"] is None
            assert window["full_window"] == window["request_applied_equal"] == "True"
            value = next(w for w in trial["windows"] if w["window"] == window["window"])
            for field in ("com_mean_vx", "com_mean_vy", "com_mean_wz", "verified_switches_60ms",
                          "synchronous_complete_hops"):
                assert float(window[field]) == value[field]
            assert window["course_status"] == "in_domain"
            axis = next((a for a in ("vx", "vy", "wz") if float(window[f"requested_{a}"]) != 0), "")
            completion = 100 * float(window[f"com_mean_{axis}"]) / float(window[f"requested_{axis}"]) if axis else None
            rows.append({"checkpoint": number, "target_axis": axis, "completion_pct": completion} | window)
        steady = [r for r in rows if r["checkpoint"] == number and r["window"] == "steady"]
        core = [r["completion_pct"] for r in steady if r["core_screen"] == "True"]
        translations = [r for r in steady if r["target_axis"] in ("vx", "vy")]
        assert len(core) == 5 and len(translations) == 8
        summaries.append({"checkpoint": number, "samples": meta["samples"],
                          "xy_level": snap["curriculum"]["xy"]["level"], "yaw_level": snap["curriculum"]["yaw"]["level"],
                          "core_median_completion_pct": median(core), "core_at_least_30pct_of_5": sum(x >= 30 for x in core),
                          "core_at_least_50pct_of_5": sum(x >= 50 for x in core),
                          "translation_at_least_4_switches_of_8": sum(int(r["verified_switches_60ms"]) >= 4 for r in translations),
                          "sustained_hopping_cases_of_11": sum(r["sustained_synchronous_hopping"] == "True" for r in steady),
                          "valid_trials": 11, "onnx_export_parity": meta["onnx_parity"]})
        sources.append({"checkpoint": number, "source_dir": path.name, "windows_sha256": digest(csv_path),
                        "results_sha256": digest(json_path), "snapshot_sha256": digest(path / f"model_{number}.json"),
                        "git_commit": run["git_commit"], "seed": run["seed"],
                        "onnx_sha256": policy_assets["onnx_sha256"], "yaml_sha256": policy_assets["yaml_sha256"],
                        "live_course_ranges": policy_assets["live_course_ranges"],
                        "binary_sha256": assets["binary_sha256"], "scene_sha256": assets["scene_sha256"],
                        "diagnostics_sources": assets["diagnostics_sources"],
                        "preexisting_checkpoint_sha256": meta["checkpoint_sha256"]})
    write_csv(out / "h4_checkpoint_windows.csv", rows)
    write_csv(out / "h4_checkpoint_summary.csv", summaries)
    write_json(out / "h4_screen_sources.json", sources)


def architecture(figures):
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set(xlim=(0, 1), ylim=(0, 1), title="G1 research and Sim2Sim architecture")
    ax.axis("off")

    def box(x, y, label, color):
        ax.text(x, y, label, ha="center", va="center", fontsize=11,
                bbox={"boxstyle": "round,pad=0.65", "facecolor": color, "edgecolor": "#627487"})

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#526d80", "lw": 1.5})

    for x, label in ((.1, "LAFAN1 poses"), (.30, "GMR retargeting\nPinocchio FK"),
                     (.52, "125 expert clips\n50 Hz"), (.77, "AMP discriminator\n154D transitions")):
        box(x, .78, label, "#f5e8d6")
    for start, end in ((.168, .218), (.395, .447), (.586, .661)):
        arrow((start, .78), (end, .78))
    box(.13, .40, "Isaac Lab\n4096 envs in formal runs", "#ddecf5")
    box(.405, .40, "PPO + Estimator\nAsymmetric Actor–Critic", "#ddecf5")
    box(.67, .40, "Frozen Actor + Estimator\nONNX and deploy YAML", "#d9efe6")
    box(.89, .40, "C++17 / CPU ORT\nMuJoCo + PD", "#d9efe6")
    for start, end in ((.236, .286), (.515, .556), (.779, .805)):
        arrow((start, .40), (end, .40))
    arrow((.73, .69), (.46, .49))
    ax.text(.60, .61, "style reward (AMP tasks)", fontsize=10, ha="center", color="#526d80")
    ax.text(.88, .17, "50 Hz policy / 500 Hz physics", fontsize=10, ha="center", color="#526d80")
    fig.savefig(figures / "system_architecture.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(0, 1), title="Actor, Critic and AMP observation contracts")
    blocks = (("Body gyro", 3), ("Gravity", 3), ("Command", 3), ("q relative", 29),
              ("qdot", 29), ("Previous action", 29))
    for index, (term, dim) in enumerate(blocks):
        ax.text(.09 + .164 * index, .78, f"{term}\n{dim}", ha="center", va="center",
                bbox={"boxstyle": "round,pad=0.55", "facecolor": "#ddecf5", "edgecolor": "#627487"})
    ax.text(.50, .54, "96D per frame × 5 frames = 480D  |  term-major, oldest first, first-frame refill",
            ha="center", va="center", fontsize=11)
    ax.text(.50, .39, "Estimator(480D) → 3D velocity + 16D latent  |  Actor(96D + 3D + 16D) → 29D action",
            ha="center", va="center", fontsize=11, color="#22678c")
    ax.text(.50, .21, "Training-only Critic v2: 213D, including privileged state and domain randomization",
            ha="center", va="center", fontsize=11, color="#555555")
    ax.text(.50, .08, "Training-only AMP: q 29 + qdot 29 + key points 12 + root v 3 + root ω 3 + height 1 = 77D; 2 × 77D",
            ha="center", va="center", fontsize=10, color="#555555")
    fig.savefig(figures / "observation_contract.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plots(out, figures):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": .23, "font.size": 10})
    data = read_csv(out / "h3_training_curves.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.3), layout="constrained")
    for ax, field, title in zip(axes.flat, ("train_reward", "mean_episode_length_steps", "estimator_vel_mse",
                                         "xy_level", "yaw_level", "terrain_level"),
                                ("Logged training reward", "Mean episode length (steps)", "Estimator velocity MSE",
                                 "XY curriculum level", "Yaw curriculum level", "Mean terrain level"), strict=True):
        for policy in RUNS:
            points = [(int(r["iteration"]), float(r[field])) for r in data if r["policy"] == policy and r[field]]
            if points:
                x, y = zip(*points)
                ax.plot(x, y, color=COLORS[policy], label=policy, linewidth=1, alpha=.85)
        ax.set(title=title, xlabel="Update index")
    axes[0, 0].legend(loc="best")
    fig.suptitle("H3 training and curriculum · one seed per policy · TensorBoard scalars")
    fig.savefig(figures / "h3_training_curriculum.png", dpi=160)
    plt.close(fig)

    data = read_csv(out / "forward_13_cot_torque.csv")
    labels = [f"{r['suite']}/{r['case']}" for r in data if r["policy"] == "BaselineV2"]
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 9.0), sharex=True, layout="constrained")
    for ax, metric, title in (
        (axes[0], "mean_body_planar_speed_m_s_from_cot", "Actual mean planar speed magnitude (m/s), reconstructed"),
        (axes[1], "cot", "Mechanical CoT (dimensionless)"),
        (axes[2], "torque_rate_rms", "Torque rate RMS (N·m/s)"),
    ):
        for policy, color in COLORS.items():
            values = {f"{r['suite']}/{r['case']}": r[metric] for r in data
                      if r["policy"] == policy and r["time_complete"] == "True"}
            ax.plot(labels, [float(values[k]) if values.get(k) else np.nan for k in labels],
                    color=color, marker="o", markersize=4, label=policy)
        ax.set_title(title)
    axes[0].legend(ncol=4)
    axes[-1].tick_params(axis="x", labelrotation=34)
    fig.suptitle("Historical 13 pure-forward cases · identical commands, potentially different actual speeds")
    fig.savefig(figures / "forward_13_comparison.png", dpi=160)
    plt.close(fig)

    matrix = read_csv(out / "matrix_84.csv")
    order = [f"{r['suite']}/{r['case']}" for r in matrix if r["policy"] == "BaselineV2"]
    fig, axes = plt.subplots(3, 1, figsize=(14, 7), layout="constrained")
    for ax, axis, unit in zip(axes, ("vx", "vy", "wz"), ("m/s", "m/s", "rad/s"), strict=True):
        by_key = {(r["policy"], f"{r['suite']}/{r['case']}"): r for r in matrix}
        values = [[float(by_key[(policy, c)][f"rmse_{axis}"]) for c in order] for policy in COLORS]
        im = ax.imshow(values, aspect="auto", interpolation="nearest", cmap="magma", vmin=0)
        ax.grid(False)
        ax.set(yticks=range(len(COLORS)), yticklabels=list(COLORS), title=f"Body-frame {axis} RMSE ({unit})")
        ax.set_xticks(range(len(order)), order if ax is axes[-1] else [""] * len(order), rotation=55, ha="right")
        for y, policy in enumerate(COLORS):
            for x, case in enumerate(order):
                if by_key[(policy, case)]["time_complete"] != "True":
                    ax.text(x, y, "×", color="white", ha="center", va="center", weight="bold")
        fig.colorbar(im, ax=ax, pad=.01)
    fig.suptitle("Historical MuJoCo 4 × 21 evaluation · × records early termination")
    fig.savefig(figures / "matrix_84_tracking_heatmap.png", dpi=160)
    plt.close(fig)

    data = [r for r in read_csv(out / "h4_checkpoint_windows.csv") if r["window"] == "steady"]
    cases = [r["case"] for r in data if r["checkpoint"] == "1000" and r["target_axis"]]
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), layout="constrained", sharex=True)
    panels = (("completion_pct", "Signed target-axis completion (%)"),
              ("verified_switches_60ms", "Verified support switches (60 ms)"),
              ("synchronous_complete_hops", "Complete synchronous hops"))
    bars = .19
    for ax, (field, title) in zip(axes, panels, strict=True):
        for offset, (checkpoint, color) in enumerate(zip(CHECKPOINTS, COLORS.values(), strict=True)):
            keyed = {r["case"]: r for r in data if int(r["checkpoint"]) == checkpoint}
            ax.bar(np.arange(len(cases)) + bars * (offset - 1.5), [float(keyed[c][field]) for c in cases],
                   bars, label=str(checkpoint), color=color)
        ax.set_title(title)
    axes[0].axhline(30, linestyle=":", color="#666", linewidth=1)
    axes[0].legend(ncol=4)
    axes[-1].set_xticks(range(len(cases)), cases, rotation=28, ha="right")
    fig.suptitle("H4-B run02 · four checkpoint screens · 2–10 s steady windows · stand is tabulated separately")
    fig.savefig(figures / "h4_speed_gait.png", dpi=160)
    plt.close(fig)
    architecture(figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--project", type=Path)
    parser.add_argument("--h3-logs", type=Path)
    parser.add_argument("--h4-screens", type=Path)
    parser.add_argument("--mujoco-python", default="python3", help="Python with mujoco==3.3.6")
    args = parser.parse_args()
    out = args.package / "results"
    figures = args.package / "docs/figures/v2"
    for directory in (out, figures):
        directory.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        if not all((args.project, args.h3_logs, args.h4_screens)):
            parser.error("--project, --h3-logs and --h4-screens are needed to rebuild raw tables")
        matrix_tables(args.project.resolve(), args.mujoco_python, out)
        training_tables(args.h3_logs, out)
        h4_tables(args.h4_screens, out)
    plots(out, figures)


if __name__ == "__main__":
    main()
