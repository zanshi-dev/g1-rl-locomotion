#!/usr/bin/env python3
"""Plot the five Stage 4 training runs and the complete MuJoCo evaluation matrix."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from eval_matrix import cases


ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("Full", "NoEstimator", "Symmetric", "NoDR", "NoClearance")
COLORS = dict(zip(POLICIES, ("#2555A4", "#AB4A0B", "#A0274D", "#00745F", "#654694")))
LINE_STYLES = ("-", "--", "-.", "-", ":")
DPI = 300
SMOOTH = 31
TRIALS = tuple(cases())
SCALARS = {
    "reward": "Train/mean_reward",
    "terrain": "Curriculum/terrain_levels",
    "xy": "Curriculum/cmd_level_xy",
}
ESTIMATOR = {axis: f"Loss/vel_est_rmse_{axis}" for axis in "xyz"}


def load_training(log_root):
    runs = {}
    for policy in POLICIES:
        path = log_root / f"{policy.lower()}_v2_seed42"
        meta = json.loads((path / "params/run_meta.json").read_text(encoding="utf-8"))
        expected = (f"G1-Locomotion-Rough-{policy}-v0", 42, 4096, 3000)
        if tuple(meta[k] for k in ("task", "seed", "num_envs", "max_iterations")) != expected:
            raise ValueError(f"{path}: expected {expected}")
        if not any(path.glob("events.out.tfevents.*")):
            raise ValueError(f"{path}: no TensorBoard event file")
        events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
        tags = SCALARS | (ESTIMATOR if policy == "Full" else {})
        curves = {}
        for name, tag in tags.items():
            if tag not in events.Tags()["scalars"]:
                raise ValueError(f"{path}: missing {tag}")
            curve = pd.Series({event.step: event.value for event in events.Scalars(tag)}).sort_index()
            if curve.index.max() != meta["max_iterations"] - 1 or not np.isfinite(curve).all():
                raise ValueError(f"{path}: incomplete or non-finite {tag}")
            curves[name] = curve
        runs[policy] = curves
    return runs


def load_results(path):
    names = ["policy", "suite", "case"]
    expected = pd.MultiIndex.from_tuples(
        [(policy, case.suite, case.name) for policy in POLICIES for case in TRIALS], names=names,
    )
    matrix = pd.read_csv(path).set_index(names)
    if not matrix.index.is_unique or not matrix.index.difference(expected).empty or not expected.difference(matrix.index).empty:
        raise ValueError(f"{path}: expected exactly five policies by 13 cases")
    matrix = matrix.reindex(expected)
    durations = [case.duration for case in TRIALS] * len(POLICIES)
    if not np.array_equal(matrix["duration_s"].to_numpy(), durations):
        raise ValueError(f"{path}: expected full evaluation durations")
    required = ["rmse_vx", "rmse_vy", "rmse_wz", "mean_swing_foot_clearance_m", "peak_torque_util"]
    if not np.isfinite(matrix[required]).all().all() or not matrix["exit_code"].isin([0, 2]).all():
        raise ValueError(f"{path}: missing metrics or failed evaluations")
    return matrix


def save(fig, output, filename):
    path = output / filename
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"{path}  {round(fig.get_figwidth() * DPI)} × {round(fig.get_figheight() * DPI)} px  {DPI} DPI")


def plot_training(runs, output):
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(12, 7.5))
    fig.subplots_adjust(left=.085, right=.975, top=.82, bottom=.10, wspace=.24, hspace=.35)
    fig.suptitle("Isaac Lab training curves", x=.085, y=.975, ha="left", fontweight="bold", fontsize=19)
    fig.text(.085, .925, "Five independent runs  ·  seed 42  ·  4,096 environments  ·  3,000 iterations")
    for ax, (key, title, ylabel) in zip(axes.flat, (
        ("reward", "Episode return", "Reward"),
        ("terrain", "Terrain curriculum", "Mean terrain level"),
        ("xy", "XY command curriculum", "Command level"),
    )):
        for order, (policy, style) in enumerate(zip(POLICIES, LINE_STYLES)):
            curve = runs[policy][key]
            color = COLORS[policy]
            if key == "reward":
                ax.plot(curve.index, curve, color=color, linewidth=.5, alpha=.18)
                curve = curve.rolling(SMOOTH, min_periods=1).mean()
            ax.plot(curve.index, curve, label=policy, color=color, linestyle=style,
                    linewidth=2, zorder=len(POLICIES) - order + 2)
        ax.set(title=title, ylabel=ylabel)
    axes[1, 0].set_yticks(range(0, 11, 2))

    ax = axes[1, 1]
    for axis, color in zip("xyz", ("#2555A4", "#B14429", "#00745F")):
        curve = runs["Full"][axis]
        ax.plot(curve.index, curve, color=color, linewidth=.5, alpha=.19)
        smoothed = curve.rolling(SMOOTH, min_periods=1).mean()
        ax.plot(smoothed.index, smoothed, color=color, linewidth=1.8, label=axis.upper())
    ax.set(title="Full · velocity estimation", ylabel="RMSE (m/s)")
    ax.legend(ncol=3, loc="upper right", frameon=False)

    for ax in axes.flat:
        ax.set_xlim(0, 3000)
        ax.set_xticks(range(0, 3001, 500))
        ax.grid(axis="y", alpha=.22)
    for ax in axes[1]:
        ax.set_xlabel("Learning iteration")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5, frameon=False,
               loc="upper left", bbox_to_anchor=(.08, .905))
    fig.text(.085, .026, f"Faint lines show logged data. Bold return and estimator curves use a {SMOOTH}-iteration trailing mean.",
             fontsize=9, color="#4b5563")
    save(fig, output, "fig1_training_curves.png")


def grouped_bars(ax, policies, metrics):
    positions = np.arange(len(metrics))
    width = .73 / len(policies)
    maxima = [values.loc[list(policies)].max() for _, values, _ in metrics]
    for i, policy in enumerate(policies):
        raw = [values[policy] for _, values, _ in metrics]
        heights = [value / maximum if maximum > 0 else 0.0 for value, maximum in zip(raw, maxima)]
        bars = ax.bar(positions + (i - (len(policies) - 1) / 2) * width, heights, width * .94,
                      color=COLORS[policy], label=policy)
        ax.bar_label(bars, labels=[format(value, fmt) for value, (_, _, fmt) in zip(raw, metrics)],
                     padding=3, fontsize=8)
    ax.set_xticks(positions, [label for label, _, _ in metrics], fontsize=9)
    ax.set_ylim(0, 1.23)
    ax.set_yticks([0, .5, 1])
    ax.grid(axis="y", alpha=.24)
    ax.legend(loc="upper center", ncol=len(policies), frameon=False,
              bbox_to_anchor=(.5, 1.09), fontsize=8, columnspacing=1.0)


def plot_ablation(matrix, output):
    m1 = matrix.xs("M1", level="suite")
    ood = matrix.loc[matrix.index.get_level_values("suite") != "M1"]
    ood_mean = ood.groupby(level="policy").mean(numeric_only=True)
    saturated = ood["peak_torque_util"].ge(1).groupby(level="policy").sum()
    rough = matrix.xs(("M3", "rough"), level=("suite", "case"))
    delayed = matrix.xs(("M2", "delay_20ms"), level=("suite", "case"))
    low_kp = matrix.xs(("M2", "kp"), level=("suite", "case"))
    clearance = "mean_swing_foot_clearance_m"

    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(15, 5.5))
    fig.subplots_adjust(left=.067, right=.985, top=.76, bottom=.21, wspace=.20)
    fig.suptitle("MuJoCo ablation contrasts", x=.067, y=.97, ha="left", fontweight="bold", fontsize=19)
    for ax, (title, policies, metrics) in zip(axes, (
        ("Architecture & estimator", POLICIES[:3], (
            ("M2/M3 vx\nRMSE (m/s)", ood_mean["rmse_vx"], ".3f"),
            ("M2/M3 wz\nRMSE (rad/s)", ood_mean["rmse_wz"], ".3f"),
            ("M2/M3\ntorque cap\n(cases / 8)", saturated, "d"),
        )),
        ("Domain randomization", ("Full", "NoDR"), (
            ("20 ms wz\nRMSE\n(rad/s)", delayed["rmse_wz"], ".3f"),
            ("Kp × 0.85\nclearance\n(cm)", low_kp[clearance] * 100, ".2f"),
            ("M3 vx\nRMSE\n(m/s)", rough["rmse_vx"], ".3f"),
            ("M3 peak\ntorque\n(%)", rough["peak_torque_util"] * 100, ".1f"),
        )),
        ("Clearance reward", ("Full", "NoClearance"), (
            ("M1 mean\nclearance\n(cm)", m1[clearance].groupby(level="policy").mean() * 100, ".2f"),
            ("M3\nclearance\n(cm)", rough[clearance] * 100, ".2f"),
            ("M1 yaw\nwz RMSE\n(rad/s)", m1.xs("yaw", level="case")["rmse_wz"], ".3f"),
        )),
    )):
        ax.set_title(title, y=1.09, fontweight="bold")
        grouped_bars(ax, policies, metrics)
    axes[0].set_ylabel("Fraction of metric maximum")
    fig.text(.067, .066, "Bar heights are scaled within each metric. Labels report values in the units on the x-axis.",
             fontsize=9, color="#4b5563")
    fig.text(.067, .028, "Full → NoEstimator isolates the estimator. NoEstimator → Symmetric isolates Critic symmetry.",
             fontsize=9, color="#4b5563")
    save(fig, output, "fig2_ablation_mujoco.png")


def plot_matrix(matrix, output):
    # 用 M1 各轴最大指令幅值归一化误差，机身三轴的未指令漂移也计入。
    axis_scale = matrix.xs("M1", level="suite")[["cmd_vx", "cmd_vy", "cmd_wz"]].abs().max()
    errors = matrix[["rmse_vx", "rmse_vy", "rmse_wz"]].to_numpy() / axis_scale.to_numpy()
    shape = (len(POLICIES), len(TRIALS))
    tracking = np.sqrt(np.mean(np.square(errors), axis=1)).reshape(shape)
    # 只有离地后完成落地的摆动周期才有峰值均值。空值单独着色。
    clearance = matrix["mean_peak_swing_clearance_m"].to_numpy().reshape(shape) * 100
    capped = matrix["peak_torque_util"].ge(1).to_numpy().reshape(shape)
    cases_short = ("Forward", "Backward", "Left", "Right", "Yaw", "Payload", "Low μ",
                   "Low Kp", "Delay 10", "Delay 20", "Push Δv", "Push force", "Rough")
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(14, 7.7))
    fig.subplots_adjust(left=.15, right=.926, top=.84, bottom=.24, hspace=.33)
    fig.suptitle("MuJoCo condition matrix", x=.15, y=.975, ha="left", fontweight="bold", fontsize=19)

    for i, (ax, data, palette, label, fmt) in enumerate(zip(
        axes, (tracking, clearance), ("YlOrRd", "YlGnBu"),
        ("Normalized RMSE", "Clearance (cm)"), (".2f", ".1f"),
    )):
        cmap = plt.get_cmap(palette).with_extremes(bad="#e5e7eb")
        image = ax.imshow(data, aspect="auto", interpolation="none", cmap=cmap, vmin=0)
        fig.colorbar(image, ax=ax, fraction=.027, pad=.015, label=label)
        labels = [f"{p} · {count}/{len(TRIALS)}" if i == 0 else p
                  for p, count in zip(POLICIES, capped.sum(axis=1))]
        ax.set_yticks(range(len(POLICIES)), labels)
        ax.set_xticks(np.arange(-.5, len(TRIALS) - .5), minor=True)
        ax.set_yticks(np.arange(-.5, len(POLICIES) - .5), minor=True)
        ax.grid(which="minor", color="white", linewidth=.85)
        ax.tick_params(which="both", length=0)
        for row, col in np.ndindex(shape):
            value = data[row, col]
            color = "white" if np.isfinite(value) and image.norm(value) > .69 else "#17202a"
            ax.text(col, row, format(value, fmt) if np.isfinite(value) else "N/A",
                    ha="center", va="center", fontsize=9, color=color)
            if i == 0 and capped[row, col]:
                ax.plot(col + .36, row - .33, marker="^", markersize=4.5, color=color)
            if i == 1 and not np.isfinite(value):
                ax.add_patch(Rectangle((col - .48, row - .48), .96, .96,
                                       fill=False, linewidth=1.55, edgecolor="#A0274D"))
        for edge in (4.5, 11.5):
            ax.axvline(edge, color="#344054", linewidth=1.3)

    fig.text(.15, .891, "Normalized tracking error", fontweight="bold", fontsize=12)
    axes[1].set_title("Mean peak swing clearance", loc="left", fontweight="bold", pad=9)
    axes[0].tick_params(axis="x", labelbottom=False)
    for x, label in ((2, "M1 · nominal"), (8, "M2 · stress"), (12, "M3 · terrain")):
        axes[0].text(x, 1.035, label, transform=axes[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=9,
                     color="#4b5563")
    axes[1].set_xticks(range(len(TRIALS)), cases_short, rotation=32, ha="right")
    vx_scale, vy_scale, wz_scale = axis_scale.to_numpy()
    fig.text(.15, .103, f"Tracking scale: RMS of axis RMSE divided by M1 scales "
             f"[{vx_scale:g} m/s, {vy_scale:g} m/s, {wz_scale:g} rad/s].", fontsize=9, color="#4b5563")
    symmetric_cap = capped[POLICIES.index("Symmetric")].sum()
    fig.text(.15, .068, f"▲ Torque reached its cap. Symmetric: {symmetric_cap}/{len(TRIALS)} cases.",
             fontsize=9, color="#4b5563")
    fig.text(.15, .033, "N/A: zero complete swing cycles (lift-off to landing).", fontsize=9, color="#4b5563")
    save(fig, output, "fig3_ood_matrix_heatmap.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-root", type=Path, default=ROOT / "logs")
    parser.add_argument("--results", type=Path, default=ROOT / "docs/eval/results.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/figures")
    args = parser.parse_args()
    training, matrix = load_training(args.log_root), load_results(args.results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.axisbelow": True})
    plot_training(training, args.output_dir)
    plot_ablation(matrix, args.output_dir)
    plot_matrix(matrix, args.output_dir)


if __name__ == "__main__":
    main()
