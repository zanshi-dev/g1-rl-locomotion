#!/usr/bin/env python3
"""Batch fixed and scheduled CPU commands with the frozen H3 diagnostic controller."""

import argparse
import csv
import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from eval_matrix import ROOT, policy_spec

# 真实 H3 诊断工具只由执行端提供；正式仿真器和旧矩阵保持独立。
AXES = ("vx", "vy", "wz")


def cases_from_json(path):
    cases = json.loads(path.read_text(encoding="utf-8"))
    names = set()
    if not isinstance(cases, list) or not cases:
        raise ValueError("provide a nonempty JSON list of cases")
    for case in cases:
        name = case["name"]
        if not name or name in names:
            raise ValueError("case names must be nonempty and distinct")
        names.add(name)
        schedule = case["schedule"]
        duration = case["duration_s"]
        if not (math.isfinite(duration) and duration >= .02 and abs(duration * 50 - round(duration * 50)) < 1e-7
                and schedule and schedule[0][0] == 0):
            raise ValueError(f"{name}: require whole policy intervals and an explicit t=0 command")
        previous = -1.
        for start, *command in schedule:
            if not (previous < start < duration and abs(start * 50 - round(start * 50)) < 1e-7
                    and len(command) == 3 and all(math.isfinite(v) for v in command)):
                raise ValueError(f"{name}: expected sorted [t,vx,vy,wz] at 50 Hz policy boundaries")
            previous = start
        if len(schedule) > 1 and case.get("standup", "direct") != "direct":
            raise ValueError(f"{name}: scheduled commands require direct reset")
    return cases


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def support_trace(trial):
    import torch

    from g1_locomotion.mdp.h4_support import SUPPORT, SupportWindow

    state = SupportWindow(1, "cpu", **SUPPORT)
    out = []
    decimation = round(.02 / trial.dt)
    for i in range(0, trial.count - decimation, decimation):
        j = i + decimation
        command = torch.tensor(trial.command[i:i+1], dtype=torch.float32)
        body = torch.tensor(trial.tracking_com[j:j+1], dtype=torch.float32)
        force = torch.tensor(trial.forces[j:j+1], dtype=torch.float32)
        score = state.advance(i, force, body, command, command.count_nonzero(1) == 1, torch.zeros(1, dtype=torch.long))
        out.append((i * trial.dt, score.item()))
    # End 帧仅含 pose。最后一个缺力度和速度的奖励时刻留空。
    return np.array(out).reshape(-1, 2)


def measure(trial, case, contact_cls, ranges):
    time = [row["t"] for row in trial.rows]
    end = float(trial.end["t"])
    # C++ headless harness 的第一条原生记录始于 1 s；只在走路阶段定义评估时间。
    start_time = time[0]
    contacts = contact_cls(np.asarray(time) - start_time, trial.forces, round(1 / trial.dt),
                           20, 5, terminal={0: end - start_time})
    proxy = support_trace(trial)
    duration = case["duration_s"]
    windows = []
    for phase, (start, *command) in enumerate(case["schedule"]):
        stop = case["schedule"][phase + 1][0] if phase + 1 < len(case["schedule"]) else duration
        actual_index = min(round(start / trial.dt), trial.count - 1)
        actual = trial.command[actual_index].tolist() if start < trial.count * trial.dt else None
        phase_windows = [("full", start, stop), ("startup", start, min(start + 2., stop))]
        if stop > start + 2.:
            phase_windows.append(("steady", start + 2., stop))
        for name, lo, hi in phase_windows:
            stats = trial.metrics(lo, hi, command)
            proxy_rows = proxy[(proxy[:, 0] >= lo - 1e-9) & (proxy[:, 0] < hi - 1e-9)]
            is_ood = None if ranges is None or actual is None else any(
                not range_[0] - 1e-8 <= v <= range_[1] + 1e-8
                for v, range_ in zip(actual, ranges, strict=True)
            )
            windows.append({"phase": phase + 1, "window": name, "requested": command, "actual": actual,
                            "ood": is_ood, **stats, **contacts.metrics(lo, hi),
                            "support_proxy_mean": float(proxy_rows[:, 1].mean()) if len(proxy_rows) else None,
                            "support_proxy_samples": len(proxy_rows)})
    return windows


def run_trial(binary, scene, policy, case, output, trace_reader, trial_cls, contact_cls,
              ranges=None, verify_diagnostic=False):
    name, onnx, cfg = policy
    output.mkdir()
    trace, report = output / "trace.jsonl", output / "sim_report.json"
    schedule = case["schedule"]
    args = [str(binary), "--model", str(scene), "--policy", str(onnx), "--config", str(cfg),
            "--headless", "--standup-mode", case.get("standup", "direct"),
            "--duration", str(case["duration_s"]), "--cmd", *map(str, schedule[0][1:]), "--control-digest"]
    if len(schedule) > 1:
        args += ["--cmd-script", ";".join(f"{t}:" + ",".join(map(str, cmd)) for t, *cmd in schedule)]
    if case.get("bypass_yaml_limits", False):
        args.append("--ignore-command-limits")
    actual_args = [*args, "--trace-out", str(trace), "--json-out", str(report)]
    with (output / "sim.log").open("w") as stream:
        exit_code = subprocess.run(actual_args, stdout=stream, stderr=subprocess.STDOUT).returncode
    result = {"policy": name, "case": case["name"], "exit_code": exit_code, "args": actual_args, "windows": [],
              "initialization": case.get("standup", "direct"), "bypass_yaml_limits": case.get("bypass_yaml_limits", False)}
    if report.is_file():
        result["report"] = json.loads(report.read_text())
    if not trace.exists() or exit_code not in (0, 2):
        return {**result, "analysis_status": "trace_or_controller_error"}
    try:
        result["windows"] = measure(trial_cls(list(trace_reader(trace))), case, contact_cls, ranges)
        result["analysis_status"] = "computed"
    except (AssertionError, KeyError, ValueError) as error:
        result.update(analysis_status="invalid_trace", error=str(error))
    if verify_diagnostic:
        off = output / "trace_disabled_report.json"
        with (output / "trace_disabled.log").open("w") as stream:
            rc = subprocess.run([*args, "--json-out", str(off)], stdout=stream, stderr=subprocess.STDOUT).returncode
        digest_on = result.get("report", {}).get("control_digest")
        digest_off = json.loads(off.read_text()).get("control_digest") if off.is_file() else None
        result["trace_invariance"] = {"on": digest_on, "off": digest_off, "off_exit_code": rc,
                                      "passed": rc == exit_code and digest_on is not None and digest_on == digest_off}
    return result


def load_diagnostics(d1_dir, gait_dir):
    sys.path[:0] = [str(d1_dir.resolve()), str(gait_dir.resolve())]
    steps = importlib.import_module("common").steps
    trial = importlib.import_module("metrics").Trial
    contact = importlib.import_module("contact_modes").Contact
    module_files = [Path(sys.modules[mod].__file__) for mod in ("common", "metrics", "contact_modes")]
    return steps, trial, contact, {str(p): file_sha(p) for p in module_files}


def write_results(output, results, assets):
    def native_scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported result field type: {type(value).__name__}")

    (output / "results.json").write_text(json.dumps({"assets": assets, "trials": results},
                                                    indent=2, allow_nan=False, default=native_scalar) + "\n")
    rows = [{"policy": r["policy"], "case": r["case"], "exit_code": r["exit_code"],
             "analysis_status": r["analysis_status"], "initialization": r["initialization"], **window}
            for r in results for window in r["windows"] or [{}]]
    with (output / "windows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", nargs="+", type=policy_spec)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--d1-code", type=Path, required=True)
    parser.add_argument("--gait-code", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--course-ranges", type=Path, help="JSON policy name to [[xmin,xmax],[ymin,ymax],[wmin,wmax]]")
    parser.add_argument("--verify-diagnostic", action="store_true")
    args = parser.parse_args()
    if len({p[0] for p in args.policies}) != len(args.policies) or not args.binary.is_file():
        parser.error("require unique policy names and an available frozen diagnostic binary")
    cases = cases_from_json(args.cases)
    ranges = json.loads(args.course_ranges.read_text()) if args.course_ranges else {}
    steps, trial, contact, modules = load_diagnostics(args.d1_code, args.gait_code)
    scene = ROOT / "assets/g1/scene_29dof.xml"
    args.output_dir.mkdir(parents=True)
    results = [run_trial(args.binary.resolve(), scene, policy, case, args.output_dir.resolve() / f"p{i:02d}_c{j:02d}",
                         steps, trial, contact, ranges.get(policy[0]), args.verify_diagnostic)
               for i, policy in enumerate(args.policies, 1) for j, case in enumerate(cases, 1)]
    assets = {"binary_sha256": file_sha(args.binary), "scene_sha256": file_sha(scene), "diagnostics_sources": modules,
              "policies": {name: {"onnx_sha256": file_sha(onnx), "yaml_sha256": file_sha(cfg)}
                           for name, onnx, cfg in args.policies}}
    write_results(args.output_dir, results, assets)
    return int(any(r["exit_code"] or r["analysis_status"] != "computed" or
                   not r.get("trace_invariance", {}).get("passed", True) for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
