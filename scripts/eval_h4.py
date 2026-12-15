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
import yaml

from eval_matrix import ROOT, policy_spec

# 真实 H3 诊断工具只由执行端提供；正式仿真器和旧矩阵保持独立。
SCREEN_CASES = Path(__file__).with_name("h4_screen_cases.json")
PHYSICS_DT = .002
POLICY_DT = .02
DECIMATION = 10
TIME_ATOL = 1e-8
COMMAND_ATOL = 1e-12
ROBOT_TERMINATIONS = {"fall_detected"}
COMMAND_AXES = ("lin_vel_x", "lin_vel_y", "ang_vel_z")
STEP_VECTORS = {"pos": 3, "quat": 4, "origin": 3, "com": 3, "omega": 3, "requested": 3, "command": 3,
                "forces": 2, "q": 29, "qdot": 29, "action": 29, "target": 29, "torque": 29}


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
        if case.get("standup", "direct") not in ("direct", "harness"):
            raise ValueError(f"{name}: invalid standup mode")
        if len(schedule) > 1 and case.get("standup", "direct") != "direct":
            raise ValueError(f"{name}: scheduled commands require direct reset")
        for gate in case.get("functional_thresholds", []):
            bounds = [gate[k] for k in ("min", "max") if k in gate]
            if not (type(gate.get("phase")) is int and 1 <= gate["phase"] <= len(schedule)
                    and gate.get("window") in ("full", "startup", "steady")
                    and isinstance(gate.get("metric"), str) and bounds and all(finite_number(b) for b in bounds)
                    and bounds == sorted(bounds)):
                raise ValueError(f"{name}: invalid functional threshold")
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


def finite_number(value):
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def nonfinite_field(value, path=""):
    if isinstance(value, (list, dict)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            found = nonfinite_field(item, f"{path}.{key}" if path else str(key))
            if found:
                return found
    elif isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return path
    return None


def output_values(value):
    # 原件留在试验目录，摘要中只将无法编码的 NaN/Inf 转为 null。
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        return {key: output_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [output_values(item) for item in value]
    return None if type(value) is float and not math.isfinite(value) else value


def read_report(path, error, duration, verify_digest):
    try:
        report = json.loads(path.read_text())
    except FileNotFoundError:
        error("report_missing", file=path.name)
        return {}
    except (OSError, ValueError) as exc:
        error("report_unreadable", file=path.name, detail=str(exc))
        return {}
    if not isinstance(report, dict):
        error("report_invalid_fields", file=path.name, fields=["object"])
        return {}
    bad = nonfinite_field(report)
    if bad:
        error("nonfinite_report_value", file=path.name, field=bad)
    reason, survival = report.get("termination"), report.get("survival_s")
    fields = [name for name, valid in (
        ("termination", isinstance(reason, str) and bool(reason)),
        ("survival_s", finite_number(survival) and survival >= 0.),
        ("control_digest", not verify_digest or isinstance(report.get("control_digest"), str)
         and bool(report["control_digest"])),
    ) if not valid]
    if fields:
        error("report_invalid_fields", file=path.name, fields=fields)
    if "termination" not in fields and reason != "duration_reached":
        error("unexpected_termination", file=path.name, reason=reason)
    if "survival_s" not in fields and abs(survival - duration) > TIME_ATOL:
        error("report_duration_mismatch", file=path.name, requested_s=duration, actual_s=survival)
    return report


def valid_vectors(row, fields):
    return all(isinstance((values := row.get(name)), list) and len(values) == width
               and all(finite_number(v) for v in values) for name, width in fields.items())


def read_trace(path, trace_reader, case, error):
    # 原生 step 行是区间左端，end 独占最后右端。harness 的时钟固定从 1 s 起算。
    start = 1. if case.get("standup", "direct") == "harness" else 0.
    prefix, end = [], None
    try:
        for row in trace_reader(path):
            tick = len(prefix)
            if end is not None or not isinstance(row, dict) or row.get("kind") not in ("step", "end"):
                error("trace_record_order", tick=tick)
                break
            bad = nonfinite_field(row)
            if bad:
                error("nonfinite_trace_value", tick=tick, field=bad)
                break
            if type(row.get("tick")) is not int or row["tick"] != tick:
                error("trace_physics_tick", expected=tick, observed=row.get("tick"))
                break
            if not finite_number(row.get("t")) or abs(row["t"] - (start + tick * PHYSICS_DT)) > TIME_ATOL:
                error("trace_timestamp", tick=tick, expected_s=start + tick * PHYSICS_DT, observed_s=row.get("t"))
                break
            if row["kind"] == "end":
                if not valid_vectors(row, {"pos": 3, "quat": 4}) or not isinstance(row.get("reason"), str) or not row["reason"]:
                    error("trace_invalid_end", tick=tick)
                    break
                end = row
                continue
            if not valid_vectors(row, STEP_VECTORS):
                error("trace_invalid_step_fields", tick=tick)
                break
            policy_tick = tick // DECIMATION if tick % DECIMATION == 0 else -1
            if type(row.get("policy_tick")) is not int or row["policy_tick"] != policy_tick:
                error("trace_policy_tick", tick=tick, expected=policy_tick, observed=row.get("policy_tick"))
                break
            if tick == 0 and (any(not finite_number(row.get(key)) or row[key] <= 0.
                                  for key in ("mass", "gravity", "dt", "policy_dt"))
                              or abs(row["dt"] - PHYSICS_DT) > 1e-12
                              or abs(row["policy_dt"] - POLICY_DT) > 1e-12):
                error("trace_sample_rate_or_initial_fields")
                break
            prefix.append(row)
    except FileNotFoundError:
        error("trace_missing")
    except (OSError, ValueError) as exc:
        error("trace_unreadable", detail=str(exc))
    expected = round(case["duration_s"] / PHYSICS_DT)
    if end is None:
        error("trace_end_missing", observed_steps=len(prefix))
    if len(prefix) != expected:
        error("trace_duration_mismatch", expected_ticks=expected, observed_steps=len(prefix))
    if end is not None:
        if end["reason"] != "duration_reached":
            error("trace_unexpected_termination", reason=end["reason"])
        return [*prefix, end], end
    # 无终态时只计算有真实右端位姿的前缀区间，不补样本。
    return [*prefix[:-1], {**prefix[-1], "kind": "end", "reason": "unverified_prefix"}] if prefix else [], None


def phase_specs(case):
    schedule = case["schedule"]
    stops = [row[0] for row in schedule[1:]] + [case["duration_s"]]
    return [(i, start, stop, command) for i, ((start, *command), stop) in enumerate(zip(schedule, stops), 1)]


def phase_windows(start, stop):
    yield "full", start, stop
    yield "startup", start, min(start + 2., stop)
    if stop > start + 2.:
        yield "steady", start + 2., stop


def command_status(command, ranges):
    if ranges is None:
        return "unknown"
    return "in_domain" if all(low - COMMAND_ATOL <= v <= high + COMMAND_ATOL
                              for v, (low, high) in zip(command, ranges, strict=True)) else "ood"


def measure(trial, case, contact_cls, ranges, deploy_limits, error):
    time = np.array([row["t"] for row in trial.rows])
    contacts = contact_cls(time - time[0], trial.forces, round(1 / PHYSICS_DT),
                           20, 5, terminal={0: trial.end["t"] - time[0]})
    proxy = support_trace(trial)
    windows = []
    for phase, start, stop, command in phase_specs(case):
        begin, end = trial.bounds(start, stop)
        expected = round((stop - start) / PHYSICS_DT)
        phase_complete = end - begin == expected
        if not phase_complete:
            error("phase_incomplete", phase=phase, expected_ticks=expected, actual_ticks=end - begin)
        for field in ("requested", "command"):
            values = getattr(trial, field)[begin:end]
            mismatches = np.flatnonzero(np.any(np.abs(values - command) > COMMAND_ATOL, axis=1))
            if len(mismatches):
                i = int(mismatches[0])
                error("actual_command_mismatch" if field == "command" else "recorded_request_mismatch",
                      phase=phase, first_tick=begin+i, requested=command, observed=values[i].tolist(),
                      mismatched_ticks=len(mismatches))
        clipped = False
        if deploy_limits is not None and not case.get("bypass_yaml_limits", False) and begin < end:
            clamped = [min(max(value, low), high) for value, (low, high) in zip(command, deploy_limits, strict=True)]
            if np.any(np.abs(np.array(clamped)-command) > COMMAND_ATOL):
                matches = np.all(np.abs(trial.command[begin:end] - clamped) <= COMMAND_ATOL, axis=1)
                clipped = bool(matches.any())
                if clipped:
                    error("yaml_command_clipped", phase=phase, requested=command, observed=clamped,
                          affected_ticks=int(matches.sum()))
        course = command_status(command, ranges)
        for name, lo, hi in phase_windows(start, stop):
            a, b = trial.bounds(lo, hi)
            vecs = trial.command[a:b]
            actual = vecs[0].tolist() if len(vecs) else None
            changes = np.flatnonzero(np.any(np.abs(np.diff(vecs, axis=0)) > COMMAND_ATOL, axis=1)) + a + 1
            stats = ({"start_s": lo, "stop_s": hi, "observed_s": (b-a)*PHYSICS_DT,
                      "full_window": b-a == round((hi-lo)/PHYSICS_DT),
                      "applied_command_segments": [
                          {"first_tick": int(i), "end_tick_exclusive": int(j), "actual": trial.command[i].tolist(),
                           "metrics": trial.metrics(i*PHYSICS_DT, j*PHYSICS_DT, command)}
                          for i,j in zip([a,*changes], [*changes,b])]}
                     if len(changes) else trial.metrics(lo, hi, command))
            if not stats["full_window"] or b - a != round((hi-lo)/PHYSICS_DT):
                error("window_incomplete", phase=phase, window=name, start_s=lo, stop_s=hi,
                      observed_s=stats["observed_s"])
            proxy_rows = proxy[(proxy[:, 0] >= lo - 1e-9) & (proxy[:, 0] < hi - 1e-9)]
            windows.append({"phase": phase, "window": name, "requested": command, "actual": actual,
                            "course_status": course, "ood": None if course == "unknown" else course == "ood",
                            "yaml_clipped_in_phase": clipped, **stats, **contacts.metrics(lo, hi),
                            "support_proxy_mean": float(proxy_rows[:, 1].mean()) if len(proxy_rows) else None,
                            "support_proxy_samples": len(proxy_rows)})
    return windows


def functional_verdict(result, case, error):
    if result["robot_terminated"]:
        return False
    if result["validation_errors"] or not case.get("functional_thresholds"):
        return None
    windows = {(row["phase"], row["window"]): row for row in result["windows"]}
    checks = []
    for gate in case["functional_thresholds"]:
        value = windows.get((gate["phase"], gate["window"]), {}).get(gate["metric"])
        if isinstance(value, np.generic):
            value = value.item()
        if not finite_number(value):
            error("functional_gate_unavailable", phase=gate["phase"], window=gate["window"], metric=gate["metric"])
            continue
        passed = ("min" not in gate or value >= gate["min"]) and ("max" not in gate or value <= gate["max"])
        checks.append({**gate, "observed": value, "passed": passed})
    result["functional_checks"] = checks
    return None if result["validation_errors"] else all(check["passed"] for check in checks)


def run_trial(binary, scene, policy, case, output, trace_reader, trial_cls, contact_cls,
              ranges=None, verify_diagnostic=False):
    name, onnx, cfg = policy
    output.mkdir()
    trace, report_path = output / "trace.jsonl", output / "sim_report.json"
    schedule, duration = case["schedule"], case["duration_s"]
    args = [str(binary), "--model", str(scene), "--policy", str(onnx), "--config", str(cfg),
            "--headless", "--standup-mode", case.get("standup", "direct"),
            "--duration", str(duration), "--cmd", *map(str, schedule[0][1:]), "--control-digest"]
    if len(schedule) > 1:
        args += ["--cmd-script", ";".join(f"{t}:" + ",".join(map(str, cmd)) for t, *cmd in schedule)]
    if case.get("bypass_yaml_limits", False):
        args.append("--ignore-command-limits")
    actual_args = [*args, "--trace-out", str(trace), "--json-out", str(report_path)]
    result = {"policy": name, "case": case["name"], "core_screen": case.get("core_screen", False),
              "args": actual_args, "schedule": schedule, "windows": [], "validation_errors": [],
              "initialization": case.get("standup", "direct"), "bypass_yaml_limits": case.get("bypass_yaml_limits", False)}

    def error(code, **details):
        result["validation_errors"].append({"code": code, **details})

    def execute(argv, logname):
        with (output / logname).open("w") as stream:
            try:
                return subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT).returncode
            except OSError as exc:
                stream.write(str(exc) + "\n")
                error("simulator_launch_failed", log=logname, detail=str(exc))
                return None

    rc = result["exit_code"] = execute(actual_args, "sim.log")
    if rc != 0:
        error("simulator_exit_code", exit_code=rc)
    report = result["report"] = read_report(report_path, error, duration, verify_diagnostic)
    records, terminal = read_trace(trace, trace_reader, case, error)
    reason = terminal["reason"] if terminal is not None else report.get("termination")
    result["robot_terminated"] = isinstance(reason, str) and reason in ROBOT_TERMINATIONS
    if terminal and report:
        if terminal["reason"] != report.get("termination"):
            error("trace_report_termination_mismatch", trace=terminal["reason"], report=report.get("termination"))
        if finite_number(report.get("survival_s")) and abs(terminal["tick"] * PHYSICS_DT - report["survival_s"]) > TIME_ATOL:
            error("trace_report_duration_mismatch")
    result["analysis_status"] = "unavailable"
    if len(records) >= 2:
        try:
            try:
                limit_cfg = yaml.safe_load(cfg.read_text())["commands"]["base_velocity"]["ranges"]
                limits = axis_ranges(limit_cfg)
            except (OSError, KeyError, TypeError, yaml.YAMLError):
                limits = None
            result["windows"] = measure(trial_cls(records), case, contact_cls, ranges, limits, error)
            result["analysis_status"] = "computed" if terminal is not None else "computed_prefix"
            bad = nonfinite_field(result["windows"])
            if bad:
                result["analysis_status"] = "computed_partial"
                error("nonfinite_analysis_value", field=bad)
        except (AssertionError, KeyError, ValueError, TypeError, ArithmeticError) as exc:
            result["analysis_status"] = "failed"
            error("analysis_failed", detail=str(exc))
    else:
        error("analysis_unavailable")
    if not result["windows"]:
        for phase, start, stop, command in phase_specs(case):
            course = command_status(command, ranges)
            for window, lo, hi in phase_windows(start, stop):
                result["windows"].append({"phase": phase, "window": window, "start_s": lo, "stop_s": hi,
                                          "requested": command, "actual": None, "observed_s": None,
                                          "full_window": False, "course_status": course,
                                          "ood": None if course == "unknown" else course == "ood"})
    if verify_diagnostic:
        off = output / "trace_disabled_report.json"
        off_rc = execute([*args, "--json-out", str(off)], "trace_disabled.log")
        if off_rc != 0:
            error("diagnostic_off_exit_code", exit_code=off_rc)
        off_report = read_report(off, error, duration, True)
        digest_on, digest_off = report.get("control_digest"), off_report.get("control_digest")
        passed = off_rc == rc and isinstance(digest_on, str) and bool(digest_on) and digest_on == digest_off
        result["trace_invariance"] = {"on": digest_on, "off": digest_off, "off_exit_code": off_rc, "passed": passed}
        if not passed:
            error("control_digest_mismatch", on=digest_on, off=digest_off)
    result["functional_pass"] = functional_verdict(result, case, error)
    result["evaluation_valid"] = not result["validation_errors"]
    return result


def load_diagnostics(d1_dir, gait_dir):
    sys.path[:0] = [str(d1_dir.resolve()), str(gait_dir.resolve())]
    steps = importlib.import_module("common").steps
    trial = importlib.import_module("metrics").Trial
    contact = importlib.import_module("contact_modes").Contact
    module_files = [Path(sys.modules[mod].__file__) for mod in ("common", "metrics", "contact_modes")]
    return steps, trial, contact, {str(p): file_sha(p) for p in module_files}


def axis_ranges(live):
    bounds = [live[k] for k in COMMAND_AXES]
    return bounds if all(isinstance(b, list) and len(b) == 2 and all(finite_number(v) for v in b) and b[0] <= b[1]
                         for b in bounds) else None


def checkpoint_ranges(entry, onnx, source_dir):
    """Use the actual checkpoint snapshot with an identified ONNX bundle."""
    try:
        snapshot = None
        if isinstance(entry, str):
            snapshot = (source_dir / entry).resolve()
            entry = json.loads(snapshot.read_text())
        if not isinstance(entry, dict) or entry.get("stage") != "checkpoint_saved":
            return None, "checkpoint_snapshot_unavailable"
        ckpt = entry["checkpoint"]
        if not isinstance(ckpt, str) or not ckpt.endswith(".pt"):
            return None, "checkpoint_identity_unavailable"
        sha = entry.get("onnx_sha256")
        model_dir = onnx.resolve().parent
        expected_snapshot = model_dir.parent.parent / "params" / Path(ckpt).with_suffix(".json").name
        same_run = (model_dir.name == Path(ckpt).stem and model_dir.parent.name == "exported"
                    and snapshot == expected_snapshot.resolve())
        identified = sha == file_sha(onnx) if sha is not None else same_run
        if not identified:
            return None, "onnx_checkpoint_mismatch"
        live = entry["effective_config"]["sampling"]["live_ranges"]
        bounds = axis_ranges(live)
        return (bounds, ckpt) if bounds is not None else (None, "invalid_live_ranges")
    except (OSError, KeyError, TypeError, ValueError):
        return None, "invalid_checkpoint_snapshot"


def write_results(output, results, assets):
    invalid = [r for r in results if not r["evaluation_valid"]]
    functional_failures = [r for r in results if r["functional_pass"] is False]
    exit_code = 1 if invalid else 2 if functional_failures else 0
    def key(r):
        return {"policy": r["policy"], "case": r["case"]}
    summary = {"evaluation_exit_code": exit_code, "trials": len(results),
               "valid_trials": len(results) - len(invalid),
               "invalid_trials": [{**key(r), "validation_errors": r["validation_errors"]} for r in invalid],
               "functional_failures": [{**key(r), "evaluation_valid": r["evaluation_valid"],
                                        "robot_terminated": r["robot_terminated"]} for r in functional_failures]}
    value = {"assets": assets, "summary": summary, "trials": results}
    (output / "results.json").write_text(json.dumps(output_values(value), indent=2, allow_nan=False) + "\n")
    rows = [{"policy": r["policy"], "case": r["case"], "exit_code": r["exit_code"], "core_screen": r["core_screen"],
             "analysis_status": r["analysis_status"], "initialization": r["initialization"],
             "evaluation_valid": r["evaluation_valid"], "functional_pass": r["functional_pass"],
             "robot_terminated": r["robot_terminated"],
             "validation_errors": json.dumps(output_values(r["validation_errors"]), allow_nan=False), **window}
            for r in results for window in r["windows"] or [{}]]
    with (output / "windows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(output_values(rows))
    print(f"{summary['valid_trials']}/{len(results)} contract-valid; "
          f"{len(functional_failures)} functional failures; batch exit {exit_code}.")
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", nargs="+", type=policy_spec)
    parser.add_argument("--cases", type=Path, default=SCREEN_CASES, help="JSON cases (default: H4 screening matrix)")
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--d1-code", type=Path, required=True)
    parser.add_argument("--gait-code", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--course-ranges", type=Path, help="JSON mapping policy labels to checkpoint snapshot paths/objects")
    parser.add_argument("--verify-diagnostic", action="store_true")
    args = parser.parse_args()
    if len({p[0] for p in args.policies}) != len(args.policies) or not args.binary.is_file():
        parser.error("require unique policy names and an available frozen diagnostic binary")
    cases = cases_from_json(args.cases)
    course = json.loads(args.course_ranges.read_text()) if args.course_ranges else {}
    if not isinstance(course, dict):
        parser.error("--course-ranges requires a JSON object")
    source_dir = args.course_ranges.resolve().parent if args.course_ranges else Path.cwd()
    ranges = {name: checkpoint_ranges(course.get(name), onnx, source_dir) for name, onnx, _ in args.policies}
    steps, trial, contact, modules = load_diagnostics(args.d1_code, args.gait_code)
    scene = ROOT / "assets/g1/scene_29dof.xml"
    args.output_dir.mkdir(parents=True)
    results = [run_trial(args.binary.resolve(), scene, policy, case, args.output_dir.resolve() / f"p{i:02d}_c{j:02d}",
                         steps, trial, contact, ranges[policy[0]][0], args.verify_diagnostic)
               for i, policy in enumerate(args.policies, 1) for j, case in enumerate(cases, 1)]
    assets = {"binary_sha256": file_sha(args.binary), "scene_sha256": file_sha(scene), "diagnostics_sources": modules,
              "policies": {name: {"onnx_sha256": file_sha(onnx), "yaml_sha256": file_sha(cfg),
                                   "live_course_ranges": ranges[name][0], "course_range_source": ranges[name][1]}
                           for name, onnx, cfg in args.policies}}
    return write_results(args.output_dir, results, assets)


if __name__ == "__main__":
    raise SystemExit(main())
