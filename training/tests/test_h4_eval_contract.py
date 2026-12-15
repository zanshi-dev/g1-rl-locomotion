"""Exercise the real CLI and batch exit codes with isolated simulator fault fixtures."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "scripts/eval_h4.py"
SCREEN = EVAL.with_name("h4_screen_cases.json")

SIM = r"""
import json
from pathlib import Path
import sys

a = sys.argv[1:]
def value(name):
    return a[a.index(name) + 1]
scenario = Path(value('--policy')).read_text()
initial = list(map(float, a[a.index('--cmd')+1:a.index('--cmd')+4]))
is_switch = '--cmd-script' in a
n = round(float(value('--duration')) / .002)
mode = None if not is_switch else value('--cmd-script')
schedule = ([(round(float(t)/.002), list(map(float, c.split(','))))
             for t,c in (part.split(':',1) for part in mode.split(';'))] if mode else [(0, initial)])
fallback = "duration_reached"
if scenario in ("truncated", "fall", "engine_error"):
    n -= 1
if scenario == "fall":
    fallback = "fall_detected"
elif scenario == "engine_error":
    fallback = "physics_error"
t0 = 1. if value('--standup-mode') == 'harness' else 0.
out = {"termination": fallback, "survival_s": n * .002, "control_digest": "a"}
if scenario == "missing_report":
    pass
elif scenario == "bad_report":
    Path(value('--json-out')).write_text('{invalid')
else:
    if scenario == "missing_field":
        del out["survival_s"]
    if scenario == "invalid_reason_type":
        out["termination"] = []
    if scenario == "nan_report":
        out["rmse_vx"] = float('nan')
    if scenario == "bad_digest" and '--trace-out' not in a:
        out['control_digest'] = 'b'
    Path(value('--json-out')).write_text(json.dumps(out))

if '--trace-out' in a:
    with Path(value('--trace-out')).open("w") as stream:
        for i in range(n):
            if scenario == "tick_gap" and i == 5:
                continue
            req = next(cmd for t,cmd in reversed(schedule) if t<=i)
            act = req
            if scenario == "clip":
                act = [-.5, 0., 0.]
            elif scenario == "wrong_sign":
                act = [abs(req[0]), 0., 0.]
            elif scenario == "wrong_other_axis":
                act = [req[0], .02, 0.]
            elif scenario == "bad_switch" and is_switch and i>=schedule[-1][0]:
                act = schedule[0][1]
            elif scenario == "midphase_glitch" and i == 6:
                act = [req[0], .02, 0.]
            vx = act[0] * (0. if scenario == "freeze" else .25 if scenario == "slow" else 1.)
            row = dict(kind="step", tick=i, policy_tick=i//10 if i%10==0 else -1, t=t0+i*.002,
                       pos=[0.,0.,.8], quat=[1.,0.,0.,0.], origin=[vx,0.,0.], com=[vx,0.,0.], omega=[0.,0.,act[2]],
                       requested=req, command=act, forces=[80.,80.])
            row.update({k:[0.]*29 for k in ('q','qdot','action','target','torque')})
            if i == 0:
                row.update(dt=.005 if scenario=="wrong_rate" else .002, policy_dt=.02, mass=35., gravity=9.81)
            if scenario == "timestamp_duplicate" and i == 7:
                row["t"] = t0+.012
            if scenario == "policy_tick_wrong" and i == 10:
                row["policy_tick"] = -1
            if scenario == "inf_trace" and i == 9:
                row["action"][0] = float('inf')
            stream.write(json.dumps(row)+'\n')
        if scenario != "no_end":
            stream.write(json.dumps(dict(kind='end',t=t0+n*.002,tick=n,
                                         pos=[0.,0.,.8], quat=[1.,0.,0.,0.],reason=fallback))+'\n')
raise SystemExit(2 if scenario == "fall" else 3 if scenario == "engine_error" else 0)
"""

# Minimal metric adapter for the CLI fault fixture. Real H3 metrics are exercised in the CPU smoke.
TRIAL = """
import numpy as np
class Trial:
    def __init__(self, records):
        self.rows, self.end = records[:-1], records[-1]
        self.dt, self.count = records[0]['dt'], len(self.rows)
        for k in ('command', 'requested', 'com', 'omega', 'forces'):
            setattr(self,k,np.asarray([r[k] for r in self.rows]))
        self.tracking_com = np.c_[self.com[:,:2], self.omega[:,2]]
    def bounds(self,a,b):
        return min(round(a/self.dt),self.count), min(round(b/self.dt),self.count)
    def metrics(self,a,b,requested):
        lo,hi = self.bounds(a,b)
        row = dict(start_s=a,stop_s=b,observed_s=(hi-lo)*self.dt,full_window=(hi*self.dt>=b-1e-8))
        if hi>lo:
            actual=self.command[lo]
            row['request_applied_equal'] = bool(np.allclose(actual,requested,rtol=0,atol=1e-12))
            row['com_completion_vx'] = self.com[lo:hi,0].mean()/actual[0] if actual[0] else None
        return row
"""


@pytest.fixture(scope="module")
def cli(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("h4_contract")
    binary = tmp / "fixture_sim"
    binary.write_text("#!" + sys.executable + "\n" + SIM)
    binary.chmod(0o700)
    (tmp / "common.py").write_text(
        "import json\ndef steps(path):\n    with path.open() as f:\n        yield from map(json.loads, f)\n")
    (tmp / "metrics.py").write_text(TRIAL)
    (tmp / "contact_modes.py").write_text(
        "class Contact:\n    def __init__(self,*a,**kw): pass\n    def metrics(self,*a): return {}\n")
    cfg = tmp / "deploy.yaml"
    cfg.write_text('{"commands":{"base_velocity":{"ranges":{"lin_vel_x":[-0.5,1.5],'
                   '"lin_vel_y":[-0.5,0.5],"ang_vel_z":[-1.2,1.2]}}}}')
    def execute(tag, scenarios, cases, *, course=None):
        plans = []
        for scenario in scenarios:
            folder = tmp / scenario / "model_1000"
            folder.mkdir(parents=True, exist_ok=True)
            onnx = folder / "policy.onnx"
            onnx.write_text(scenario)
            plans.append(f"{scenario}={onnx}:{cfg}")
        out = tmp / tag
        args = [sys.executable, "-B", str(EVAL), *plans, "--binary", str(binary), "--output-dir", str(out),
                "--d1-code", str(tmp), "--gait-code", str(tmp), "--verify-diagnostic"]
        if cases is not None:
            path = tmp / f"{tag}.json"
            path.write_text(json.dumps(cases))
            args.extend(["--cases", str(path)])
        if course is not None:
            path = tmp / f"{tag}_course.json"
            path.write_text(json.dumps(course))
            args.extend(["--course-ranges", str(path)])
        proc = subprocess.run(args, text=True, capture_output=True)
        assert (out / "results.json").is_file(), proc.stderr
        return proc.returncode, json.loads((out / "results.json").read_text()), out
    return execute


BAD = {
    "clip": "actual_command_mismatch", "wrong_sign": "actual_command_mismatch",
    "wrong_other_axis": "actual_command_mismatch", "truncated": "trace_duration_mismatch",
    "missing_report": "report_missing", "bad_report": "report_unreadable", "missing_field": "report_invalid_fields",
    "invalid_reason_type": "report_invalid_fields", "fall": "unexpected_termination",
    "engine_error": "simulator_exit_code", "bad_switch": "actual_command_mismatch", "bad_digest": "control_digest_mismatch",
    "timestamp_duplicate": "trace_timestamp", "tick_gap": "trace_physics_tick", "wrong_rate": "trace_sample_rate_or_initial_fields",
    "policy_tick_wrong": "trace_policy_tick", "nan_report": "nonfinite_report_value", "inf_trace": "nonfinite_trace_value",
    "no_end": "trace_end_missing", "midphase_glitch": "actual_command_mismatch",
}


@pytest.fixture(scope="module")
def fault_batch(cli):
    cases = [{"name":"fixed", "duration_s":.04, "schedule":[[0,-.8,0,0]]},
             {"name":"switch", "duration_s":.04, "schedule":[[0,-.8,0,0],[.02,.5,0,0]]}]
    # Keep the good policy last to prove the CLI collects it after failed policies.
    return cli("fault_batch", [*BAD, "nominal"], cases)


@pytest.mark.parametrize("scenario,code", BAD.items())
def test_cli_rejects_contract_fault_and_retains_artifacts(fault_batch, scenario, code):
    rc, data, out = fault_batch
    assert rc == data["summary"]["evaluation_exit_code"] == 1
    row = next(r for r in data["trials"] if r["policy"] == scenario and
               r["case"] == ("switch" if scenario == "bad_switch" else "fixed"))
    assert row["evaluation_valid"] is False
    assert code in {e["code"] for e in row["validation_errors"]}
    assert row["functional_pass"] is (False if scenario == "fall" else None)
    assert row["robot_terminated"] is (scenario == "fall")
    trace = Path(row["args"][row["args"].index("--trace-out")+1])
    assert trace.is_file() and trace.is_relative_to(out)
    if scenario not in ("missing_report",):
        assert trace.with_name("sim_report.json").is_file()
    if scenario == "clip":
        assert row["analysis_status"] == "computed"
        assert row["windows"][0]["requested"] == [-.8,0,0]
        assert row["windows"][0]["actual"] == [-.5,0,0]
        assert row["windows"][0]["yaml_clipped_in_phase"]
        assert "yaml_command_clipped" in {e["code"] for e in row["validation_errors"]}
    if scenario in ("truncated", "fall"):
        assert row["analysis_status"] == "computed"
        assert not row["windows"][0]["full_window"]
        assert {"phase_incomplete","window_incomplete"} <= {e["code"] for e in row["validation_errors"]}
    if scenario in ("tick_gap","no_end"):
        assert row["analysis_status"] == "computed_prefix"
        assert row["windows"][0]["observed_s"] < .04
    if scenario == "midphase_glitch":
        assert len(row["windows"][0]["applied_command_segments"]) == 3


def test_complete_valid_runs_after_faults(fault_batch):
    _, data, _ = fault_batch
    good = [r for r in data["trials"] if r["policy"] == "nominal"]
    assert len(good) == 2
    assert all(r["evaluation_valid"] and r["functional_pass"] is None and not r["validation_errors"]
               and r["trace_invariance"]["passed"] for r in good)


def test_valid_functional_failure_retained_and_cli_exit_is_distinct(cli):
    cases = [{"name":"tracking","duration_s":.04,"schedule":[[0,-.3,0,0]],
              "functional_thresholds":[{"phase":1,"window":"full","metric":"com_completion_vx","min":.70}]}]
    rc, data, out = cli("functional_batch", ["freeze","slow","nominal"], cases)
    assert rc == 2 and not data["summary"]["invalid_trials"]
    assert len(data["summary"]["functional_failures"]) == 2
    rows = data["trials"]
    assert [r["functional_pass"] for r in rows] == [False, False, True]
    assert all(r["analysis_status"] == "computed" and r["evaluation_valid"] for r in rows)
    assert [r["windows"][0]["com_completion_vx"] for r in rows] == pytest.approx([0.,.25,1.])
    assert len(list(out.glob("*/trace.jsonl"))) == 3


def test_standard_matrix_and_checkpoint_specific_course_labels(cli):
    config = json.loads(SCREEN.read_text())
    commands = {"stand":[0,0,0],"forward_0p2":[.2,0,0],"forward_0p5":[.5,0,0],"backward_0p3":[-.3,0,0],
                "backward_0p5":[-.5,0,0],"left_0p2":[0,.2,0],"right_0p2":[0,-.2,0],
                "left_0p3":[0,.3,0],"right_0p3":[0,-.3,0],"yaw_pos_0p5":[0,0,.5],"yaw_neg_0p5":[0,0,-.5]}
    assert {r["name"]:r["schedule"][0][1:] for r in config} == commands
    assert {r["name"] for r in config if r["core_screen"]} == {
        "backward_0p3","left_0p2","right_0p2","yaw_pos_0p5","yaw_neg_0p5"}
    assert all(r["duration_s"]==10 and len(r["schedule"])==1 for r in config)
    meta = {"stage":"checkpoint_saved","checkpoint":"model_1000.pt","onnx_sha256":hashlib.sha256(b"nominal").hexdigest(),
            "effective_config":{"sampling":{"live_ranges":{
        "lin_vel_x":[-.3,.5],"lin_vel_y":[-.2,.2],"ang_vel_z":[-.5,.5]}}}}
    rc, data, _ = cli("course", ["nominal","alternate","unlinked"], config[:1]+config[3:5],
                     course={"nominal":meta, "alternate":{**meta,"checkpoint":"model_3499.pt"},
                             "unlinked":{k:v for k,v in meta.items() if k != "onnx_sha256"}})
    assert rc == 0
    out = {(r["policy"],r["case"]):r for r in data["trials"]}
    assert [w["course_status"] for w in out["nominal","backward_0p3"]["windows"]] == ["in_domain"]*3
    assert [w["course_status"] for w in out["nominal","backward_0p5"]["windows"]] == ["ood"]*3
    assert [w["course_status"] for w in out["alternate","backward_0p5"]["windows"]] == ["unknown"]*3
    assert [w["course_status"] for w in out["unlinked","backward_0p5"]["windows"]] == ["unknown"]*3
    assert [w["window"] for w in out["nominal","stand"]["windows"]] == ["full","startup","steady"]


def test_shortened_second_command_phase(fault_batch):
    rc, data, _ = fault_batch
    row = next(r for r in data["trials"] if r["policy"] == "truncated" and r["case"] == "switch")
    assert rc == 1 and not row["evaluation_valid"]
    full = [w for w in row["windows"] if w["window"] == "full"]
    assert [w["full_window"] for w in full] == [True, False]
    assert any(e["phase"] == 2 for e in row["validation_errors"] if e["code"] == "phase_incomplete")


def test_native_snapshot_must_be_from_the_same_run(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EVAL.parent))
    from eval_h4 import checkpoint_ranges

    onnx = tmp_path / "first/exported/model_1000/policy.onnx"
    onnx.parent.mkdir(parents=True)
    onnx.write_bytes(b"fixture")
    meta = {"stage":"checkpoint_saved", "checkpoint":"model_1000.pt",
            "effective_config":{"sampling":{"live_ranges":{
                "lin_vel_x":[-.3,.5], "lin_vel_y":[-.2,.2], "ang_vel_z":[-.5,.5]}}}}
    for run in ("first","other"):
        photo = tmp_path / run / "params/model_1000.json"
        photo.parent.mkdir(parents=True)
        photo.write_text(json.dumps(meta))
    assert checkpoint_ranges("first/params/model_1000.json", onnx, tmp_path)[0] == [[-.3,.5],[-.2,.2],[-.5,.5]]
    assert checkpoint_ranges("other/params/model_1000.json", onnx, tmp_path)[0] is None
