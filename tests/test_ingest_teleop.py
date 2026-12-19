import json
import math

import numpy as np
import pytest

from symbiont_data.ingest.teleop_csv import TeleopSchemaError, load_teleop_csv, load_teleop_json, load_teleop_mcap
from symbiont_data.registry import get

EMB = get("so101_6dof")
JOINTS = list(EMB.joint_names)


def _csv(path, rows, header=None):
    header = header or ["timestamp", *JOINTS]
    lines = [",".join(header)] + [",".join(str(v) for v in r) for r in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


def _rows(n, dt=0.1, t0=5.0, value=0.25):
    return [[t0 + i * dt, *([value] * len(JOINTS))] for i in range(n)]


def test_csv_happy_path_rebases_time_and_keeps_radians(tmp_path):
    p = _csv(tmp_path / "ep.csv", _rows(4, dt=0.1, t0=5.0))
    ep = load_teleop_csv(p, EMB, angle_unit="rad", time_unit="s", task="pick")
    np.testing.assert_allclose(ep["t"], [0.0, 0.1, 0.2, 0.3])
    assert ep["q"].shape == (4, EMB.dof)
    np.testing.assert_allclose(ep["q"], 0.25)
    assert ep["task"] == "pick"
    assert any("t0_offset" in f for f in ep["flags"])  # rebase is recorded, not silent
    assert ep["source"] == str(p)


def test_csv_degrees_converted_and_flagged(tmp_path):
    p = _csv(tmp_path / "ep.csv", _rows(3, value=90.0))
    ep = load_teleop_csv(p, EMB, angle_unit="deg", time_unit="s", task="t")
    np.testing.assert_allclose(ep["q"], math.pi / 2)
    assert "angle_unit=deg->rad" in ep["flags"]


def test_csv_milliseconds_converted(tmp_path):
    rows = [[1000.0 + i * 100.0, *([0.0] * len(JOINTS))] for i in range(3)]
    ep = load_teleop_csv(_csv(tmp_path / "ms.csv", rows), EMB, angle_unit="rad", time_unit="ms", task="t")
    np.testing.assert_allclose(ep["t"], [0.0, 0.1, 0.2])
    assert "time_unit=ms->s" in ep["flags"]


def test_unit_must_be_declared_not_guessed(tmp_path):
    p = _csv(tmp_path / "ep.csv", _rows(3))
    with pytest.raises(ValueError, match="angle_unit must be one of"):
        load_teleop_csv(p, EMB, angle_unit="furlongs", time_unit="s", task="t")
    with pytest.raises(ValueError, match="time_unit must be one of"):
        load_teleop_csv(p, EMB, angle_unit="rad", time_unit="", task="t")
    with pytest.raises(TypeError):  # unit arguments are keyword-only with no default
        load_teleop_csv(p, EMB, "rad", "s", "t")


def test_missing_joint_column_is_named(tmp_path):
    header = ["timestamp", *JOINTS[:-1]]  # gripper column absent
    rows = [[0.0, *([0.0] * (len(JOINTS) - 1))], [0.1, *([0.0] * (len(JOINTS) - 1))]]
    with pytest.raises(TeleopSchemaError, match="missing joint columns.*gripper"):
        load_teleop_csv(_csv(tmp_path / "m.csv", rows, header), EMB, angle_unit="rad", time_unit="s", task="t")


def test_extra_columns_are_ignored_and_listed(tmp_path):
    header = ["timestamp", *JOINTS, "cam_frame_id"]
    rows = [[*r, 7] for r in _rows(3)]
    ep = load_teleop_csv(_csv(tmp_path / "x.csv", rows, header), EMB, angle_unit="rad", time_unit="s", task="t")
    assert "ignored_columns=cam_frame_id" in ep["flags"]


def test_non_numeric_cell_reports_row(tmp_path):
    rows = _rows(3)
    rows[1][2] = "oops"
    with pytest.raises(TeleopSchemaError, match=r"row 2.*not a number"):
        load_teleop_csv(_csv(tmp_path / "bad.csv", rows), EMB, angle_unit="rad", time_unit="s", task="t")


def test_empty_cell_is_a_schema_error_not_nan(tmp_path):
    rows = _rows(3)
    rows[1][2] = ""
    with pytest.raises(TeleopSchemaError, match=r"row 2.*not a number"):
        load_teleop_csv(_csv(tmp_path / "empty.csv", rows), EMB, angle_unit="rad", time_unit="s", task="t")


def test_nan_is_flagged_and_kept_for_forensics(tmp_path):
    rows = _rows(3)
    rows[2][2] = float("nan")  # column 2 is joint index 1, shoulder_lift
    ep = load_teleop_csv(_csv(tmp_path / "nan.csv", rows), EMB, angle_unit="rad", time_unit="s", task="t")
    assert np.isnan(ep["q"][2, 1])
    assert "nonfinite=shoulder_lift:1" in ep["flags"]


def test_non_monotonic_timestamps_flagged_and_kept(tmp_path):
    rows = _rows(4)
    rows[2][0] = rows[1][0]  # duplicate tick
    ep = load_teleop_csv(_csv(tmp_path / "dup.csv", rows), EMB, angle_unit="rad", time_unit="s", task="t")
    assert len(ep["t"]) == 4  # kept, so the forensics timestamp checks can see it
    assert "nonmonotonic_dt=1" in ep["flags"]


def test_gripper_is_a_joint_in_angle_unit(tmp_path):
    # shortcut: gripper is treated as an angle in angle_unit; percent or mm gripper logs are not converted and need their own unit
    rows = [[0.1 * i, *([0.0] * (len(JOINTS) - 1)), 90.0] for i in range(3)]
    ep = load_teleop_csv(_csv(tmp_path / "g.csv", rows), EMB, angle_unit="deg", time_unit="s", task="t")
    np.testing.assert_allclose(ep["q"][:, -1], math.pi / 2)
    assert EMB.joint_names[-1] == "gripper"


def test_out_of_limit_samples_flagged_not_clipped(tmp_path):
    rows = _rows(3, value=0.0)
    rows[0][2] = 3.0  # shoulder_lift limit is +-1.75 rad
    ep = load_teleop_csv(_csv(tmp_path / "lim.csv", rows), EMB, angle_unit="rad", time_unit="s", task="t")
    assert ep["q"][0, 1] == 3.0
    assert "out_of_limit=shoulder_lift:1" in ep["flags"]


def test_json_happy_path(tmp_path):
    doc = {
        "task": "wipe", "angle_unit": "deg", "time_unit": "s",
        "timestamp": [0.0, 0.5, 1.0],
        "joints": {j: [0.0, 0.0, 45.0] for j in JOINTS},
    }
    p = tmp_path / "ep.json"
    p.write_text(json.dumps(doc))
    ep = load_teleop_json(p, EMB)
    assert ep["task"] == "wipe"
    np.testing.assert_allclose(ep["q"][2], math.pi / 4)
    assert "angle_unit=deg->rad" in ep["flags"]


def test_json_missing_key_is_named(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"task": "t", "angle_unit": "rad", "timestamp": [0.0, 1.0], "joints": {}}))
    with pytest.raises(TeleopSchemaError, match="time_unit"):
        load_teleop_json(p, EMB)


def test_mcap_reads_generated_file(tmp_path):
    mcap_writer = pytest.importorskip("mcap.writer").Writer

    p = tmp_path / "teleop.mcap"
    with open(p, "wb") as f:
        w = mcap_writer(f)
        w.start()
        sid = w.register_schema(name="joints", encoding="jsonschema", data=b"{}")
        cid = w.register_channel(topic="/leader/joints", message_encoding="json", schema_id=sid)
        for i in range(3):
            payload = {j: 0.1 * i for j in JOINTS}
            w.add_message(channel_id=cid, log_time=1_000_000_000 * (i + 1), data=json.dumps(payload).encode(),
                          publish_time=1_000_000_000 * (i + 1))
        w.finish()

    ep = load_teleop_mcap(p, "/leader/joints", EMB, angle_unit="rad", task="pick")
    np.testing.assert_allclose(ep["t"], [0.0, 1.0, 2.0])  # log_time is ns; rebased to start at 0
    np.testing.assert_allclose(ep["q"][:, 0], [0.0, 0.1, 0.2])
    assert "time_unit=ns->s" in ep["flags"]


def test_mcap_unknown_topic_is_an_error(tmp_path):
    mcap_writer = pytest.importorskip("mcap.writer").Writer

    p = tmp_path / "empty.mcap"
    with open(p, "wb") as f:
        w = mcap_writer(f)
        w.start()
        w.finish()
    with pytest.raises(TeleopSchemaError, match="no messages on topic"):
        load_teleop_mcap(p, "/nope", EMB, angle_unit="rad", task="t")


def test_flagged_defects_reach_existing_forensics_checks(tmp_path):
    from symbiont_data.forensics.checks import count_nonfinite, detect_timestamp_issues

    rows = _rows(5)
    rows[2][0] = rows[1][0]  # duplicate tick
    rows[3][2] = float("nan")  # shoulder_lift NaN
    ep = load_teleop_csv(_csv(tmp_path / "f.csv", rows), EMB, angle_unit="rad", time_unit="s", task="t")
    report = detect_timestamp_issues(ep["t"])
    assert (report.duplicates, report.non_monotonic) == (1, 0)
    assert report.flagged
    assert count_nonfinite(ep["q"]) == 1
