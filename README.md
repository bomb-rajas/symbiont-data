# SymbiontData

A robotics dataset harmonizer that pairs a typed embodiment registry with forensic detectors for silent data bugs (quaternion convention swaps, unit drift, NaN bursts, timestamp dropouts), tested against a seeded fault-injection benchmark.

Status: Phase A vertical slice. Most of the planned scope is not implemented yet; see the checklist below.

## Pipeline

```mermaid
flowchart LR
    REG[Embodiment registry]:::done --> SYN[Synthetic generator]:::done
    SYN --> V3[LeRobot-v3-style writer/reader]:::done
    V3 --> READ[read_v3]:::done
    READ --> DET[Forensic detectors]:::done
    FI[Fault injection]:::done --> DET
    DET --> BENCH[Confusion table + PNG]:::done
    RAW[Raw teleop CSV/JSON/MCAP]:::planned --> CANON[Canonical Parquet+JSON]:::planned
    RLDS[RLDS/OXE adapter]:::planned --> CANON
    CANON --> DET
    DET --> REL[Scorecard / snapshot gate / Data Card]:::planned
    REG --> SIM[URDF/MJCF/USD parity]:::planned

    classDef done fill:#d9f2d9,stroke:#2e7d32;
    classDef planned fill:#eeeeee,stroke:#9e9e9e,stroke-dasharray: 4 3;
```

Green nodes are implemented and tested. Grey dashed nodes are planned.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' && .venv/bin/python -m pytest -q && .venv/bin/python scripts/smoke.py
```

Other entry points:

- `.venv/bin/python scripts/run_fault_injection.py` prints both confusion tables and writes `assets/forensics_confusion.png` (easy arm) and `assets/forensics_confusion_hard.png` (hard arm).
- `.venv/bin/python scripts/quat_failure_region.py` sweeps clean wxyz rotation angles and prints where the quaternion detector misfires.
- `.venv/bin/python -m symbiont_data` lists built-in embodiments with fingerprints.
- `.venv/bin/python scripts/real_data_report.py` runs the forensics on the downloaded real dataset (see **Real data**). Without the data it prints `data not found: download steps in README` and exits 0.

## Feature checklist

Done means code and a passing test exist. Everything else is planned.

**Embodiment registry**
- [x] Immutable Pydantic v2 `Embodiment`, semver `version`, validated shapes (`tests/test_registry.py`)
- [x] SHA-256 fingerprint over canonical JSON
- [x] Built-ins `so101_6dof` and `franka_panda_7dof` (limits are nominal, not calibrated)
- [x] `aloha_bimanual_14dof` is a STUB (placeholder names and limits). It is excluded from the consistency test count and tested only for its STUB marker.
- [x] Quaternion convention tag (`wxyz` | `xyzw`)
- [x] Control Hz, action space, cameras, free-text provenance
- [ ] Built-ins `ur5e_6dof`, `companion_head_arm_ext`
- [ ] Full ROS REP 103 frame tree (only a `base_frame` string field exists)
- [ ] Unit validation and structured provenance (`units` is a stored dict, not checked)
- [ ] Sensor modality schema

**Ingest**
- [x] LeRobot-v3-style writer and reader, no videos. Not validated against the `lerobot` library (`tests/test_lerobot_v3.py`)
- [x] `meta/info.json` (splits, per-feature fps, data/video file-size fields), `meta/stats.json` (min/max/mean/std/count for every feature), `meta/tasks.parquet`, `meta/episodes/chunk-000/file-000.parquet` (data/chunk_index, data/file_index)
- [x] float32 `observation.state` and `action` (`action` = next-step joint target)
- [x] Data files roll over at a frame budget (`FILE_FRAMES`, whole episodes); files per chunk capped at `CHUNK_SIZE=1000`, tested with `CHUNK_SIZE=2`
- [x] `stats.json` read-back test against the data (`test_stats_json_matches_data`)
- [ ] Validation against the `lerobot` library: not installed. `pip install --dry-run lerobot` resolved lerobot 0.7.1 and would pull torch 2.15.0, torchvision, opencv-python-headless and others; no numpy or pandas re-pin was listed. Kept as LeRobot-v3-style, not validated.
- [x] Synthetic smooth episode generator (`make_episode`)
- [x] Real LeRobot v3.0 reader `read_lerobot_v3` (list-typed columns, optional `observation.ee_quat`, episode boundaries from `meta/episodes` with cross-checks, clear errors for missing data or other versions). Tests use `write_v3` output; one test runs on the real dataset and skips when it is absent (`tests/test_lerobot_reader.py`)
- [ ] `videos/<cam>/chunk-XXX/file-YYY.mp4` (no video directory is written)
- [ ] Canonical Parquet+JSON format (separate from LeRobot layout)
- [ ] RLDS/OXE mirror adapter
- [ ] Raw teleop CSV/JSON/MCAP ingester
- [ ] Multi-embodiment generator beyond the two exercised registry entries

**Forensics**
- [x] Quaternion component-order detection, scalar-dominance heuristic with an explicit `undecidable` verdict. Misfires on clean rotations past about 90 deg (measured below; `tests/test_quaternion.py`)
- [x] Quaternion swap fix (`fix_quat_swap`)
- [x] Unit drift, degrees-as-radians only, against joint limits; median over joints of p99 |q| (a single glitch row does not flag). Radians-as-degrees is not checked (`tests/test_checks.py`)
- [x] Timestamp non-monotonic, duplicate, and dropped-frame detection (a step over `gap_factor` x median counts at least one dropped frame)
- [x] Non-finite value counter
- [x] Registry-aware unit conversion `limits_in_unit` (registry limits rad to deg; `so101_6dof` itself is unchanged)
- [x] State-vs-action lag search `state_action_lag` (`tests/test_checks.py`)
- [x] Real-data forensics report `scripts/real_data_report.py` (`tests/test_real_report.py`)
- [x] Geodesic SLERP resampler with antipodal shortest path (`tests/test_quaternion.py`)
- [x] Fault-injection benchmark, 4 bug types, easy arm (circular) and hard arm (`scripts/smoke.py`, `scripts/run_fault_injection.py`)
- [ ] Antipodal sign-flip detection (SLERP handles it, no detector)
- [ ] Non-unit quaternion flagging (deviation is computed in the verdict, not flagged)
- [ ] Frame and gimbal-lock audit
- [ ] Unit drift for mm/m and s/ms/ns
- [ ] Timestamp skew and jitter
- [ ] Deterministic resampler for non-quaternion signals
- [ ] 12-bug benchmark with repair RMSE (only 4 bug types exist)
- [ ] Quaternion misfire fix for rotations past 90 deg (needs an FK or range prior, not a threshold change)

**Release**
- [ ] Quality scorecard
- [ ] Snapshot validator with PASS/WARN/BLOCK JSON and exit code
- [ ] SHA-256 manifest
- [ ] Lineage DAG
- [ ] Data Card
- [ ] Dataset diff

**Sim parity**
- [ ] RobotModelIR
- [ ] URDF, MJCF, and USDA readers and writers
- [ ] Inertia validity checks
- [ ] FK parity and planted-divergence test

## Design notes

**Quaternion detection.** The original plan was to choose the component order by geodesic step-size smoothness. That cannot work: permuting components is an isometry of S^3, so every consecutive geodesic angle is identical under both readings. The detector instead checks scalar dominance: the true scalar part is the largest-magnitude component when the rotation is within about 90 degrees of identity. This is a documented shortcut. If the two hypotheses' scalar-dominance fractions differ by less than 0.1 (`UNDECIDABLE_GAP`), the verdict is `undecidable` and no guess is made. The verdict does not fix the misfire. Clean wxyz streams past about 90 degrees are still reported as `swapped`, as the measurement below shows. Upgrade to a forward-kinematics check once `sim_parity` exists.

**Quaternion conventions.** SciPy stores quaternions as xyzw. The detectors and the SLERP resampler convert to xyzw internally and convert back to the declared convention on output.

| Library / context | Component order | Notes |
|---|---|---|
| SciPy `Rotation`, `Slerp` | xyzw | Used internally here |
| ROS 2 (`geometry_msgs`, tf2) | xyzw | Registry default for `franka_panda_7dof` |
| MuJoCo | wxyz | `so101_6dof` declares wxyz |
| Eigen constructor | wxyz | Internal storage is xyzw |

**Synthetic data caveat.** The easy arm generates rotations within about 50 degrees of identity, the regime the scalar-dominance detector assumes. Its perfect scores are therefore circular by construction and show only that the detectors match their own generator. The hard arm (below) relaxes the rotation range to 180 degrees, uses all 23 non-identity quaternion reorderings, swings joints 5% of their range, and drops single frames. It is still synthetic and does not establish performance on real teleoperation logs.

## Verified results

Run on this machine with Python 3.13.11. Seed is 0 for the smoke run and for the benchmark. Timings are warm-cache (repeat runs, after the first).

Commands and output, copied from the run:

```
$ .venv/bin/python -m pytest -q
....................................... [100%]
39 passed in 4.00s

$ .venv/bin/python scripts/smoke.py
roundtrip ok: so101_6dof episodes=4 frames=800
roundtrip ok: franka_panda_7dof episodes=4 frames=800
EASY arm (circular by construction; regression guard): 100 episodes, 50 corrupted, seed=0
bug                   TP   FP   FN   TN    prec  recall      F1     FPR
quat_swap             14    0    0   86   1.000   1.000   1.000   0.000
deg_rad               12    0    0   88   1.000   1.000   1.000   0.000
nan_burst              9    0    0   91   1.000   1.000   1.000   0.000
timestamp_dropout     15    0    0   85   1.000   1.000   1.000   0.000
OVERALL               50    0    0  350   1.000   1.000   1.000   0.000
HARD arm (rotations to 180 deg, 23 quat reorders, 5% joint swing, 1-frame dropouts; not gated): 100 episodes, 50 corrupted, seed=0
bug                   TP   FP   FN   TN    prec  recall      F1     FPR
quat_swap              3    0    7   90   1.000   0.300   0.462   0.000
deg_rad               14    0    0   86   1.000   1.000   1.000   0.000
nan_burst             10    0    0   90   1.000   1.000   1.000   0.000
timestamp_dropout     16    0    0   84   1.000   1.000   1.000   0.000
OVERALL               43    0    7  350   1.000   0.860   0.925   0.000
smoke PASS
```

Circular by construction; 1.000 is a regression guard, not a performance estimate.

Smoke wall time, warm cache, three runs with `/usr/bin/time -p`: 0.66 s, 0.65 s, 0.64 s real. The pytest run above reports 0.58 s.

**Benchmark reading.** The easy arm is circular: its generator matches the detectors' assumptions. The hard arm is the honest number. Quaternion recall falls to 0.300 (3 of 10 labelled swaps). Of the 7 misses, 4 returned verdict `ok` and 3 returned `undecidable`. Its deg_rad recall stays at 1.000 with a 5% joint swing. This is a known gap: the arm does not test joints whose degree values stay under the 1.5x limit ratio, so it says nothing about near-zero motion. On the hard arm, quaternion false positives are 0 across the 90 episodes not labelled quat_swap (its FP column). The constant-rotation sweep below shows the misfire is real for constant rotations past 90 degrees.

Figures: `assets/forensics_confusion.png` (easy arm) and `assets/forensics_confusion_hard.png` (hard arm), both written by `scripts/run_fault_injection.py`. Their numbers match the tables above.

**Quaternion misfire region.** `scripts/quat_failure_region.py`, seed 0, 500 clean wxyz streams per angle, each a constant rotation about a random axis, T=200, declared wxyz. Columns are fractions of streams.

```
$ .venv/bin/python scripts/quat_failure_region.py
seed=0 T=200 streams_per_angle=500 declared=wxyz (all clean)
 angle  swapped(FP)  undecidable      ok
     0        0.000        0.000   1.000
    10        0.000        0.000   1.000
    20        0.000        0.000   1.000
    30        0.000        0.000   1.000
    40        0.000        0.000   1.000
    50        0.000        0.000   1.000
    60        0.000        0.000   1.000
    70        0.000        0.000   1.000
    80        0.000        0.000   1.000
    90        0.000        0.000   1.000
   100        0.174        0.316   0.510
   110        0.304        0.582   0.114
   120        0.330        0.670   0.000
   130        0.352        0.648   0.000
   140        0.336        0.664   0.000
   150        0.328        0.672   0.000
   160        0.348        0.652   0.000
   170        0.372        0.628   0.000
   180        0.330        0.670   0.000
```

Clean streams are never flagged up to 90 degrees. From 100 degrees the false-positive rate rises to about a third. Past 120 degrees the detector abstains on about two thirds of streams, and the remaining third are false `swapped` verdicts. The pinned test `test_known_failure_clean_150deg_stream_flagged` locks this in.

## Real data

Source: [`lerobot/svla_so101_pickplace`](https://huggingface.co/datasets/lerobot/svla_so101_pickplace), a LeRobot v3.0 dataset. The license is Apache-2.0 as stated by the dataset owner; this repo did not re-check it on the Hub page. The data is not committed (`/data/` is gitignored). Only `data/*` and `meta/*` are fetched, so the camera videos are not downloaded and are not read.

Download:

```bash
hf download lerobot/svla_so101_pickplace --repo-type dataset --include "data/*" --include "meta/*" --local-dir data/svla_so101_pickplace
```

Run the report (`.venv/bin/python scripts/real_data_report.py`). Output, copied from the run:

```
dataset: data/svla_so101_pickplace  codebase_version=v3.0  robot_type=so100_follower  fps=30
episodes=50 frames=11939 tasks=['pink lego brick into the transparent box']
check                       result
joint names                 match so101_6dof (after stripping .pos)
robot_type vs registry      info.json says 'so100_follower'; registry id 'so101_6dof' (reported, not a bug)
non-finite values           0 (state, action, timestamp)
unit vs rad limits          ratio 51.12 (threshold 1.5) -> flagged=True -> rad expectation violated
unit vs deg limits          ratio 0.89 -> flagged=False -> degree expectation not violated
frames at exactly +-100     shoulder_lift action=12 state=0, elbow_flex action=58 state=0
unit verdict                ambiguous: degrees vs normalized range (+-100)
per joint (limit columns: registry rad limits converted to deg; unit ambiguous, so values are raw):
  joint               min      max   p99|q|   lim lo   lim hi  out-of-lim
  shoulder_pan     -92.65    88.10    87.86  -110.01   110.01           0
  shoulder_lift    -98.91     8.79    98.83  -100.27   100.27           0
  elbow_flex        16.81    99.37    99.28   -96.83    96.83        4175
  wrist_flex        34.04    98.64    95.73   -95.11    95.11         185
  wrist_roll       -92.28   -20.20    92.19  -156.99   162.72           0
  gripper            1.21    32.68    31.07     0.00   100.27           0
out-of-lim counts are an artefact of the unit ambiguity (limits are in deg, data may be normalized), not a finding
timestamp non-monotonic     0
timestamp duplicates        0
timestamp dropped frames    0 (episodes flagged: 0)
dt vs 1/fps                 median dt 0.033333s (1/fps=0.033333), max |dt-1/fps| 5.09e-07s (float32 timestamps)
episode start t0            max |t[0]| 0.00e+00s
action vs state lag         best k=4 frames (133 ms); mean MAE lag0=2.968, lag4=0.861 (raw units)
  per-episode best k        min 4 / median 4 / max 4 frames; histogram {4: 50}
  gripper best k            4 frames; MAE lag0=2.336, best=1.549
  per-joint best k          {'shoulder_pan': 4, 'shoulder_lift': 4, 'elbow_flex': 4, 'wrist_flex': 4, 'wrist_roll': 4, 'gripper': 4}
frames per episode          min 183 / median 230 / max 306
duration s per episode      min 6.10 / median 7.68 / max 10.20 (frames / fps)
```

What the run shows:

- Unit is ambiguous: degrees or a LeRobot-style normalized ±100 range. `info.json` declares no units. The rad expectation is violated: against the registry limits in radians the ratio is 51.12 (threshold 1.5). The degree expectation is not violated: against the same limits converted to degrees the ratio is 0.89. The data also fits a normalized range. `action` sits exactly on -100 for `shoulder_lift` (12 frames) and exactly on +100 for `elbow_flex` (58 frames). `state` never reaches ±100 (largest `|state|` is 99.37).
- The `elbow_flex` out-of-limit count (4175 frames) is an artefact of the unit ambiguity, not a finding. It compares raw values with limits converted from radians to degrees. The `wrist_flex` count (185 frames) comes from the same comparison and has the same caveat. The registry limits are nominal, not calibrated.
- No NaN values, no non-monotonic or duplicate timestamps, no dropped frames. Timestamp steps match 1/30 s to 5.09e-07 s, which is float32 precision.
- Observed state follows action with a lag: the lag that minimizes MAE is 4 frames (133 ms) in all 50 episodes, for every joint. Mean MAE over joints is 2.968 at lag 0 and 0.861 at lag 4, in raw units because the unit is ambiguous.
- `info.json` declares `robot_type` `so100_follower`. The joint names match `so101_6dof` after stripping `.pos`. The report notes the difference and does not call it a bug.
- The dataset has no `observation.ee_quat` column, so the quaternion detectors were not run on it.
- Not validated against the `lerobot` library. All numbers come from this one dataset and one task.

## External runtime status

| Runtime | Status here |
|---|---|
| MuJoCo | Not run. Not installed. Optional extra `mujoco` declared, no code. Planned. |
| Isaac Sim | Not run. No code. Planned. |
| OpenUSD | Not run. Optional extra `usd` declared, no code. Planned. |
| RLDS TFRecord | Not run. No reader. Planned. |

## Layout

```
src/symbiont_data/registry/__init__.py     Embodiment model, fingerprint, built-ins, get()
src/symbiont_data/ingest/synthetic.py      make_episode()
src/symbiont_data/ingest/lerobot_v3.py     write_v3(), read_v3() (LeRobot-v3-style layout)
src/symbiont_data/forensics/quaternion.py  detect_quat_swap(), fix_quat_swap(), slerp_resample()
src/symbiont_data/forensics/checks.py      detect_unit_drift(), detect_timestamp_issues(), count_nonfinite()
src/symbiont_data/forensics/fault_injection.py  inject(), detect_all(), make_corpus(), evaluate()
scripts/smoke.py                           end-to-end check (easy arm gated, hard arm reported)
scripts/run_fault_injection.py             benchmark tables and PNGs
scripts/quat_failure_region.py             quaternion misfire sweep over clean rotation angles
src/symbiont_data/ingest/lerobot_reader.py  read_lerobot_v3() (real LeRobot v3.0 files)
scripts/real_data_report.py                real-data forensics report (exit 0 if data absent)
tests/                                     pytest suite
```
