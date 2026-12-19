# SymbiontData

A robotics dataset harmonizer that pairs a typed embodiment registry with forensic detectors for silent data bugs (quaternion convention swaps, unit drift, NaN bursts, timestamp dropouts), tested against a seeded fault-injection benchmark.

Status: vertical slice. Ticked checklist items have code and a passing test; unticked items are not built, and each unticked item says why.

## Pipeline

```mermaid
flowchart LR
    REG[Embodiment registry]:::done --> SYN[Synthetic generator]:::done
    SYN --> V3[LeRobot-v3-style writer/reader]:::done
    V3 --> READ[read_v3]:::done
    READ --> DET[Forensic detectors]:::done
    FI[Fault injection]:::done --> DET
    DET --> BENCH[Confusion table + PNG]:::done
    RAW[Raw teleop CSV/JSON/MCAP]:::done --> CANON[Canonical Parquet+JSON]:::planned
    RLDS[RLDS-style npz adapter]:::done --> V3
    CANON --> DET
    DET --> REL[Release gate + Data Card + lineage DAG]:::done
    REL --> DIFF[Dataset diff]:::done
    REL --> SCORE[Quality scorecard]:::planned
    REG --> SIM[URDF/MJCF/USDA parity + FK audit]:::done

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
- `.venv/bin/python -m symbiont_data.forensics.bug_suite` prints the nine-bug precision/recall tables on synthetic episodes and, if downloaded, the real svla episodes.
- `.venv/bin/python scripts/parity_demo.py` audits the placeholder 6-DoF arm across URDF, MJCF and USDA, runs the live MuJoCo cross-check, and plants three divergences (needs `mujoco`, which the `dev` extra installs; `tests/test_parity_demo.py` is skipped without it).
- `.venv/bin/python scripts/release_check.py diff <dataset_a> <dataset_b>` prints the episode, joint-drift and schema diff as JSON.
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
- [x] Built-in `ur5e_6dof` (nominal limits, not datasheet-checked; `tests/test_ur5e.py`)
- [ ] Built-in `companion_head_arm_ext`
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
- [x] `videos/<cam>/chunk-XXX/file-YYY.mp4` read by `forensics/video.py` (ffprobe + ffmpeg CLI; checks only, nothing is written)
- [ ] Canonical Parquet+JSON format (separate from LeRobot layout)
- [x] RLDS-style npz adapter (RLDS/OXE step-schema mirror over an npz layout, not TFRecord; `ingest/rlds.py`, `tests/test_ingest_rlds.py`). Checks is_first/is_last/is_terminal and language_instruction, converts to LeRobot v3 via `write_v3`, and refuses actions that are not the next observation/state. Assumes t = step index / control Hz (RLDS steps carry no timestamps) and that `observation/ee_quat` is already in the embodiment's convention. Real TFRecord reading is NOT built: no tensorflow, and `.tfrecord` files are refused.
- [x] Raw teleop CSV/JSON/MCAP ingester (`ingest/teleop_csv.py`, `tests/test_ingest_teleop.py`). Angle and time units must be declared, never inferred; deg and ms are converted and flagged. Schema problems (missing joint column, non-numeric cell, ragged row, bad unit) raise. NaN, non-increasing time and out-of-limit samples are kept and flagged, not repaired, so forensics still sees them. The gripper is a joint column converted with `angle_unit`; percent or mm gripper logs are not converted. Teleop episodes carry no `ee_quat`, so they cannot yet be written to LeRobot v3. MCAP needs the `teleop` extra (`mcap`) and reads JSON payloads only. Asynchronous multi-rate alignment is not built.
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
- [x] Nine-bug suite (`forensics/bug_suite.py`): adds duplicate timestamps, frozen frames, gripper polarity flip, action-state lag shift and constant offset. Precision/recall on synthetic and real episodes (`tests/test_bug_suite.py`)
- [ ] Antipodal sign-flip detection (SLERP handles it, no detector)
- [ ] Non-unit quaternion flagging (deviation is computed in the verdict, not flagged)
- [ ] Frame and gimbal-lock audit
- [ ] Unit drift for mm/m and s/ms/ns
- [ ] Timestamp skew and jitter
- [ ] Deterministic resampler for non-quaternion signals
- [ ] 12-bug benchmark with repair RMSE (9 of 12 bug types exist; no repair RMSE)
- [ ] Quaternion misfire fix for rotations past 90 deg (needs an FK or range prior, not a threshold change)

**Release**
- [ ] Quality scorecard: not built. The gate has no scorecard and no WARN tier, only PASS or BLOCK.
- [ ] Snapshot validator with PASS/WARN/BLOCK JSON and exit code: not built. `release_check.py` prints text `BLOCK:` lines, `PASS` or `FAIL`, and exits 1 on any issue; there is no WARN tier and no JSON output.
- [x] SHA-256 manifest with lineage record (`release/manifest.py`, `tests/test_release_manifest.py`)
- [x] Release gate: manifest match, forensics non-finite/timestamp check, card fields, lineage DAG and lineage hash; exit 1 on any issue (`release/gate.py`, `scripts/release_check.py`, `tests/test_release_gate.py`)
- [x] Lineage DAG: source nodes, transform chain, seed, repair actions, git SHA, graphlib cycle check, record hash (`release/lineage.py`, `tests/test_release_lineage.py`). Steps are passed through the Python API (`build_release(..., steps=, seed=, repairs=)`), not the CLI.
- [x] Data Card from `info.json` and the forensics summary (`release/datacard.py`)
- [x] Dataset diff: episodes added, removed, changed by index and content hash; KS statistic and Wasserstein distance per joint on `observation.state`; schema diff of features and fps (`release/diff.py`, `tests/test_release_diff.py`)

**Sim parity**
- [x] `RobotModelIR` dataclasses: links with mass, COM and 3x3 inertia; revolute, prismatic and fixed joints with origin, axis and limits (`sim_parity/ir.py`)
- [x] URDF reader and writer (`sim_parity/urdf.py`); MJCF reader and writer with `angle="radian"`, wxyz quaternions and `fullinertia` (`sim_parity/mjcf.py`; the reader raises on a nonzero joint `pos`, a joint on the root body, or `limited="false"` with a range, rather than dropping them); USDA emitter and parser for the UsdPhysics subset it writes (`sim_parity/usda.py`). Tests: `tests/test_sim_urdf.py`, `tests/test_sim_mjcf.py`, `tests/test_sim_usda.py`
- [x] Inertia validity: symmetric, PSD eigenvalues, triangle inequality on principal moments, plus principal-moment deltas (`sim_parity/audit.py`)
- [x] FK parity over random joint configurations with an own numpy FK, in mm and degrees; each divergence is pinned to the exact link or joint name (`tests/test_sim_audit.py`)
- [x] Live MuJoCo FK and inertia cross-check (`sim_parity/mujoco_check.py`, extra `mujoco`); runs here against mujoco 4.2.0 and is not skipped
- [ ] Real `pxr` / `usd-core` USD: not used. The own parser handles only the subset it emits (shortcut noted in code).
- [ ] Format-specific fields: effort and velocity limits are not in MJCF or the USDA subset, and MJCF drops fixed-joint names. The audit compares a field only when both sides carry it, so these are not checked.
- [ ] Real robot assets: the fixture is a placeholder arm with placeholder geometry, not a calibrated or vendor model.

## Design notes

**Quaternion detection.** The original plan was to choose the component order by geodesic step-size smoothness. That cannot work: permuting components is an isometry of S^3, so every consecutive geodesic angle is identical under both readings. The detector instead checks scalar dominance: the true scalar part is the largest-magnitude component when the rotation is within about 90 degrees of identity. This is a documented shortcut. If the two hypotheses' scalar-dominance fractions differ by less than 0.1 (`UNDECIDABLE_GAP`), the verdict is `undecidable` and no guess is made. The verdict does not fix the misfire. Clean wxyz streams past about 90 degrees are still reported as `swapped`, as the measurement below shows. `sim_parity/fk.py` now provides forward kinematics, but no detector uses it yet, so the misfire is unchanged.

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
Fresh `git clone` (no `data/`, no `mcap`), `.venv/bin/python -m pytest -q`: 180 passed, 12 skipped (10 need real data under `data/`; 2 need `mcap`, which only the `teleop` extra installs; both counts from `pytest -q -rs` in a fresh clone on this machine):

$ .venv/bin/python -m pytest -q
180 passed, 12 skipped in 22.12s

With the author's local `data/` (only `svla_so101_pickplace`, no videos): 187 passed, 5 skipped in 30.07s.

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

Figures: the nine-bug suite below is the one resume-relevant overall F1. Its synthetic OVERALL F1 is 0.949 (circular for the joint-level bugs). Its real-data OVERALL F1 is 0.606 on the same 50 svla episodes used to set thresholds.

Smoke wall time, three runs with `/usr/bin/time -p` after the parity and lineage work: 1.29 s, 1.27 s, 1.30 s real (earlier smoke runs measured about 0.65 s on the same machine, before the sim_parity and lineage commits; that earlier figure is not re-measured here).

Sim parity demo, `.venv/bin/python scripts/parity_demo.py` (exit 0; placeholder arm, seed 0, 1000 random configurations per pair for the FK audit; the MuJoCo line is the live cross-check, mujoco 4.2.0):

```
fixture: placeholder_arm6 (placeholder geometry), 8 links, 7 joints
URDF vs MJCF: pass=True offenders=[]
  mass delta 0 kg; FK over 1000 samples: max pos 2.29e-13 mm, max rot 2.45e-14 deg, unexplained []
  MuJoCo 4.2.0 FK vs own FK (a/b): max pos 4.87e-16 m / 5.69e-16 m, max rot 4.41e-14 / 4.86e-14 deg, inertia err 2.26e-17 / 2.26e-17
URDF vs USDA: pass=True offenders=[]
  mass delta 0 kg; FK over 1000 samples: max pos 2.29e-13 mm, max rot 2.45e-14 deg, unexplained []
MJCF vs USDA: pass=True offenders=[]
  mass delta 0 kg; FK over 1000 samples: max pos 0 mm, max rot 0 deg, unexplained []
planted: URDF joint_3 axis sign flipped: pass=False offenders=['joint:joint_3']
  mass delta 0 kg; FK over 1000 samples: max pos 908 mm, max rot 180 deg, unexplained []
planted: MJCF link_2 mass 1.2 -> 1.3: pass=False offenders=['link:link_2']
  mass delta 0.1 kg; FK over 1000 samples: max pos 2.29e-13 mm, max rot 2.45e-14 deg, unexplained []
planted: MJCF link_4 ixx +0.001: pass=False offenders=['link:link_4']
  mass delta 0 kg; FK over 1000 samples: max pos 2.29e-13 mm, max rot 2.45e-14 deg, unexplained []
parity demo PASS
```

The placeholder arm is the only model: these numbers show that the three writers and readers agree with each other and with MuJoCo on it. They say nothing about a real robot's assets. The FK errors near 1e-13 are float round-off; the MJCF vs USDA pair reads exactly 0 (the cause was not investigated). Planted divergences are pinned to the named joint or link, and the joint_3 flip moves every downstream link (908 mm) without any other offender named.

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

### Nine-bug suite

Command: `.venv/bin/python -m symbiont_data.forensics.bug_suite` (seeded, 6.0 s wall in one run). The synthetic table is circular for the joint-level bugs: the injectors and detectors share the same assumptions. The real table is the honest one, but its thresholds were picked on the same 50 episodes (`OFFSET_THR` 0.1 sits above the clean maximum 0.084), so it is a calibration check, not a held-out score.

```
SYNTHETIC (100 episodes, round-robin so101_6dof/franka_panda_7dof/ur5e_6dof, rotations to 180 deg; circular for joint-level bugs; lag_ref=1)
bug                   TP   FP   FN   TN    prec  recall      F1     FPR
quat_swap             35   16   65  818   0.686   0.350   0.464   0.019
deg_rad              100    0    0  834   1.000   1.000   1.000   0.000
nan_burst            100    0    0  834   1.000   1.000   1.000   0.000
timestamp_dropout    100    0    0  834   1.000   1.000   1.000   0.000
duplicate_timestamp  100    0    0  834   1.000   1.000   1.000   0.000
frozen_frames        100    0    0  834   1.000   1.000   1.000   0.000
gripper_flip          34    0    0  900   1.000   1.000   1.000   0.000
lag_shift            100    0    0  834   1.000   1.000   1.000   0.000
offset_drift          98    0    2  834   1.000   0.980   0.990   0.000
OVERALL              767   16   67 7556   0.980   0.920   0.949   0.002
REAL svla_so101_pickplace (50 episodes; no ee_quat so quat_swap not applicable; rad limits from registry; lag_ref=4)
bug                   TP   FP   FN   TN    prec  recall      F1     FPR
deg_rad               50  400    0    0   0.111   1.000   0.200   1.000
nan_burst             50    0    0  400   1.000   1.000   1.000   0.000
timestamp_dropout     50    0    0  400   1.000   1.000   1.000   0.000
duplicate_timestamp   50    0    0  400   1.000   1.000   1.000   0.000
frozen_frames          1    2   49  398   0.333   0.020   0.038   0.005
gripper_flip          48    0    2  400   1.000   0.960   0.980   0.000
lag_shift             50    0    0  400   1.000   1.000   1.000   0.000
offset_drift          50    0    0  400   1.000   1.000   1.000   0.000
OVERALL              349  402   51 2798   0.465   0.873   0.606   0.126
```

Reading:

- Synthetic quat_swap recall is 0.350 over random permutations, close to the smoke hard arm's 0.300. Verdicts were not split out for these cases. The classic single reorder is tested separately (`test_classic_quat_swap_is_flagged`).
- Real frozen-frames recall is 0.020, the weakest detector. Clean real episodes hold identical state for up to 73 rows (still periods). A rule that accepts a command moving on any one joint flags all 50 clean episodes and all 50 injected ones. The strict all-joint rule gives 0 false positives on the 50 clean episodes (2 on other injected cases) but misses 49 of 50 injected freezes.
- Real deg_rad FP is 400 of 400 negatives: every clean episode and every other injected case is flagged. The svla joint ratio on clean data is 51.1, so the unit check reads the normalised ±100 range as degrees-vs-radians drift. Radian limits against non-radian data is a unit mismatch the detector does not resolve.
- Real gripper_flip misses 2 of 50 (the idle-gripper rule abstains on episodes whose gripper barely moves).
- Offset drift is judged on the five arm joints only. A gripper offset is a miss by design: when the gripper was judged too, a mirrored gripper (flip) shifted the residual and produced 48 of 50 cross-flags on real data.
- quat_swap is not applicable to real svla (no `ee_quat`), so it is excluded from the real table.


## Real data

Five LeRobot v3.0 datasets were used, all from the Hugging Face Hub under `lerobot/`: `svla_so101_pickplace`, `pusht`, `aloha_sim_insertion_human`, `koch_pick_place_1_lego`, `xarm_lift_medium`. Data is not committed (`/data/` is gitignored). The licences were not re-checked on the Hub pages.

Download (the whole dataset, including `videos/`, which the video checks need; no `--include` filter):

```bash
hf download lerobot/svla_so101_pickplace --repo-type dataset --local-dir data/svla_so101_pickplace
```

Tests and `scripts/multi_dataset_report.py` read `data/<name>` in the repo (`tests/test_real_datasets.py` also honours `SYMBIONT_DATASETS`). A copy without `videos/` makes `test_svla_videos_match_meta` skip.

Single dataset: `.venv/bin/python scripts/real_data_report.py <dataset root>`. Output for `svla_so101_pickplace`, copied from the run:

```
dataset: svla_so101_pickplace  codebase_version=v3.0  robot_type=so100_follower  fps=30
episodes=50 frames=11939 tasks=1 dof=6 ee_quat=absent
check                       result
joint names                 match so101_6dof
non-finite values           0 (state, action, timestamp)
unit vs rad limits          ratio 51.12 (threshold 1.5) -> flagged=True -> rad expectation violated
unit vs deg limits          ratio 0.89 -> flagged=False -> degree expectation not violated
unit verdict                ambiguous: degrees vs normalized range (+-100)
frames at exactly +-100     shoulder_lift action=12 state=0, elbow_flex action=58 state=0
timestamp non-monotonic     0
timestamp duplicates        0
timestamp dropped frames    0 (episodes flagged: 0)
dt vs 1/fps                 median dt 0.033333s (1/fps=0.033333), max |dt-1/fps| 5.09e-07s
action vs state lag         best k=4 frames (133 ms), MAE lag0=2.968, best=0.861 (raw units, max_lag used 15)
  per-episode median k      4 frames
frames per episode          min 183 / median 230 / max 306
duration s per episode      min 6.10 / median 7.68 / max 10.20 (frames / fps)
video observation.images.side (1 file(s))
  codec / size / fps        av1 640x480 30 fps (declared)
  frames                    decoded 11939 vs meta 11939, episodes with count mismatch 0
  drift / span / frozen     max drift 0.001 ms, max span err 2.66e-14 s, frozen median 0.076 max 0.136 (exact-equality lower bound)
video observation.images.up (1 file(s))
  codec / size / fps        av1 640x480 30 fps (declared)
  frames                    decoded 11939 vs meta 11939, episodes with count mismatch 0
  drift / span / frozen     max drift 0.001 ms, max span err 2.66e-14 s, frozen median 0.000 max 0.000 (exact-equality lower bound)
```

All five, one table: `.venv/bin/python scripts/multi_dataset_report.py <dir>` where `<dir>` holds all five dataset folders (default `data/` in the repo, which holds only `svla_so101_pickplace` here). The table below was pasted from a run over a `datasets/` folder outside the repo, before the `data/` unification:

| dataset | robot_type | dof | fps | episodes | frames | non-finite | timestamp issues | action-state best k | action semantics | video streams (codec) | video count-mismatch eps | max drift ms | frozen max; video issues |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aloha_sim_insertion_human | aloha | 14 | 50 | 50 | 25000 | 0 | 0 (flagged eps 0) | 3 (60 ms) | ranges overlap | 1 (av1) | 0 | 0.000 | 0.222; issues 0 |
| koch_pick_place_1_lego | unknown | 6 | 30 | 102 | 39693 | 0 | 0 (flagged eps 0) | 3 (100 ms) | ranges overlap | 2 (av1) | 0 | 0.001 | 0.066; issues 0 |
| pusht | unknown | 2 | 10 | 206 | 25650 | 0 | 0 (flagged eps 0) | 2 (200 ms) | ranges overlap | 1 (av1) | 0 | 0.001 | 0.132; issues 0 |
| svla_so101_pickplace | so100_follower | 6 | 30 | 50 | 11939 | 0 | 0 (flagged eps 0) | 4 (133 ms) | ranges overlap | 2 (av1) | 0 | 0.001 | 0.136; issues 0 |
| xarm_lift_medium | unknown | 4 | 15 | 800 | 20000 | 0 | 0 (flagged eps 0) | 1 (67 ms) | unconfirmed (ranges disjoint) | 1 (av1) | 0 | 0.033 | 0.042; issues 0 |

How to read it:

- `max drift ms` is the largest |pts - (from_timestamp + t)| over all episodes of a video file, measured on decoded frame times. The `frozen` column is the share of consecutive decoded frames whose gray Y plane is byte-identical after decoding. Lossy AV1 rarely gives exact repeats, so this is a lower bound on frozen frames, not a count of them.
- `action semantics` is computed: `ranges overlap` when each joint's action and state ranges intersect, `unconfirmed (ranges disjoint)` otherwise. For `xarm_lift_medium` the ranges are disjoint, so its lag figure is not interpreted.
- `action-state best k` is the lag in frames that minimises mean absolute error between action and later state, capped at 15 frames or the shortest episode minus one. It is a relative lag estimate, not a latency measurement.
- Units: no dataset's `info.json` declares a joint unit. The SVLA unit check is ambiguous (degrees or a normalised ±100 range), and the other four have no registry embodiment, so their unit verdict is `unconfirmed`.
- Video: codec, size and fps are checked against `info.json` only where `video_info` is declared (only `svla_so101_pickplace` declares it, so the other datasets print `not declared`). Resolution for the others comes from the feature shape.

Honest limits:

- Video frame counts and timestamps were checked against metadata; pixel content was not compared with any reference, so a visually wrong but well-timed video would pass.
- Frozen-frame detection is exact byte equality on decoded frames; it does not detect near-duplicates.
- The lag figure assumes action leads state. It has not been checked against a hardware latency measurement.
- Not validated against the `lerobot` library. Each number comes from the one run above on these five datasets.

## Release gate

`scripts/release_check.py build` writes `manifest.json` (SHA-256 of every file under the dataset root, `.cache/` and `__pycache__/` excluded, plus lineage: source dataset, revision, tool version, git HEAD, parent manifest hash) and `DATACARD.md`. `check` prints one `BLOCK:` line per issue and exits 1 when the files differ from the manifest, the manifest or card was edited, a card field is missing, or the forensics find non-finite values or timestamp issues. The gate does not run the video checks.

Run on `data/svla_so101_pickplace` (gitignored), output copied from the run:

```
$ .venv/bin/python scripts/release_check.py build data/svla_so101_pickplace data/release/svla_so101_pickplace lerobot/svla_so101_pickplace f641879e22172be7e8161d5e6c1503c2d2feb657
built: files=5 manifest_sha256=596056351569203e1c24e0fdce979f63a07b8727810ea2ea9c411e6e7c326c76
$ .venv/bin/python scripts/release_check.py check data/svla_so101_pickplace data/release/svla_so101_pickplace
PASS
```

Tamper test: one bit flipped in `data/chunk-000/file-000.parquet` (in a scratch copy, middle byte):

```
$ .venv/bin/python scripts/release_check.py check <copy> data/release/svla_so101_pickplace
BLOCK: changed: data/chunk-000/file-000.parquet
FAIL: 1 issue(s)
```

The lineage record carries the DAG and a `lineage_sha256`. `manifest_sha256` covers the file table and `lineage_sha256`, so editing the lineage and recomputing its own hash fails the self-hash check. The gate also requires the DAG source node to match `source_dataset`/`source_revision`. The bundle above was rebuilt after these changes (new manifest hash, same files, same PASS).

Limits: this detects accidental or unnoticed change, not tampering by someone who can rewrite the release directory (no signature). The revision is passed in by hand; the revision above is line 1 of the HF cache `*.metadata` files of the downloaded copy. `git_sha` is HEAD only, not a dirty-tree check. The lineage DAG records steps passed through the Python API; the CLI `build` writes a single source node. Tests: `.venv/bin/python -m pytest tests/test_release_manifest.py tests/test_release_gate.py tests/test_release_lineage.py tests/test_release_diff.py tests/test_release_real.py` (real-data test skips when the data is absent).

Dataset diff: `.venv/bin/python scripts/release_check.py diff <a> <b>` prints JSON. Episodes are matched by position, not identity: removing episode 0 marks every later episode as changed. An episode hash covers `t`, `q`, `action`, `ee_quat` and `task`. Joint drift uses `ks_2samp` and `wasserstein_distance` on pooled `observation.state` columns; KS p-values are not reported because frames are autocorrelated, not independent samples. Two datasets with different joint counts raise `ValueError` instead of comparing joints by position.

## External runtime status

| Runtime | Status here |
|---|---|
| MuJoCo | Run here, mujoco 4.2.0 in `.venv`. Live FK and inertia cross-check in `sim_parity/mujoco_check.py`; `tests/test_sim_audit.py` runs it (not skipped). Extra `mujoco` in `pyproject.toml`. |
| Isaac Sim | Not run. No code. Planned. |
| OpenUSD | Not run. No `pxr` or `usd-core`. Own UsdPhysics subset parser and emitter in `sim_parity/usda.py`; the `usd` extra is declared but unused. |
| RLDS TFRecord | Not run. No reader; RLDS-style npz adapter only (`ingest/rlds.py`). |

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
scripts/multi_dataset_report.py            markdown table over every dataset under data/
src/symbiont_data/forensics/bug_suite.py    nine-bug injectors, detectors, evaluate(); python -m entry point
src/symbiont_data/forensics/video.py       check_videos(): ffprobe/ffmpeg frame counts, timestamps, frozen frames
src/symbiont_data/forensics/dataset_report.py  summarize(): all numbers for one dataset
src/symbiont_data/release/lineage.py       build_dag(), validate_dag() (graphlib cycle check), lineage_hash()
src/symbiont_data/release/diff.py          diff_datasets(): episode, joint-drift and schema diff
src/symbiont_data/sim_parity/ir.py         RobotModelIR, Link, Joint dataclasses
src/symbiont_data/sim_parity/fk.py         own numpy forward kinematics over the joint tree
src/symbiont_data/sim_parity/urdf.py       read_urdf(), write_urdf()
src/symbiont_data/sim_parity/mjcf.py       read_mjcf(), write_mjcf()
src/symbiont_data/sim_parity/usda.py       write_usda(), read_usda() (UsdPhysics subset, no pxr)
src/symbiont_data/sim_parity/audit.py      audit_parity(), inertia_problems()
src/symbiont_data/sim_parity/mujoco_check.py  mujoco_check(): live MuJoCo FK and inertia cross-check
scripts/parity_demo.py                     cross-format audit, live MuJoCo, three planted divergences
tests/                                     pytest suite (tests/sim_parity_fixture.py holds the placeholder arm)
```
