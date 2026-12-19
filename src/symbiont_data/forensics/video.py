"""Video checks for LeRobot v3 datasets: decoded frames vs meta, fps/codec/size vs info.json, drift, frozen frames.

Decoding uses the ffmpeg/ffprobe CLI, so there is no Python video dependency. `-fps_mode passthrough` stops ffmpeg
from duplicating or dropping frames to force a constant rate, which would fake the count and frozen-frame results.
Frozen frames are exact equality of full-resolution luma planes. Lossy video makes this a lower bound.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from symbiont_data.ingest.lerobot_reader import read_lerobot_v3, read_meta


@dataclass(frozen=True)
class StreamInfo:
    codec: str
    width: int
    height: int
    fps: float
    duration: float | None = None


@dataclass(frozen=True)
class EpisodeVideo:
    decoded: int  # frames whose pts fall in the episode window
    length: int  # meta/episodes length
    span_err_s: float  # (to - from) - length / fps
    drift_s: float  # max |pts - from - parquet timestamp| over the frames both sides have (nan if none)
    frozen: float  # share of consecutive equal frames inside the window


def _ffprobe(path, entries: str, fmt: str = "csv=p=0") -> str:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", fmt, str(path)]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def probe(path) -> StreamInfo:
    s = json.loads(_ffprobe(path, "stream=codec_name,width,height,r_frame_rate,duration", "json"))["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    dur = float(s["duration"]) if "duration" in s else None
    return StreamInfo(s["codec_name"], int(s["width"]), int(s["height"]), float(num) / float(den), dur)


def frame_pts(path) -> np.ndarray:
    return np.array([float(x) for x in _ffprobe(path, "frame=pts_time").split()], dtype=float)


def frame_digests(path, width: int, height: int) -> list[str]:
    """blake2b of each decoded luma plane, one per frame, in decode order."""
    n = width * height
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-an", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    out = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        while len(buf := p.stdout.read(n)) == n:
            out.append(hashlib.blake2b(buf, digest_size=16).hexdigest())
    if p.returncode:
        raise RuntimeError(f"ffmpeg failed on {path} (exit {p.returncode})")
    return out


def window_mask(pts, from_ts: float, to_ts: float, fps: float) -> np.ndarray:
    """Frames of [from_ts, to_ts) with a half-frame tolerance at both ends (frame k sits at from + k/fps)."""
    h = 0.5 / fps
    pts = np.asarray(pts, dtype=float)
    return (pts >= from_ts - h) & (pts < to_ts - h)


def frozen_ratio(digests) -> float:
    if len(digests) < 2:
        return 0.0
    return sum(a == b for a, b in zip(digests, digests[1:])) / (len(digests) - 1)


def episode_stats(pts, digests, from_ts, to_ts, length, fps, t_data) -> EpisodeVideo:
    idx = np.flatnonzero(window_mask(pts, from_ts, to_ts, fps))
    k = min(len(idx), len(t_data))
    drift = float(np.max(np.abs(np.asarray(pts)[idx[:k]] - from_ts - np.asarray(t_data)[:k]))) if k else float("nan")
    return EpisodeVideo(
        decoded=len(idx), length=int(length), span_err_s=float((to_ts - from_ts) - length / fps), drift_s=drift,
        frozen=frozen_ratio([digests[i] for i in idx]),
    )


def stream_checks(st: StreamInfo, info_fps, declared: dict | None, shape_hw) -> list[str]:
    """declared = info.json video_info (codec, height, width) or None; shape_hw = (H, W) from the feature shape."""
    issues = []
    if abs(st.fps - float(info_fps)) > 1e-3:
        issues.append(f"fps {st.fps:g} != info fps {float(info_fps):g}")
    if declared:
        if declared.get("codec") and declared["codec"] != st.codec:
            issues.append(f"codec {st.codec} != declared {declared['codec']}")
        h, w = declared["height"], declared["width"]
    else:
        h, w = shape_hw
    if (st.height, st.width) != (h, w):
        issues.append(f"resolution {st.width}x{st.height} != {'declared' if declared else 'shape'} {w}x{h}")
    return issues


def range_issues(ranges, duration, fps) -> int:
    """Episodes whose [from, to) overlaps the previous one or lies outside [0, duration] (half-frame tolerance)."""
    tol = 0.5 / fps
    rs = sorted(ranges)
    bad = 0
    for i, (a, b) in enumerate(rs):
        if a < -tol or (duration is not None and b > duration + tol) or (i and a < rs[i - 1][1] - tol):
            bad += 1
    return bad


def check_videos(root) -> dict[str, dict]:
    """Per video key: stream and episode findings for every file of that key. Decodes each file once."""
    root = Path(root)
    info, meta = read_meta(root)
    eps = read_lerobot_v3(root)  # same episode_index order as meta
    fps = float(info["fps"])
    out = {}
    for key in sorted(k for k, f in info["features"].items() if f["dtype"] == "video"):
        vi = info["features"][key].get("info")
        declared = ({"codec": vi.get("video.codec"), "height": vi["video.height"], "width": vi["video.width"]}
                    if vi else None)
        shape_hw = tuple(info["features"][key]["shape"][:2])
        ch = meta[f"videos/{key}/chunk_index"].to_numpy()
        fi = meta[f"videos/{key}/file_index"].to_numpy()
        fr = meta[f"videos/{key}/from_timestamp"].to_numpy()
        to = meta[f"videos/{key}/to_timestamp"].to_numpy()
        ln = meta["length"].to_numpy()
        stats, issues, first, files = [], [], None, sorted({(int(c), int(f)) for c, f in zip(ch, fi)})
        missing = [root / info["video_path"].format(video_key=key, chunk_index=c, file_index=f) for c, f in files]
        missing = [p for p in missing if not p.is_file()]
        if missing:
            issues += [f"{p.relative_to(root)}: not on disk" for p in missing]
        for c, f in files:
            path = root / info["video_path"].format(video_key=key, chunk_index=c, file_index=f)
            if not path.is_file():
                continue
            st = probe(path)
            first = first or st
            pts, dg = frame_pts(path), frame_digests(path, st.width, st.height)
            if len(pts) != len(dg):
                issues.append(f"{path.name}: {len(pts)} pts vs {len(dg)} decoded frames")
            issues += [f"{path.name}: {m}" for m in stream_checks(st, fps, declared, shape_hw)]
            rows = np.flatnonzero((ch == c) & (fi == f))
            if range_issues([(fr[i], to[i]) for i in rows], st.duration, fps):
                issues.append(f"{path.name}: episode ranges overlap or exceed the stream")
            stats += [episode_stats(pts, dg, fr[i], to[i], ln[i], fps, eps[i]["t"]) for i in rows]
        if not stats:  # nothing on disk: keep the issue list, no numbers
            out[key] = {"declared": declared is not None, "files": len(files), "episodes": 0, "issues": issues}
            continue
        frozen = np.array([s.frozen for s in stats])
        drift = np.array([s.drift_s for s in stats])
        out[key] = {
            "declared": declared is not None, "codec": first.codec, "width": first.width, "height": first.height,
            "stream_fps": first.fps, "files": len(files), "episodes": len(stats),
            "decoded": sum(s.decoded for s in stats), "meta_frames": int(sum(s.length for s in stats)),
            "count_mismatch_eps": sum(s.decoded != s.length for s in stats),
            "max_span_err_s": float(np.max(np.abs([s.span_err_s for s in stats]))),
            "max_drift_s": float(np.nanmax(drift)) if np.isfinite(drift).any() else float("nan"),
            "frozen_median": float(np.median(frozen)), "frozen_max": float(frozen.max()),
            "issues": issues,
        }
    return out
