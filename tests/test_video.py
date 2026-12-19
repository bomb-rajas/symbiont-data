import shutil
import subprocess

import numpy as np
import pytest

from symbiont_data.forensics import video as V

needs_ff = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="no ffmpeg/ffprobe")


def test_window_mask_half_frame_tolerance():
    # fps 10, episode [0.5, 1.0): owns pts in [0.45, 0.95); 0.4999999 (float noise) belongs, 0.44 does not
    pts = np.array([0.44, 0.4999999, 0.6, 0.9, 1.0])
    assert V.window_mask(pts, 0.5, 1.0, 10).tolist() == [False, True, True, True, False]


def test_frozen_ratio_counts_consecutive_equal_digests():
    assert V.frozen_ratio(["a", "a", "b", "b", "b", "c"]) == pytest.approx(3 / 5)
    assert V.frozen_ratio(["a"]) == 0.0


def test_episode_stats_clean_episode():
    fps, n = 10, 5
    pts = np.arange(n) / fps
    t = np.arange(n) / fps
    s = V.episode_stats(pts, [str(i) for i in range(n)], 0.0, n / fps, n, fps, t)
    assert (s.decoded, s.length) == (n, n)
    assert s.span_err_s == pytest.approx(0.0, abs=1e-9)
    assert s.drift_s == pytest.approx(0.0, abs=1e-9)
    assert s.frozen == 0.0


def test_episode_stats_detects_drift_frozen_and_count():
    fps, n = 10, 5
    s = V.episode_stats(np.arange(n) / fps + 0.02, ["a", "a", "b", "c", "d"], 0.0, n / fps, n, fps, np.arange(n) / fps)
    assert s.drift_s == pytest.approx(0.02, abs=1e-9)
    assert s.frozen == pytest.approx(1 / 4)
    s2 = V.episode_stats(np.arange(n - 1) / fps, ["a"] * (n - 1), 0.0, n / fps, n, fps, np.arange(n) / fps)
    assert s2.decoded - s2.length == -1


def test_stream_checks_flags_fps_codec_and_size():
    st = V.StreamInfo(codec="av1", width=640, height=480, fps=30.0)
    assert V.stream_checks(st, 30, {"codec": "av1", "height": 480, "width": 640}, (480, 640)) == []
    issues = V.stream_checks(st, 15, {"codec": "h264", "height": 480, "width": 640}, (480, 640))
    assert any("fps" in i for i in issues) and any("codec" in i for i in issues)
    issues = V.stream_checks(V.StreamInfo("av1", 320, 240, 30.0), 30, None, (480, 640))
    assert any("resolution" in i for i in issues)
    assert not any("codec" in i for i in V.stream_checks(st, 30, None, (480, 640)))


def test_range_issues_counts_overlap_and_overrun():
    ok = [(0.0, 1.0), (1.0, 2.0)]
    assert V.range_issues(ok, duration=2.0, fps=10) == 0
    assert V.range_issues([(0.0, 1.5), (1.0, 2.0)], duration=2.0, fps=10) == 1  # overlap
    assert V.range_issues([(0.0, 2.5)], duration=2.0, fps=10) == 1  # past the stream end


@needs_ff
def test_probe_and_decode_on_lossless_fixture(tmp_path):
    # 8 gray 16x16 frames at 10 fps; frames 3,4,5 are identical, so 2 of 7 consecutive pairs are equal
    frames = [np.full((16, 16), 10 * i, np.uint8) for i in range(8)]
    for k in (4, 5):
        frames[k] = frames[3].copy()
    raw = b"".join(f.tobytes() for f in frames)
    path = tmp_path / "fx.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "16x16", "-r", "10", "-i", "-",
         "-c:v", "ffv1", str(path)], input=raw, check=True)
    st = V.probe(path)
    assert (st.codec, st.width, st.height) == ("ffv1", 16, 16) and st.fps == pytest.approx(10.0)
    pts = V.frame_pts(path)
    assert len(pts) == 8 and pts[1] == pytest.approx(0.1)
    digests = V.frame_digests(path, 16, 16)
    assert len(digests) == 8
    assert V.frozen_ratio(digests) == pytest.approx(2 / 7)


@needs_ff
def test_check_videos_end_to_end_on_tiny_dataset(tmp_path):
    import json

    import pandas as pd

    from symbiont_data.ingest.lerobot_v3 import write_v3
    from symbiont_data.ingest.synthetic import make_episode
    from symbiont_data.registry import get

    emb = get("so101_6dof")
    root = tmp_path / "ds"
    write_v3(root, [make_episode(emb, 30, seed=s) for s in range(2)], emb)
    info = json.loads((root / "meta/info.json").read_text())
    fps = info["fps"]
    # 60 distinct lossless frames; frame 31 repeats frame 30, so episode 1 has one equal pair in 29
    frames = [np.full((16, 16), (10 * i) % 256, np.uint8) for i in range(60)]
    frames[31] = frames[30].copy()
    vid = root / "videos/observation.images.cam/chunk-000/file-000.mp4"
    vid.parent.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "16x16", "-r", str(fps), "-i", "-",
                    "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(vid)], input=b"".join(f.tobytes() for f in frames),
                   check=True)
    info["features"]["observation.images.cam"] = {"dtype": "video", "shape": [16, 16, 3], "names": None,
                                                  "info": {"video.codec": "h264", "video.height": 16, "video.width": 16}}
    info["video_path"] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    (root / "meta/info.json").write_text(json.dumps(info))
    p = root / "meta/episodes/chunk-000/file-000.parquet"
    m = pd.read_parquet(p)
    m["videos/observation.images.cam/chunk_index"] = 0
    m["videos/observation.images.cam/file_index"] = 0
    m["videos/observation.images.cam/from_timestamp"] = [0.0, 30 / fps]
    m["videos/observation.images.cam/to_timestamp"] = [30 / fps, 60 / fps]
    m.to_parquet(p)

    s = V.check_videos(root)["observation.images.cam"]
    assert s["episodes"] == 2 and s["decoded"] == 60 and s["count_mismatch_eps"] == 0
    assert s["issues"] == []
    # per-episode frozen values are [0, 1/29]: max 1/29, median of two values 1/58
    assert s["frozen_max"] == pytest.approx(1 / 29) and s["frozen_median"] == pytest.approx(1 / 58)
    assert s["max_drift_s"] < 1e-6
