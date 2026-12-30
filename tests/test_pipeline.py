"""End-to-end tests for SER/AVI I/O, chunked streaming, rolling background, and MLX/CPU backends."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from jupiter_flash.accel import mlx_available, resolve_backend
from jupiter_flash.detector import DetectorConfig, scan_file, scan_video
from jupiter_flash.ser import SER_HEADER_SIZE, read_ser, read_ser_header, write_ser
from jupiter_flash.synthetic import generate_synthetic_jupiter


def _assert_matches_truth(result, events) -> None:
    true_events = [e for e in events if e.expected_detected]
    confirmed = result.confirmed_bolides
    assert len(confirmed) == len(true_events), (
        f"Expected {len(true_events)} confirmed bolides, got {len(confirmed)}: "
        f"{[(c.planet_dx, c.planet_dy, c.peak_frame, c.is_bolide, c.rejection_reasons) for c in result.candidates]}"
    )
    for ev in true_events:
        matched = [
            c
            for c in confirmed
            if np.hypot(c.planet_dx - ev.planet_dx, c.planet_dy - ev.planet_dy) < 4.5
            and abs(c.peak_frame - ev.peak_frame) <= 6
        ]
        assert len(matched) == 1, f"True bolide {ev.name} not accurately matched in {confirmed}"
    assert len(result.rejected_candidates) >= 2


def test_ser_roundtrip_16bit_with_timestamps(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 65535, size=(12, 64, 80), dtype=np.uint16).astype(np.float32)
    ser_path = tmp_path / "sample.ser"
    write_ser(ser_path, frames, fps=25.0, pixel_depth=16, observer="TestUser")

    expected_size = SER_HEADER_SIZE + 12 * 64 * 80 * 2 + 12 * 8
    assert ser_path.stat().st_size == expected_size

    header = read_ser_header(ser_path)
    assert header.width == 80
    assert header.height == 64
    assert header.frame_count == 12
    assert header.pixel_depth == 16
    assert header.observer == "TestUser"

    video = read_ser(ser_path)
    assert np.array_equal(video.frames, frames)
    assert np.isclose(video.fps, 25.0, atol=1e-3)
    assert np.isclose(video.timestamps_sec[-1], 11.0 / 25.0, atol=1e-4)


def test_synthetic_jupiter_ser_bolide_recall_and_fp_rejection(tmp_path: Path) -> None:
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_test.ser",
        num_frames=450,
        fps=30.0,
        size=256,
        seed=42,
    )
    video = read_ser(ser_path)
    result = scan_video(video)
    _assert_matches_truth(result, events)


def test_avi_format_streaming_scan(tmp_path: Path) -> None:
    avi_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_test.avi",
        num_frames=450,
        fps=30.0,
        size=256,
        seed=42,
    )
    result = scan_file(avi_path)
    assert result.num_frames == 450
    _assert_matches_truth(result, events)


def test_chunked_streaming_across_boundaries(tmp_path: Path) -> None:
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_chunked.ser",
        num_frames=450,
        fps=30.0,
        size=256,
        seed=42,
    )
    # Small chunks force both overlap merging and multi-chunk scanning
    cfg = DetectorConfig(chunk_frames=210, overlap_frames=60, background_mode="rolling")
    result = scan_file(ser_path, config=cfg)
    assert result.num_chunks >= 3
    _assert_matches_truth(result, events)


def test_rolling_background_handles_heavy_jupiter_rotation(tmp_path: Path) -> None:
    # Simulate 6 degrees of Jupiter rotation (~10 minutes of real planetary rotation!)
    # compressed into a 20-second (600-frame) clip to stress-test rotation immunity.
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_rotating.ser",
        num_frames=600,
        fps=30.0,
        size=256,
        seed=101,
        rotation_deg_per_min=18.0,
    )
    cfg_rolling = DetectorConfig(background_mode="rolling", rolling_window_sec=4.0, rolling_step_sec=1.0)
    cfg_global = DetectorConfig(background_mode="global")

    res_rolling = scan_file(ser_path, config=cfg_rolling)
    res_global = scan_file(ser_path, config=cfg_global)

    # Rolling background must cleanly suppress rotation and recover exact bolides
    _assert_matches_truth(res_rolling, events)

    # Rolling background residual energy across Jupiter's disk must be strictly lower than global median
    rms_rolling = float(np.sqrt(np.mean(res_rolling.max_minus_median[res_rolling.disk_mask] ** 2)))
    rms_global = float(np.sqrt(np.mean(res_global.max_minus_median[res_global.disk_mask] ** 2)))
    assert rms_rolling < rms_global


def test_backend_resolution_and_optional_mlx_parity(tmp_path: Path) -> None:
    if not mlx_available():
        assert resolve_backend("auto") == "cpu"
        return

    assert resolve_backend("auto") == "mlx"
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_mlx.ser",
        num_frames=450,
        fps=30.0,
        size=256,
        seed=42,
    )
    res_mlx = scan_file(ser_path, config=DetectorConfig(backend="mlx"))
    assert res_mlx.backend_used == "mlx"
    _assert_matches_truth(res_mlx, events)
