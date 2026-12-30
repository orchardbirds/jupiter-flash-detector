"""End-to-end tests for SER I/O, planet registration, and bolide flash detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from jupiter_flash.detector import scan_video
from jupiter_flash.ser import SER_HEADER_SIZE, read_ser, read_ser_header, write_ser
from jupiter_flash.synthetic import generate_synthetic_jupiter


def test_ser_roundtrip_16bit_with_timestamps(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 65535, size=(12, 64, 80), dtype=np.uint16).astype(np.float32)
    ser_path = tmp_path / "sample.ser"
    write_ser(ser_path, frames, fps=25.0, pixel_depth=16, observer="TestUser")

    # Verify exact SER v3 byte layout: 178-byte header + pixel data + 8-byte/frame trailer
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


def test_synthetic_jupiter_bolide_recall_and_fp_rejection(tmp_path: Path) -> None:
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_test.ser",
        num_frames=450,
        fps=30.0,
        size=256,
        seed=42,
    )
    video = read_ser(ser_path)
    result = scan_video(video)

    true_events = [e for e in events if e.expected_detected]
    confirmed = result.confirmed_bolides

    # Every injected bolide must be detected with zero false positives confirmed
    assert len(confirmed) == len(true_events), (
        f"Expected {len(true_events)} confirmed bolides, got {len(confirmed)}: "
        f"{[(c.planet_dx, c.planet_dy, c.peak_frame, c.rejection_reasons) for c in result.candidates]}"
    )

    for ev in true_events:
        matched = [
            c
            for c in confirmed
            if np.hypot(c.planet_dx - ev.planet_dx, c.planet_dy - ev.planet_dy) < 4.0
            and abs(c.peak_frame - ev.peak_frame) <= 5
        ]
        assert len(matched) == 1, f"True bolide {ev.name} not accurately matched in {confirmed}"

    # Verify that false-positive traps (cosmic ray / limb scintillation) were seen & rejected
    assert len(result.rejected_candidates) >= 2
