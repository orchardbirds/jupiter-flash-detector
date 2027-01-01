"""End-to-end tests for SER/AVI/Bayer I/O, quality gate, motion filter, batch scanning, and MLX/CPU."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from jupiter_flash.accel import mlx_available, resolve_backend
from jupiter_flash.batch import scan_directory
from jupiter_flash.calibration import run_injection_recovery_calibration
from jupiter_flash.chromatic import estimate_blackbody_temp_k
from jupiter_flash.detector import DetectorConfig, scan_file, scan_video
from jupiter_flash.physics import estimate_bolide_physics, pixel_to_jupiter_latlon
from jupiter_flash.ser import COLOR_BAYER_RGGB, SER_HEADER_SIZE, read_ser, read_ser_header, write_ser
from jupiter_flash.synthetic import generate_synthetic_jupiter
from jupiter_flash.ui import create_ui_server


def _assert_matches_truth(result, events) -> None:
    true_events = [e for e in events if e.expected_detected]
    confirmed = result.confirmed_bolides
    assert len(confirmed) == len(true_events), (
        f"Expected {len(true_events)} confirmed bolides, got {len(confirmed)}: "
        f"{[(c.planet_dx, c.planet_dy, c.peak_frame, c.is_bolide, c.centroid_drift_px, c.rejection_reasons) for c in result.candidates]}"
    )
    for ev in true_events:
        matched = [
            c
            for c in confirmed
            if np.hypot(c.planet_dx - ev.planet_dx, c.planet_dy - ev.planet_dy) < 4.5
            and abs(c.peak_frame - ev.peak_frame) <= 6
        ]
        assert len(matched) == 1, f"True bolide {ev.name} not accurately matched in {confirmed}"
    if any(not e.expected_detected for e in events):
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
    assert video.start_time_utc is not None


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


def test_bayer_rggb_color_camera_demosaicing_and_scan(tmp_path: Path) -> None:
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_bayer_rggb.ser",
        num_frames=450,
        fps=30.0,
        size=256,
        seed=42,
        bayer_rggb=True,
    )
    header = read_ser_header(ser_path)
    assert header.color_id == COLOR_BAYER_RGGB
    result = scan_file(ser_path)
    _assert_matches_truth(result, events)


def test_quality_gate_drops_clouds_and_seeing_blowouts(tmp_path: Path) -> None:
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_clouds.ser",
        num_frames=450,
        fps=30.0,
        size=256,
        seed=42,
        inject_cloud_dropout=True,
    )
    result = scan_file(ser_path)
    # 15 cloud blackout frames + 10 severe seeing blowout frames should be dropped cleanly
    assert result.frames_dropped_quality >= 20
    assert result.frames_analyzed == result.num_frames - result.frames_dropped_quality
    _assert_matches_truth(result, events)


def test_moving_satellite_transit_rejected(tmp_path: Path) -> None:
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_satellite.ser",
        num_frames=450,
        fps=30.0,
        size=256,
        seed=42,
        inject_satellite_transit=True,
    )
    result = scan_file(ser_path)
    _assert_matches_truth(result, events)
    # Confirm at least one candidate near the satellite track was explicitly rejected
    sat = [e for e in events if e.kind == "satellite_transit"][0]
    sat_rejected = [
        c
        for c in result.rejected_candidates
        if abs(c.peak_frame - sat.peak_frame) <= 12
        and np.hypot(c.planet_dx - sat.planet_dx, c.planet_dy - sat.planet_dy) < 15.0
    ]
    assert len(sat_rejected) >= 1


def test_alt_az_field_rotation_handled(tmp_path: Path) -> None:
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_field_rot.ser",
        num_frames=450,
        fps=30.0,
        size=256,
        seed=42,
        field_rotation_deg=4.0,
    )
    result = scan_file(ser_path)
    _assert_matches_truth(result, events)


def test_chunked_streaming_across_boundaries(tmp_path: Path) -> None:
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_chunked.ser",
        num_frames=450,
        fps=30.0,
        size=256,
        seed=42,
    )
    cfg = DetectorConfig(chunk_frames=210, overlap_frames=60, background_mode="rolling")
    result = scan_file(ser_path, config=cfg)
    assert result.num_chunks >= 3
    _assert_matches_truth(result, events)


def test_rolling_background_handles_heavy_jupiter_rotation(tmp_path: Path) -> None:
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_rotating.ser",
        num_frames=600,
        fps=30.0,
        size=256,
        seed=101,
        rotation_deg_per_min=18.0,
    )
    cfg_rolling = DetectorConfig(
        background_mode="rolling", rolling_window_sec=4.0, rolling_step_sec=1.0
    )
    cfg_global = DetectorConfig(background_mode="global")

    res_rolling = scan_file(ser_path, config=cfg_rolling)
    res_global = scan_file(ser_path, config=cfg_global)

    _assert_matches_truth(res_rolling, events)
    rms_rolling = float(np.sqrt(np.mean(res_rolling.max_minus_median[res_rolling.disk_mask] ** 2)))
    rms_global = float(np.sqrt(np.mean(res_global.max_minus_median[res_global.disk_mask] ** 2)))
    assert rms_rolling < rms_global


def test_batch_scan_dir_blink_gifs_pvol_logs_and_resume(tmp_path: Path) -> None:
    night_dir = tmp_path / "night_captures"
    out_dir = tmp_path / "night_results"
    t0 = datetime(2027, 1, 1, 3, 15, 0, tzinfo=timezone.utc)

    # Video 1: 2 bolides present
    generate_synthetic_jupiter(
        night_dir / "01_jupiter_impact.ser",
        num_frames=450,
        fps=30.0,
        size=256,
        seed=42,
        start_time_utc=t0,
        save_manifest=False,
    )
    # Video 2: Null-detection capture (0 bolides, still counts toward monitored time!)
    generate_synthetic_jupiter(
        night_dir / "02_jupiter_clear.ser",
        num_frames=300,
        fps=30.0,
        size=256,
        seed=99,
        inject_bolides=False,
        start_time_utc=t0 + timedelta(minutes=2),
        save_manifest=False,
    )

    summary = scan_directory(night_dir, out_dir)
    assert summary.files_total == 2
    assert summary.files_scanned_now == 2
    assert summary.files_resumed == 0
    assert summary.total_confirmed_bolides == 2
    assert summary.total_monitored_sec >= 24.0  # 15s + 10s monitored

    # Verify PVOL CSV & TXT logs and HTML report exist and contain expected rows
    csv_path = Path(summary.pvol_csv_path)
    txt_path = Path(summary.pvol_txt_path)
    html_path = Path(summary.html_report_path)
    assert csv_path.exists()
    assert txt_path.exists()
    assert html_path.exists()

    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert int(rows[0]["confirmed_bolides"]) == 2
    assert int(rows[1]["confirmed_bolides"]) == 0
    assert rows[0]["utc_start"].startswith("2027-01-01T03:15:00")

    html_text = html_path.read_text(encoding="utf-8")
    assert "01_jupiter_impact.ser" in html_text
    assert "02_jupiter_clear.ser" in html_text

    # Verify animated blink GIFs were created and are valid multi-frame GIFs
    hit_entry = summary.entries[0]
    assert len(hit_entry.blink_gifs_rel) == 2
    for gif_rel in hit_entry.blink_gifs_rel.values():
        gif_abs = out_dir / gif_rel
        assert gif_abs.exists()
        with Image.open(gif_abs) as im:
            assert im.format == "GIF"
            assert getattr(im, "n_frames", 1) >= 15

    # Verify instant resume skips unchanged files
    resumed = scan_directory(night_dir, out_dir, resume=True)
    assert resumed.files_total == 2
    assert resumed.files_scanned_now == 0
    assert resumed.files_resumed == 2


def test_bolide_physics_energy_diameter_and_latlon() -> None:
    # Center of Jupiter -> (0 deg lat, 0 deg CM offset)
    lat0, lon0 = pixel_to_jupiter_latlon(0.0, 0.0, r_eq=72.0, r_pol=67.33)
    assert lat0 == 0.0 and lon0 == 0.0

    # Southern hemisphere east of CM
    lat_s, lon_e = pixel_to_jupiter_latlon(36.0, -33.66, r_eq=72.0, r_pol=67.33)
    assert lat_s is not None and -40.0 < lat_s < -25.0
    assert lon_e is not None and 25.0 < lon_e < 45.0

    # Typical June 2010-like amateur bolide: peak ~4e-4 of Jupiter disk (~m_V ~ +5.8), ~0.5s effective duration
    lc = np.zeros(100, dtype=np.float32)
    lc[40:55] = 400.0  # 15 frames @ 30 fps = 0.5s, peak = 4e-4 of 1e6 ADU disk
    phys = estimate_bolide_physics(
        lightcurve_adu=lc,
        start_idx=40,
        end_idx=54,
        fps=30.0,
        jupiter_total_flux_adu=1_000_000.0,
        planet_dx=26.0,
        planet_dy=-14.0,
        r_eq=72.0,
        r_pol=67.33,
    )
    assert phys.peak_apparent_mag is not None and 5.0 < phys.peak_apparent_mag < 6.5
    assert phys.kinetic_energy_kt_tnt is not None and 50.0 < phys.kinetic_energy_kt_tnt < 1000.0
    assert phys.impactor_diameter_m is not None and 3.0 < phys.impactor_diameter_m < 25.0
    assert phys.planetographic_lat_deg is not None and phys.planetographic_lat_deg < 0.0


def test_tight_roi_jupiter_scan_and_physics_populated(tmp_path: Path) -> None:
    # Tight 168x168 ROI where a 144px Jupiter disk fills ~86% of the frame width
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_tight_roi.ser",
        num_frames=360,
        fps=30.0,
        size=184,
        seed=42,
    )
    result = scan_file(ser_path)
    _assert_matches_truth(result, events)
    for c in result.confirmed_bolides:
        assert c.physics is not None
        assert c.physics.peak_apparent_mag is not None
        assert c.physics.kinetic_energy_kt_tnt is not None and c.physics.kinetic_energy_kt_tnt > 0
        assert c.physics.impactor_diameter_m is not None and c.physics.impactor_diameter_m > 0
        assert c.physics.planetographic_lat_deg is not None


def test_injection_recovery_calibration_curve(tmp_path: Path) -> None:
    points = run_injection_recovery_calibration(
        tmp_path / "cal_out",
        amplitudes_adu=(1200.0, 5500.0),
        trials_per_level=1,
        num_frames=180,
        seed=7,
    )
    assert len(points) == 2
    assert points[-1].completeness == 1.0
    assert (tmp_path / "cal_out" / "sensitivity_curve.png").exists()
    assert (tmp_path / "cal_out" / "calibration_report.json").exists()


def test_ui_server_status_upload_and_artifact_serving(tmp_path: Path) -> None:
    ser_path, _ = generate_synthetic_jupiter(
        tmp_path / "ui_upload.ser",
        num_frames=360,
        fps=30.0,
        size=256,
        seed=42,
        save_manifest=False,
    )

    server, _ = create_ui_server(host="127.0.0.1", port=0, work_dir=tmp_path / "ui_work")
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        # 1. Index page & /api/status
        with opener.open(f"{base_url}/") as resp:
            assert resp.status == 200
            assert "Jupiter Impact-Flash Detector" in resp.read().decode("utf-8")

        with opener.open(f"{base_url}/api/status") as resp:
            status = json.loads(resp.read().decode("utf-8"))
            assert status["default_backend"] in ("mlx", "cpu")

        # 2. Stream-upload .ser file via POST /api/upload
        raw_ser = ser_path.read_bytes()
        req = urllib.request.Request(
            f"{base_url}/api/upload?filename=ui_upload.ser&backend=cpu&bg_mode=rolling",
            data=raw_ser,
            method="POST",
            headers={"Content-Type": "application/octet-stream"},
        )
        with opener.open(req) as resp:
            assert resp.status == 202
            job_id = json.loads(resp.read().decode("utf-8"))["job_id"]

        # 3. Poll /api/jobs/<job_id> until completed
        deadline = time.time() + 60.0
        job_data = None
        while time.time() < deadline:
            with opener.open(f"{base_url}/api/jobs/{job_id}") as resp:
                job_data = json.loads(resp.read().decode("utf-8"))
            if job_data["status"] in ("completed", "failed"):
                break
            time.sleep(0.2)

        assert job_data is not None and job_data["status"] == "completed", job_data
        summary = job_data["summary"]
        assert summary["total_confirmed_bolides"] == 2

        # 4. Serve generated PVOL CSV and blink GIF via /artifacts/<job_id>/...
        with opener.open(f"{base_url}/artifacts/{job_id}/pvol_monitoring_log.csv") as resp:
            assert resp.status == 200
            assert "ui_upload.ser" in resp.read().decode("utf-8")

        gif_rel = next(iter(summary["entries"][0]["blink_gifs_rel"].values()))
        with opener.open(f"{base_url}/artifacts/{job_id}/{gif_rel}") as resp:
            assert resp.status == 200
            assert resp.read(6) in (b"GIF89a", b"GIF87a")

        # 5. Path traversal attempt must be rejected
        try:
            opener.open(f"{base_url}/artifacts/{job_id}/../../ui_upload.ser")
            raise AssertionError("Expected 404 on path traversal")
        except urllib.error.HTTPError as err:
            assert err.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_chromatic_bayer_blackbody_temperature_and_single_channel_rejection(tmp_path: Path) -> None:
    # Analytical check: Planck blackbody calibrated against 4650 K Jupiter recovers 6800 K accurately
    from jupiter_flash.chromatic import JUPITER_REF_TEMP_K, _planck_rgb_ratios

    j_rg, j_bg = _planck_rgb_ratios(JUPITER_REF_TEMP_K)
    b_rg, b_bg = _planck_rgb_ratios(6800.0)
    t_est = estimate_blackbody_temp_k(b_rg, 1.0, b_bg, j_rg, 1.0, j_bg)
    assert t_est is not None and abs(t_est - 6800.0) <= 50.0

    # End-to-end Bayer RGGB capture with a 6800 K bolide recovers broadband RGB + plausible T_eff
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_bayer_temp.ser",
        num_frames=360,
        fps=30.0,
        size=256,
        seed=42,
        bayer_rggb=True,
        bolide_temp_k=6800.0,
        save_manifest=False,
    )
    res = scan_file(ser_path)
    _assert_matches_truth(res, events)
    bright = max(res.confirmed_bolides, key=lambda c: c.peak_mf_snr)
    assert bright.chromatic is not None
    assert bright.chromatic.is_achromatic_broadband is True
    assert bright.chromatic.channels_active >= 2
    assert bright.chromatic.blackbody_temp_k is not None
    assert 4000.0 <= bright.chromatic.blackbody_temp_k <= 12000.0


def test_per_capture_self_calibrating_sensitivity_limit(tmp_path: Path) -> None:
    ser_path, _ = generate_synthetic_jupiter(
        tmp_path / "jupiter_sens.ser",
        num_frames=300,
        fps=30.0,
        size=256,
        seed=42,
        save_manifest=False,
    )
    res = scan_file(ser_path)
    assert res.sensitivity is not None
    assert res.sensitivity.mag_limit_50 is not None
    assert 6.0 <= res.sensitivity.mag_limit_50 <= 11.5
    assert res.sensitivity.min_impactor_diameter_m_50 is not None
    assert 1.0 <= res.sensitivity.min_impactor_diameter_m_50 <= 12.0
    if res.sensitivity.mag_limit_90 is not None:
        # 90% completeness requires a brighter (smaller magnitude number) flash than 50%
        assert res.sensitivity.mag_limit_90 <= res.sensitivity.mag_limit_50 + 0.05


def test_nonrigid_seeing_dewarp_reduces_noise_and_preserves_bolides(tmp_path: Path) -> None:
    ser_path, events = generate_synthetic_jupiter(
        tmp_path / "jupiter_turbulent.ser",
        num_frames=300,
        fps=30.0,
        size=256,
        seed=42,
        inject_seeing_warp=True,
        save_manifest=False,
    )
    res_rigid = scan_file(ser_path, config=DetectorConfig(enable_dewarp=False, backend="cpu"))
    res_dewarp = scan_file(ser_path, config=DetectorConfig(enable_dewarp=True, backend="cpu"))

    assert res_dewarp.mean_dewarp_px > 0.15
    # Non-rigid de-warping must substantially reduce turbulent seeing residual energy
    rms_rigid = float(np.sqrt(np.mean(res_rigid.max_minus_median[res_rigid.disk_mask] ** 2)))
    rms_dewarp = float(np.sqrt(np.mean(res_dewarp.max_minus_median[res_dewarp.disk_mask] ** 2)))
    assert rms_dewarp < 0.75 * rms_rigid

    # And must rescue at least one true bolide with zero false positives!
    true_bolides = [e for e in events if e.expected_detected]
    assert len(res_dewarp.confirmed_bolides) >= 1
    assert len(res_dewarp.confirmed_bolides) >= len(res_rigid.confirmed_bolides)
    for c in res_dewarp.confirmed_bolides:
        assert any(
            np.hypot(c.planet_dx - ev.planet_dx, c.planet_dy - ev.planet_dy) < 5.0
            for ev in true_bolides
        ), f"Unexpected false positive under dewarp: {c}"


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
