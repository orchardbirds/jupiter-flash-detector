"""Command-line interface for jupiter-flash-detector."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import time

from jupiter_flash.accel import mlx_available
from jupiter_flash.batch import scan_directory
from jupiter_flash.calibration import run_injection_recovery_calibration
from jupiter_flash.detector import DetectorConfig, scan_file
from jupiter_flash.synthetic import generate_synthetic_jupiter
from jupiter_flash.ui import launch_ui
from jupiter_flash.visualize import (
    save_candidate_blink_gifs,
    save_diagnostic_plots,
    save_showcase_gif,
)


def _cmd_generate(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    out_path, events = generate_synthetic_jupiter(
        args.output,
        num_frames=args.frames,
        fps=args.fps,
        size=args.size,
        seed=args.seed,
        rotation_deg_per_min=args.rotation_rate,
        field_rotation_deg=args.field_rotation,
        inject_bolides=not args.no_bolides,
        inject_cloud_dropout=args.clouds,
        inject_satellite_transit=args.satellite,
        inject_seeing_warp=args.seeing_warp,
        bayer_rggb=args.bayer_rggb,
    )
    dt = time.perf_counter() - t0
    print(f"Generated synthetic Jupiter video: {out_path} ({dt:.2f}s)")
    print(f"Ground-truth manifest: {out_path.with_suffix('.truth.json')}")
    print("Injected events:")
    for e in events:
        tag = "TRUE BOLIDE" if e.expected_detected else "FALSE POSITIVE TRAP"
        print(
            f"  - [{tag}] {e.name}: dx={e.planet_dx:+.1f}, dy={e.planet_dy:+.1f}, "
            f"frame={e.peak_frame}, dur={e.duration_frames}f"
        )
    return 0


def _build_detector_config(args: argparse.Namespace) -> DetectorConfig:
    return DetectorConfig(
        min_confirmed_snr=args.min_snr,
        min_duration_sec=args.min_duration,
        min_limb_distance_px=args.limb_margin,
        enable_quality_gate=not args.no_quality_gate,
        background_mode=args.bg_mode,
        rolling_window_sec=args.rolling_window,
        chunk_frames=args.chunk_frames,
        overlap_frames=args.overlap_frames,
        backend=args.backend,
        enable_chromatic=not args.no_chromatic,
        enable_sensitivity=not args.no_sensitivity,
        enable_dewarp=args.dewarp,
    )


def _cmd_scan(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    cfg = _build_detector_config(args)
    result = scan_file(args.input, config=cfg, default_fps=args.fps, max_frames=args.max_frames)
    dt = time.perf_counter() - t0
    throughput = result.num_frames / max(dt, 1e-6)

    dewarp_note = f", dewarp={result.mean_dewarp_px:.2f}px" if result.mean_dewarp_px > 0 else ""
    print(
        f"Scanned {args.input} ({result.frames_analyzed}/{result.num_frames} frames @ {result.fps:.1f} fps, "
        f"dropped={result.frames_dropped_quality}) in {dt:.2f}s ({throughput:.0f} frames/s | "
        f"backend={result.backend_used}, bg={result.background_mode}, chunks={result.num_chunks}{dewarp_note})"
    )
    if result.sensitivity is not None and result.sensitivity.mag_limit_50 is not None:
        s = result.sensitivity
        print(
            f"Capture Sensitivity (50% completeness): m_V={s.mag_limit_50:.1f} "
            f"(90%: {s.mag_limit_90:.1f}) | contrast={s.contrast_limit_50_pct:.2f}% | "
            f"E_min={s.min_kinetic_energy_kt_50:.1f} kt TNT | D_min={s.min_impactor_diameter_m_50:.1f} m"
            if s.mag_limit_90 is not None
            else f"Capture Sensitivity (50% completeness): m_V={s.mag_limit_50:.1f} | "
            f"D_min={s.min_impactor_diameter_m_50:.1f} m"
        )
    print(
        f"Summary: {len(result.confirmed_bolides)} confirmed bolide candidate(s), "
        f"{len(result.rejected_candidates)} rejected false positive(s)"
    )

    shown = list(result.confirmed_bolides)
    rejected_to_show = (
        list(result.rejected_candidates) if args.verbose else list(result.rejected_candidates[:10])
    )
    shown.extend(rejected_to_show)
    shown.sort(key=lambda c: c.candidate_id)

    for c in shown:
        status = "CONFIRMED BOLIDE" if c.is_bolide else "REJECTED"
        print(
            f"  #{c.candidate_id} [{status}] t={c.peak_time_sec:5.2f}s (f={c.peak_frame:4d}) | "
            f"pos=({c.planet_dx:+5.1f}, {c.planet_dy:+5.1f}) | "
            f"MF_SNR={c.peak_mf_snr:5.1f}σ | dur={c.duration_frames:2d}f ({c.duration_sec:.2f}s) | "
            f"PSF_σ={c.psf_sigma_px:.2f}px | drift={c.centroid_drift_px:.1f}px | limb={c.limb_distance_px:.1f}px"
        )
        if c.is_bolide and c.physics is not None and c.physics.peak_apparent_mag is not None:
            p = c.physics
            print(
                f"       physics: m_V≈{p.peak_apparent_mag:.1f} | "
                f"E_kin≈{p.kinetic_energy_kt_tnt:.1f} kt TNT ({p.optical_energy_gj:.0f} GJ opt) | "
                f"D≈{p.impactor_diameter_m:.1f} m | "
                f"Lat={p.planetographic_lat_deg:+.1f}°, CM{p.cm_offset_lon_deg:+.1f}°"
            )
        if c.chromatic is not None:
            ch = c.chromatic
            t_str = f"T_eff≈{ch.blackbody_temp_k:.0f} K" if ch.blackbody_temp_k else "T_eff=N/A"
            print(
                f"       chromatic: RGB SNR=({ch.snr_r:.1f}, {ch.snr_g:.1f}, {ch.snr_b:.1f})σ | "
                f"active={ch.channels_active}/3 | R-B disp={ch.rb_dispersion_px:.2f}px | {t_str}"
            )
        if c.rejection_reasons:
            print(f"       reasons: {', '.join(c.rejection_reasons)}")
    if not args.verbose and len(result.rejected_candidates) > 10:
        print(
            f"  ... ({len(result.rejected_candidates) - 10} additional rejected artifacts omitted; "
            f"pass --verbose to list all)"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_json = out_dir / "scan_report.json"
    report_json.write_text(
        json.dumps(
            {
                "input": str(args.input),
                "num_frames": result.num_frames,
                "frames_analyzed": result.frames_analyzed,
                "frames_dropped_quality": result.frames_dropped_quality,
                "fps": result.fps,
                "backend": result.backend_used,
                "background_mode": result.background_mode,
                "mean_dewarp_px": result.mean_dewarp_px,
                "sensitivity": asdict(result.sensitivity) if result.sensitivity else None,
                "num_chunks": result.num_chunks,
                "elapsed_sec": round(dt, 3),
                "frames_per_sec": round(throughput, 1),
                "confirmed_count": len(result.confirmed_bolides),
                "rejected_count": len(result.rejected_candidates),
                "candidates": [c.to_summary_dict() for c in result.candidates],
            },
            indent=2,
        )
    )
    plots = save_diagnostic_plots(result, out_dir)
    gifs = save_candidate_blink_gifs(result, out_dir, include_rejected=args.gif_all)
    print(f"Saved report: {report_json}")
    for p in plots:
        print(f"Saved plot:   {p}")
    for cid, gp in gifs.items():
        print(f"Saved blink:  {gp} (candidate #{cid})")
    if args.showcase_gif and result.confirmed_bolides:
        best = max(result.confirmed_bolides, key=lambda c: c.peak_mf_snr)
        showcase_path = out_dir / f"showcase_bolide_{best.candidate_id:02d}.gif"
        save_showcase_gif(args.input, result, best, showcase_path)
        print(f"Saved showcase GIF: {showcase_path}")
    return 0


def _cmd_scan_dir(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    cfg = _build_detector_config(args)
    summary = scan_directory(
        args.input_dir,
        args.out_dir,
        config=cfg,
        default_fps=args.fps,
        resume=not args.no_resume,
        gif_include_rejected=args.gif_all,
    )
    dt = time.perf_counter() - t0
    print(
        f"Batch scanned {summary.files_total} video(s) "
        f"({summary.files_scanned_now} newly scanned, {summary.files_resumed} resumed) in {dt:.2f}s"
    )
    print(
        f"Net monitored time: {summary.total_monitored_sec:.1f}s "
        f"({summary.total_monitored_sec / 60.0:.2f} min) | "
        f"Confirmed bolides: {summary.total_confirmed_bolides} | "
        f"Rejected artifacts: {summary.total_rejected_candidates}"
    )
    print(f"PVOL CSV log:  {summary.pvol_csv_path}")
    print(f"PVOL TXT log:  {summary.pvol_txt_path}")
    print(f"HTML report:   {summary.html_report_path}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    """Benchmark CPU vs Apple Silicon MLX Metal GPU throughput."""
    print(f"Benchmarking {args.frames} frames ({args.size}x{args.size})...")
    with tempfile.TemporaryDirectory() as tmp:
        ser_path = Path(tmp) / "bench_jupiter.ser"
        generate_synthetic_jupiter(
            ser_path,
            num_frames=args.frames,
            fps=30.0,
            size=args.size,
            seed=42,
            save_manifest=False,
        )

        backends = ["cpu"]
        if mlx_available():
            backends.append("mlx")
        else:
            print("Note: MLX Metal GPU not available in this session; benchmarking CPU only.")

        timings: dict[str, float] = {}
        for b in backends:
            cfg = DetectorConfig(
                backend=b,
                chunk_frames=args.chunk_frames,
                background_mode="rolling",
            )
            if b == "mlx":
                scan_file(ser_path, config=cfg, max_frames=min(120, args.frames))

            t0 = time.perf_counter()
            res = scan_file(ser_path, config=cfg)
            dt = time.perf_counter() - t0
            timings[b] = dt
            print(
                f"  [{b.upper():3s}] {res.num_frames} frames in {dt:.2f}s "
                f"({res.num_frames / dt:6.1f} frames/s) | "
                f"confirmed={len(res.confirmed_bolides)}, rejected={len(res.rejected_candidates)}"
            )

        if "cpu" in timings and "mlx" in timings:
            speedup = timings["cpu"] / max(timings["mlx"], 1e-6)
            print(f"  => Apple Silicon MLX speedup: {speedup:.2f}x over CPU")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    """Run synthetic injection-recovery sensitivity calibration curve."""
    t0 = time.perf_counter()
    points = run_injection_recovery_calibration(
        args.out_dir,
        trials_per_level=args.trials,
        num_frames=args.frames,
        backend=args.backend,
        seed=args.seed,
    )
    dt = time.perf_counter() - t0
    print(f"Injection-recovery calibration completed in {dt:.1f}s:")
    print(
        f"  {'Contrast':>9s} | {'Recov':>7s} | {'FP':>3s} | {'Mean SNR':>8s} | "
        f"{'m_V':>5s} | {'E_kin (kt)':>10s} | {'Diam (m)':>8s}"
    )
    print("  " + "-" * 66)
    for p in points:
        snr_s = f"{p.mean_mf_snr:.1f}σ" if p.mean_mf_snr is not None else "   —"
        mag_s = f"{p.mean_peak_mag:.1f}" if p.mean_peak_mag is not None else "  —"
        kt_s = f"{p.mean_kinetic_kt:.1f}" if p.mean_kinetic_kt is not None else "    —"
        d_s = f"{p.mean_diameter_m:.1f}" if p.mean_diameter_m is not None else "   —"
        print(
            f"  {p.approx_post_seeing_contrast_pct:8.2f}% | {p.detected:2d}/{p.trials:<2d}   | "
            f"{p.false_positives:3d} | {snr_s:>8s} | {mag_s:>5s} | {kt_s:>10s} | {d_s:>8s}"
        )
    print(f"Saved curve:  {Path(args.out_dir) / 'sensitivity_curve.png'}")
    print(f"Saved report: {Path(args.out_dir) / 'calibration_report.json'}")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    launch_ui(
        host=args.host,
        port=args.port,
        work_dir=args.work_dir,
        open_browser=not args.no_browser,
    )
    return 0


def _add_scan_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out-dir", default="results")
    p.add_argument("--fps", type=float, default=30.0, help="Fallback FPS if container has none")
    p.add_argument("--min-snr", type=float, default=6.0)
    p.add_argument("--min-duration", type=float, default=0.12)
    p.add_argument("--limb-margin", type=float, default=5.0)
    p.add_argument("--no-quality-gate", action="store_true", help="Disable cloud/seeing frame filter")
    p.add_argument("--dewarp", action="store_true", help="Enable non-rigid seeing de-warping before differencing")
    p.add_argument("--no-chromatic", action="store_true", help="Disable RGB chromatic verification & T_eff")
    p.add_argument("--no-sensitivity", action="store_true", help="Disable per-capture sensitivity limit estimation")
    p.add_argument("--bg-mode", choices=["rolling", "global"], default="rolling")
    p.add_argument("--rolling-window", type=float, default=5.0)
    p.add_argument("--chunk-frames", type=int, default=900)
    p.add_argument("--overlap-frames", type=int, default=60)
    p.add_argument("--backend", choices=["auto", "mlx", "cpu"], default="auto")
    p.add_argument("--gif-all", action="store_true", help="Export blink GIFs for rejected candidates too")
    p.add_argument("--showcase-gif", action="store_true", help="Export 3-panel animated showcase GIF for top bolide")
    p.add_argument("--verbose", action="store_true", help="Print all rejected artifacts")


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="jupiter-flash",
        description="Native macOS / Apple Silicon Jupiter impact-flash detector for .ser and .avi videos.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate a synthetic Jupiter .ser or .avi test video")
    p_gen.add_argument("--output", default="data/synthetic_jupiter.ser")
    p_gen.add_argument("--frames", type=int, default=450)
    p_gen.add_argument("--fps", type=float, default=30.0)
    p_gen.add_argument("--size", type=int, default=256)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--rotation-rate", type=float, default=0.605)
    p_gen.add_argument("--field-rotation", type=float, default=0.0)
    p_gen.add_argument("--no-bolides", action="store_true", help="Generate a null-detection capture")
    p_gen.add_argument("--clouds", action="store_true", help="Inject cloud blackout + seeing blowout")
    p_gen.add_argument("--satellite", action="store_true", help="Inject moving satellite transit trap")
    p_gen.add_argument("--seeing-warp", action="store_true", help="Inject non-rigid atmospheric seeing warp")
    p_gen.add_argument("--bayer-rggb", action="store_true", help="Write raw Bayer RGGB color SER")
    p_gen.set_defaults(func=_cmd_generate)

    p_scan = sub.add_parser("scan", help="Scan a single .ser or .avi/.mp4 planetary video")
    p_scan.add_argument("input", help="Path to .ser, .avi, .mp4, or .mov video file")
    p_scan.add_argument("--max-frames", type=int, default=None)
    _add_scan_options(p_scan)
    p_scan.set_defaults(func=_cmd_scan)

    p_dir = sub.add_parser(
        "scan-dir",
        help="Batch-scan a directory of captures with blink GIFs, PVOL logs, and HTML night report",
    )
    p_dir.add_argument("input_dir", help="Directory containing .ser/.avi/.mp4 recordings")
    p_dir.add_argument("--no-resume", action="store_true", help="Re-scan all files ignoring cache")
    _add_scan_options(p_dir)
    p_dir.set_defaults(func=_cmd_scan_dir)

    p_bench = sub.add_parser("benchmark", help="Benchmark CPU vs Apple Silicon MLX GPU speed")
    p_bench.add_argument("--frames", type=int, default=1500)
    p_bench.add_argument("--size", type=int, default=256)
    p_bench.add_argument("--chunk-frames", type=int, default=750)
    p_bench.set_defaults(func=_cmd_benchmark)

    p_cal = sub.add_parser(
        "calibrate",
        help="Run injection-recovery sensitivity calibration curve (completeness vs. contrast)",
    )
    p_cal.add_argument("--out-dir", default="results/calibration")
    p_cal.add_argument("--trials", type=int, default=2)
    p_cal.add_argument("--frames", type=int, default=240)
    p_cal.add_argument("--backend", choices=["auto", "mlx", "cpu"], default="auto")
    p_cal.add_argument("--seed", type=int, default=123)
    p_cal.set_defaults(func=_cmd_calibrate)

    p_ui = sub.add_parser(
        "ui",
        help="Launch the local drag-and-drop web UI for scanning and reviewing blink GIFs",
    )
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--work-dir", default=None, help="Directory for UI scan outputs & uploads")
    p_ui.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    p_ui.set_defaults(func=_cmd_ui)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
