"""Command-line interface for jupiter-flash-detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import time

from jupiter_flash.accel import mlx_available
from jupiter_flash.detector import DetectorConfig, scan_file
from jupiter_flash.synthetic import generate_synthetic_jupiter
from jupiter_flash.visualize import save_diagnostic_plots


def _cmd_generate(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    out_path, events = generate_synthetic_jupiter(
        args.output,
        num_frames=args.frames,
        fps=args.fps,
        size=args.size,
        seed=args.seed,
        rotation_deg_per_min=args.rotation_rate,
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


def _cmd_scan(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    cfg = DetectorConfig(
        min_confirmed_snr=args.min_snr,
        min_duration_sec=args.min_duration,
        min_limb_distance_px=args.limb_margin,
        background_mode=args.bg_mode,
        rolling_window_sec=args.rolling_window,
        chunk_frames=args.chunk_frames,
        overlap_frames=args.overlap_frames,
        backend=args.backend,
    )
    result = scan_file(args.input, config=cfg, default_fps=args.fps, max_frames=args.max_frames)
    dt = time.perf_counter() - t0
    throughput = result.num_frames / max(dt, 1e-6)

    print(
        f"Scanned {args.input} ({result.num_frames} frames @ {result.fps:.1f} fps) "
        f"in {dt:.2f}s ({throughput:.0f} frames/s | backend={result.backend_used}, "
        f"bg={result.background_mode}, chunks={result.num_chunks})"
    )
    print(
        f"Summary: {len(result.confirmed_bolides)} confirmed bolide candidate(s), "
        f"{len(result.rejected_candidates)} rejected false positive(s)"
    )

    for c in result.candidates:
        status = "CONFIRMED BOLIDE" if c.is_bolide else "REJECTED"
        print(
            f"  #{c.candidate_id} [{status}] t={c.peak_time_sec:5.2f}s (f={c.peak_frame:4d}) | "
            f"pos=({c.planet_dx:+5.1f}, {c.planet_dy:+5.1f}) | "
            f"MF_SNR={c.peak_mf_snr:5.1f}σ | dur={c.duration_frames:2d}f ({c.duration_sec:.2f}s) | "
            f"PSF_σ={c.psf_sigma_px:.2f}px | limb={c.limb_distance_px:.1f}px"
        )
        if c.rejection_reasons:
            print(f"       reasons: {', '.join(c.rejection_reasons)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_json = out_dir / "scan_report.json"
    report_json.write_text(
        json.dumps(
            {
                "input": str(args.input),
                "num_frames": result.num_frames,
                "fps": result.fps,
                "backend": result.backend_used,
                "background_mode": result.background_mode,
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
    print(f"Saved report: {report_json}")
    for p in plots:
        print(f"Saved plot:   {p}")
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
            # Warm up Metal shaders on first MLX pass if requested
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
    p_gen.add_argument(
        "--rotation-rate",
        type=float,
        default=0.605,
        help="Jupiter rotation rate in deg/min (true System III is ~0.605 deg/min)",
    )
    p_gen.set_defaults(func=_cmd_generate)

    p_scan = sub.add_parser("scan", help="Scan a .ser or .avi/.mp4 planetary video for impact flashes")
    p_scan.add_argument("input", help="Path to .ser, .avi, .mp4, or .mov video file")
    p_scan.add_argument("--out-dir", default="results")
    p_scan.add_argument("--fps", type=float, default=30.0, help="Fallback FPS if container has none")
    p_scan.add_argument("--max-frames", type=int, default=None)
    p_scan.add_argument("--min-snr", type=float, default=6.0)
    p_scan.add_argument("--min-duration", type=float, default=0.12)
    p_scan.add_argument("--limb-margin", type=float, default=5.0)
    p_scan.add_argument("--bg-mode", choices=["rolling", "global"], default="rolling")
    p_scan.add_argument("--rolling-window", type=float, default=5.0)
    p_scan.add_argument("--chunk-frames", type=int, default=900)
    p_scan.add_argument("--overlap-frames", type=int, default=60)
    p_scan.add_argument("--backend", choices=["auto", "mlx", "cpu"], default="auto")
    p_scan.set_defaults(func=_cmd_scan)

    p_bench = sub.add_parser("benchmark", help="Benchmark CPU vs Apple Silicon MLX GPU speed")
    p_bench.add_argument("--frames", type=int, default=1500)
    p_bench.add_argument("--size", type=int, default=256)
    p_bench.add_argument("--chunk-frames", type=int, default=750)
    p_bench.set_defaults(func=_cmd_benchmark)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
