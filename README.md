# Jupiter Impact-Flash Detector (macOS / Apple Silicon)

[![CI](https://github.com/orchardbirds/jupiter-flash-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/orchardbirds/jupiter-flash-detector/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A fast, native-Python planetary impact-flash detector for **`.ser`** and **`.avi`/`.mp4`** lucky-imaging videos of Jupiter. Inspired by Marc Delcroix's Windows-only **DeTeCt** software (`DeTeCt-PSWS/DeTeCt-MFC`), built to run natively on **Apple Silicon Macs** with **MLX Metal GPU acceleration**, overnight batch scanning, animated blink GIFs, and DeTeCt/PVOL-compatible monitoring logs.

## Key Features
1. **Multi-format, constant-memory streaming (`.ser`, `.avi`, `.mp4`, `.mov`):**
   - Native SER v3 binary reader/writer (178-byte header, 8/16-bit mono, RGB/BGR, and **OpenCV Bayer CFA demosaicing** for one-shot color planetary cameras like ZWO ASI RGGB/GRBG/GBRG/BGGR, plus per-frame UTC trailer timestamps).
   - Scans multi-GB captures in overlapping chunks (`--chunk-frames`, `--overlap-frames`) with automatic candidate deduplication across chunk boundaries.
2. **Overnight batch directory scanning (`scan-dir`), blink GIFs & PVOL logs:**
   - Recursively scans an entire night's folder of captures with automatic `--resume` caching.
   - Exports side-by-side **animated blink GIFs** (`Aligned Jupiter | Residual Flash`) for 2-second visual verification of every confirmed candidate.
   - Generates **DeTeCt/PVOL-compatible monitoring logs** (`pvol_monitoring_log.csv` + `pvol_monitoring_log.txt`) recording exact UTC intervals and total net monitored minutes—including null-detection captures needed for outer Solar System impact-rate statistics.
   - Builds a standalone dark-mode **`index.html` Night Summary Report** embedding all differential maps and blink GIFs.
3. **Hardened against real-telescope artifacts & Jupiter rotation:**
   - **Automatic bad-frame quality gate:** drops cloud blackouts, blank frames, and severe seeing blowouts (via 2×2-binned Tenengrad sharpness) before alignment.
   - **Rolling temporal background (`--bg-mode rolling`):** strided local temporal medians with midpoint linear interpolation & edge extrapolation—tracks Jupiter's axial rotation and alt-az mount field rotation across multi-minute captures without self-subtracting real bolides.
   - **Physics-based false-positive rejection:** sensor-plane hot-pixel detection (pre-alignment), single-frame PSF width/concentration check (cosmic rays), continuous peak-tracking **centroid drift filter** (rejects streaking satellites/transits), and disk-limb margin check.
4. **Apple Silicon MLX Metal GPU acceleration (`--backend auto|mlx|cpu`):**
   - Accelerates batched FFT registration, Catmull-Rom image shifting, temporal medians (`mx.partition`), and 3D separable Gaussian filtering on Metal GPUs, with automatic CPU fallback in headless/CI environments.

## Apple M3 Benchmark (1,500 frames @ 256×256, rolling background)
| Backend | Runtime | Throughput | Speedup |
| :--- | :---: | :---: | :---: |
| CPU (`numpy` / `scipy`) | `25.74s` | `58.3 frames/s` | `1.00×` |
| Apple Silicon GPU (`mlx`) | `10.59s` | **`141.7 frames/s`** | **`2.43×`** |

*(~70 seconds for a 10,000-frame, 5.5-minute 30 fps Jupiter recording at constant memory.)*

## Quickstart
```bash
# Install core + Apple Silicon MLX GPU extra + dev tests
uv sync --extra mlx --extra dev

# 1. Generate a realistic synthetic Jupiter capture (supports --bayer-rggb, --clouds, --satellite, --field-rotation)
uv run jupiter-flash generate --output data/synthetic_jupiter.ser --frames 450 --clouds --satellite

# 2. Scan a single .ser or .avi recording (saves plots, JSON report, and animated blink GIFs)
uv run jupiter-flash scan data/synthetic_jupiter.ser --out-dir results/single_run

# 3. Batch-scan an entire night's folder of captures (saves PVOL CSV/TXT logs, blink GIFs, and index.html)
uv run jupiter-flash scan-dir data/ --out-dir results/night_report

# 4. Benchmark CPU vs. Apple Silicon MLX Metal GPU on your Mac
uv run jupiter-flash benchmark --frames 1500

# 5. Run the full 11-test suite
uv run pytest -v
```

## Testing with Real Telescope Footage
Because raw lossless `.ser` captures are typically hundreds of megabytes to several gigabytes, they are not bundled in this repository. To test on real amateur ZWO/FireCapture Jupiter footage, download sample `.ser` recordings from the community-curated [Cloudy Nights Planetary Imaging Free SER File Thread](https://www.cloudynights.com/forums/topic/903741-the-planetary-imaging-free-ser-file-thread/) and run:

```bash
uv run jupiter-flash scan-dir path/to/your_jupiter_night/ --out-dir results/real_night
```

## License
MIT
