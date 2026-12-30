# Jupiter Impact-Flash Detector (macOS / Apple Silicon)

[![CI](https://github.com/orchardbirds/jupiter-flash-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/orchardbirds/jupiter-flash-detector/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A fast, native-Python planetary impact-flash detector for **`.ser`** and **`.avi`/`.mp4`** lucky-imaging videos of Jupiter. Inspired by Marc Delcroix's Windows-only **DeTeCt** software (`DeTeCt-PSWS/DeTeCt-MFC`), built to run natively on **Apple Silicon Macs** with **MLX Metal GPU acceleration**, constant-memory chunked streaming, and rolling background subtraction for multi-minute captures.

## Key Features
1. **Multi-format, constant-memory streaming (`.ser`, `.avi`, `.mp4`, `.mov`):**
   - Native SER v3 binary reader/writer (178-byte header, 8/16-bit mono/Bayer/RGB/BGR, per-frame UTC trailer timestamps).
   - OpenCV streaming reader for `.avi`/`.mp4`/`.mov` planetary recordings.
   - Scans multi-GB captures in overlapping chunks (`--chunk-frames`, `--overlap-frames`) with automatic candidate deduplication across chunk boundaries.
2. **Rolling temporal background for rotating Jupiter captures:**
   - Uses strided local temporal medians with midpoint linear interpolation & boundary extrapolation (`--bg-mode rolling`) so Jupiter's 9h55m axial rotation doesn't produce Great Red Spot or cloud-belt false positives—while remaining immune to bolide self-subtraction.
3. **3D spatio-temporal matched filtering & physics-based false-positive rejection:**
   - Sub-pixel planet registration via vectorized centroiding + batched 2D FFT cross-correlation + Catmull-Rom bicubic shifting.
   - Separable 3D Gaussian matched filter boosts multi-frame PSF bolides while suppressing single-frame cosmic rays.
   - Sensor-plane hot-pixel detection (computed *before* planet alignment), PSF width & concentration check, duration check, and disk-limb margin check.
4. **Apple Silicon MLX Metal GPU acceleration (`--backend auto|mlx|cpu`):**
   - Accelerates batched FFT registration, Catmull-Rom image shifting, temporal medians (`mx.partition`), and 3D separable Gaussian filtering on Apple Silicon GPUs, with automatic CPU fallback in headless/CI environments.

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

# 1. Generate a realistic rotating synthetic Jupiter .ser (or .avi) video
uv run jupiter-flash generate --output data/synthetic_jupiter.ser --frames 450

# 2. Scan a .ser or .avi recording and save diagnostic plots + JSON report
uv run jupiter-flash scan data/synthetic_jupiter.ser --out-dir results/

# 3. Benchmark CPU vs. Apple Silicon MLX Metal GPU on your Mac
uv run jupiter-flash benchmark --frames 1500

# 4. Run the full test suite
uv run pytest -v
```

## Testing with Real Telescope Footage
Because raw lossless `.ser` captures are typically hundreds of megabytes to several gigabytes, they are not bundled in this repository. To test on real amateur ZWO/FireCapture Jupiter footage, download sample `.ser` recordings from the community-curated [Cloudy Nights Planetary Imaging Free SER File Thread](https://www.cloudynights.com/forums/topic/903741-the-planetary-imaging-free-ser-file-thread/) and run:

```bash
uv run jupiter-flash scan path/to/jupiter_capture.ser --out-dir results/real_run
```

## License
MIT
