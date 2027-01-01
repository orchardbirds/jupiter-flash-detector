# Jupiter Impact-Flash Detector (macOS / Apple Silicon)

[![CI](https://github.com/orchardbirds/jupiter-flash-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/orchardbirds/jupiter-flash-detector/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/orchardbirds/jupiter-flash-detector)](https://github.com/orchardbirds/jupiter-flash-detector/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A fast, native-Python planetary impact-flash detector for **`.ser`** and **`.avi`/`.mp4`/`.ogv`** lucky-imaging videos of Jupiter. Inspired by Marc Delcroix's Windows-only **DeTeCt** software (`DeTeCt-PSWS/DeTeCt-MFC`), built to run natively on **Apple Silicon Macs** with **MLX Metal GPU acceleration**, a local drag-and-drop Web UI, overnight batch scanning, animated blink GIFs, DeTeCt/PVOL monitoring logs, and physical bolide energy / impactor size estimation.

<p align="center">
  <img src="docs/assets/jupiter_2010_impact_demo.gif" alt="Live detection of the June 3, 2010 Jupiter bolide impact" width="100%" />
</p>

> **Real-Data Validation (June 3, 2010 Jupiter Superbolide):** Running `jupiter-flash scan` blindly on Christopher Go's archival June 3, 2010 capture ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Jupiterimpact_chrisgo.theora.ogv), CC BY-SA) automatically aligned the disk, detected the `0.73 s` fireball (`10.4σ` aperture SNR, `0.5 px` drift), and estimated **|Lat| ≈ 15.1°** (within **1.0°** of the published `16.1° S` in Hueso et al. 2010, *ApJL* 721, L129), **$m_V \approx +7.0$**, **$E_{\text{kin}} \approx 49\text{ kt TNT}$**, and **$D \approx 6\text{ m}$**.

## Key Features
1. **Multi-format, constant-memory streaming (`.ser`, `.avi`, `.mp4`, `.mov`):**
   - Native SER v3 binary reader/writer (178-byte header, 8/16-bit mono, RGB/BGR, **OpenCV Bayer CFA demosaicing** for ZWO ASI RGGB/GRBG/GBRG/BGGR color cameras, and per-frame UTC trailer timestamps).
   - Scans multi-GB captures in overlapping chunks (`--chunk-frames`, `--overlap-frames`) with automatic candidate deduplication across chunk boundaries.
2. **Local drag-and-drop Web UI (`jupiter-flash ui`) + overnight batch scanning (`scan-dir`):**
   - Zero-dependency local browser dashboard (`http://127.0.0.1:8765`) for dragging in `.ser`/`.avi`/`.mp4` files, scanning multi-GB local capture folders in-place, running a 1-click synthetic night demo, watching live progress, and reviewing animated blink GIFs.
   - Recursively scans an entire night's folder with `--resume` caching.
   - Exports side-by-side **animated blink GIFs** (`Aligned Jupiter | Residual Flash`) for 2-second human verification.
   - Writes **DeTeCt/PVOL-compatible logs** (`pvol_monitoring_log.csv` + `pvol_monitoring_log.txt`) recording exact UTC intervals and total net monitored time—including null-detection captures needed for outer Solar System impact-rate statistics.
   - Builds a standalone dark-mode **`index.html` Night Summary Report** embedding all maps and blink GIFs.
3. **Bolide physics & Jupiter coordinates (`physics.py`):**
   - Calibrates flash aperture photometry against Jupiter's integrated disk flux ($V \approx -2.7$ at 4.2 AU) following Hueso et al. (2013, 2018) and Brown et al. (2002) luminous efficiency scaling.
   - Automatically estimates **peak apparent magnitude ($m_V$)**, **optical luminous energy (GJ)**, **kinetic impact energy (kt TNT)**, **impactor diameter (m)**, and **Jupiter planetographic latitude & Central Meridian offset longitude**.
4. **Hardened against real-telescope artifacts & Jupiter rotation:**
   - **Bad-frame quality gate:** drops cloud blackouts, blank frames, and seeing blowouts (via 2×2-binned Tenengrad sharpness).
   - **Tight-ROI sky background & shifted-edge masking:** handles captures where Jupiter fills 85%+ of the ROI.
   - **Rolling temporal background (`--bg-mode rolling`):** tracks Jupiter's axial rotation and alt-az mount field rotation without self-subtracting real bolides.
   - **Multi-stage false-positive rejection:** pre-alignment sensor-plane hot-pixel detection, single-frame PSF width check (cosmic rays), continuous peak-tracking **centroid drift filter** (satellites/transits), **seeing-warp dipole filter** (rejects shifted-edge +/- dipoles while keeping monopole flashes), and disk-limb margin check.
5. **Apple Silicon MLX Metal GPU acceleration & sensitivity calibration:**
   - Accelerates batched FFT registration, Catmull-Rom image shifting, temporal medians (`mx.partition`), and 3D separable Gaussian filtering on Metal GPUs (`--backend auto|mlx|cpu`), with automatic CPU fallback.
   - Built-in `jupiter-flash calibrate` command runs synthetic injection-recovery trials to measure detection completeness vs. flash contrast & impactor size.

## Apple M3 Performance & Sensitivity
### Throughput Benchmark (1,500 frames @ 256×256, rolling background)
| Backend | Runtime | Throughput | Speedup |
| :--- | :---: | :---: | :---: |
| CPU (`numpy` / `scipy`) | `25.74s` | `58.3 frames/s` | `1.00×` |
| Apple Silicon GPU (`mlx`) | `10.59s` | **`141.7 frames/s`** | **`2.43×`** |

### Injection-Recovery Sensitivity Calibration (30 fps, 16-bit synthetic Jupiter)
| Post-Seeing Contrast | Recovery | False Positives | Mean 3D SNR | Est. Peak $m_V$ | Est. $E_{\text{kin}}$ (kt TNT) | Est. Impactor Diameter |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.77%` | `100%` | `0` | `6.6σ` | `+8.9` | `5.6 kt` | `2.9 m` |
| `2.83%` | `100%` | `0` | `10.3σ` | `+8.2` | `9.7 kt` | `3.5 m` |
| `4.01%` | `100%` | `0` | `9.6σ` | `+8.0` | `14.4 kt` | `4.0 m` |
| `5.43%` | `100%` | `0` | `15.3σ` | `+7.8` | `20.3 kt` | `4.5 m` |
| `7.67%` | `100%` | `0` | `18.3σ` | `+7.3` | `31.4 kt` | `5.2 m` |

## Quickstart
```bash
# Launch the local drag-and-drop Web UI directly with uvx (no clone required):
uvx --from git+https://github.com/orchardbirds/jupiter-flash-detector jupiter-flash ui

# Or clone and install locally (with Apple Silicon MLX GPU extra + tests):
git clone https://github.com/orchardbirds/jupiter-flash-detector.git
cd jupiter-flash-detector
uv sync --extra mlx --extra dev

# 1. Launch the local drag-and-drop Web UI (opens http://127.0.0.1:8765)
uv run jupiter-flash ui

# 2. Generate a realistic synthetic Jupiter capture (--bayer-rggb, --clouds, --satellite, --field-rotation)
uv run jupiter-flash generate --output data/synthetic_jupiter.ser --frames 450 --clouds --satellite

# 3. Scan a single .ser or .avi recording (plots, JSON report with bolide physics, and blink GIFs)
uv run jupiter-flash scan data/synthetic_jupiter.ser --out-dir results/single_run

# 4. Batch-scan an entire night's folder (PVOL CSV/TXT logs, blink GIFs, and standalone index.html)
uv run jupiter-flash scan-dir data/ --out-dir results/night_report

# 5. Run injection-recovery sensitivity calibration curve
uv run jupiter-flash calibrate --out-dir results/calibration

# 6. Benchmark CPU vs. Apple Silicon MLX Metal GPU on your Mac
uv run jupiter-flash benchmark --frames 1500

# 7. Run the full 15-test suite
uv run pytest -v
```

## Contributing & Community
See [CONTRIBUTING.md](CONTRIBUTING.md) and the **Real Telescope Capture Report** issue template if you test `jupiter-flash-detector` on real Jupiter `.ser`/`.avi` footage!

## Testing with Real Telescope Footage
Raw lossless `.ser` captures are typically hundreds of megabytes to several gigabytes and are not bundled here. To scan real amateur ZWO/FireCapture Jupiter footage, grab sample `.ser` files from the [Cloudy Nights Planetary Imaging Free SER File Thread](https://www.cloudynights.com/forums/topic/903741-the-planetary-imaging-free-ser-file-thread/) and run:

```bash
uv run jupiter-flash scan-dir path/to/your_jupiter_night/ --out-dir results/real_night
```

## License
MIT
