# Jupiter Impact-Flash Detector (macOS / Apple Silicon)

[![CI](https://github.com/orchardbirds/jupiter-flash-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/orchardbirds/jupiter-flash-detector/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/orchardbirds/jupiter-flash-detector)](https://github.com/orchardbirds/jupiter-flash-detector/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A fast, native-Python planetary impact-flash detector for **`.ser`** and **`.avi`/`.mp4`/`.ogv`** lucky-imaging videos of Jupiter. Inspired by Marc Delcroix's Windows-only **DeTeCt** software (`DeTeCt-PSWS/DeTeCt-MFC`), built to run natively on **Apple Silicon Macs** with **MLX Metal GPU acceleration**, a local drag-and-drop Web UI, overnight batch scanning, animated blink GIFs, DeTeCt/PVOL monitoring logs, and physical bolide energy / impactor size estimation.

<p align="center">
  <img src="docs/assets/jupiter_2010_impact_demo.gif" alt="Live detection of the June 3, 2010 Jupiter bolide impact" width="100%" />
</p>

> **Real-Data Validation (June 3, 2010 Jupiter Superbolide):** Running `jupiter-flash scan --dewarp` blindly on Christopher Go's archival June 3, 2010 capture ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Jupiterimpact_chrisgo.theora.ogv), CC BY-SA) removed `0.47 px` of atmospheric seeing warp, confirmed **1/1 bolide with 0 false positives** (`0.73 s`, `10.4σ` aperture SNR), self-calibrated the capture's 50% detection limit to **m<sub>V</sub> = 8.7 (D<sub>min</sub> = 3.7 m)**, and estimated **|Lat| ≈ 15.1°** (within **1.0°** of the published `16.1° S` in Hueso et al. 2010, *ApJL* 721, L129), **m<sub>V</sub> ≈ +7.1**, **E<sub>kin</sub> ≈ 49 kt TNT**, and **D ≈ 6.0 m**.

## Key Features
1. **Multi-format, constant-memory streaming (`.ser`, `.avi`, `.mp4`, `.mov`, `.ogv`, `.webm`):**
   - Native SER v3 binary reader/writer (178-byte header, 8/16-bit mono, RGB/BGR, **OpenCV Bayer CFA demosaicing** for ZWO ASI RGGB/GRBG/GBRG/BGGR color cameras, and per-frame UTC trailer timestamps), plus sequential fallback for non-seekable `.ogv`/`.webm` containers.
   - Scans multi-GB captures in overlapping chunks (`--chunk-frames`, `--overlap-frames`) with automatic candidate deduplication across chunk boundaries.
2. **Local drag-and-drop Web UI (`jupiter-flash ui`) + overnight batch scanning (`scan-dir`):**
   - Zero-dependency local browser dashboard (`http://127.0.0.1:8765`) for dragging in `.ser`/`.avi`/`.mp4` files, scanning multi-GB local capture folders in-place, running a 1-click synthetic night demo, watching live progress, and reviewing animated blink GIFs.
   - Recursively scans an entire night's folder with `--resume` caching.
   - Exports side-by-side **animated blink GIFs** (`Aligned Jupiter | Residual Flash`) for 2-second human verification.
   - Writes **DeTeCt/PVOL-compatible logs** (`pvol_monitoring_log.csv` + `pvol_monitoring_log.txt`) recording exact UTC intervals and total net monitored time—including null-detection captures needed for outer Solar System impact-rate statistics.
   - Builds a standalone dark-mode **`index.html` Night Summary Report** embedding all maps and blink GIFs.
3. **Bolide physics, chromatic RGB temperature & per-capture sensitivity limits (`physics.py`, `chromatic.py`):**
   - **Bolide physics & coordinates:** Calibrates integrated flash flux against Jupiter's disk flux (V ≈ -2.7) to estimate peak apparent magnitude (m<sub>V</sub>), optical energy (GJ), kinetic impact energy (kt TNT), impactor diameter (m), and planetographic latitude / Central Meridian offset longitude.
   - **Chromatic R/G/B Bayer verification & blackbody temperature (T<sub>eff</sub>):** Measures differential photometry independently across R, G, and B channels on color Bayer `.ser`/`.avi` captures, rejecting single-channel sensor artifacts and fitting the fireball's Planck blackbody temperature in Kelvin calibrated against Jupiter's disk colors.
   - **Per-capture self-calibrating detection limits:** Injects canonical PSF bolide templates directly into each capture's real residual noise cube (<0.1 s) to compute the exact **50% and 90% detection limits (m<sub>V,50%</sub>, E<sub>min</sub>, D<sub>min</sub>)** — logged automatically into `pvol_monitoring_log.csv` even for null-detection nights.
4. **Hardened against real-telescope artifacts, Jupiter rotation & turbulent seeing (`dewarping.py`):**
   - **Non-rigid atmospheric seeing de-warping (`--dewarp`):** Regularized smooth Farnebäck optical-flow de-warping cancels turbulent seeing ripples along belts and the limb (cutting turbulent disk RMS by >40%) while mathematically preserving compact ~2 px bolide flashes.
   - **Bad-frame quality gate:** drops cloud blackouts, blank frames, and seeing blowouts (via 2×2-binned Tenengrad sharpness).
   - **Tight-ROI sky background & shifted-edge masking:** handles captures where Jupiter fills 85%+ of the ROI.
   - **Rolling temporal background (`--bg-mode rolling`):** tracks Jupiter's axial rotation and alt-az mount field rotation without self-subtracting real bolides.
   - **Multi-stage false-positive rejection:** pre-alignment sensor-plane hot-pixel detection, single-frame PSF width check (cosmic rays), continuous peak-tracking **centroid drift filter** (satellites/transits), **seeing-warp dipole filter**, chromatic RGB broadband check, and disk-limb margin check.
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
| Post-Seeing Contrast | Recovery | False Positives | Mean 3D SNR | Est. Peak m<sub>V</sub> | Est. E<sub>kin</sub> (kt TNT) | Est. Impactor Diameter |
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

# 2. Generate a realistic synthetic Jupiter capture (--bayer-rggb, --clouds, --satellite, --seeing-warp, --field-rotation)
uv run jupiter-flash generate --output data/synthetic_jupiter.ser --frames 450 --bayer-rggb --clouds --satellite

# 3. Scan a single capture (plots, JSON report, blink GIFs, auto RGB T_eff & sensitivity limits)
uv run jupiter-flash scan data/synthetic_jupiter.ser --out-dir results/single_run --dewarp --showcase-gif

# 4. Batch-scan an entire night's folder (PVOL CSV/TXT logs with m_V,50%/D_min, blink GIFs, and index.html)
uv run jupiter-flash scan-dir data/ --out-dir results/night_report --dewarp

# 5. Run full multi-level synthetic injection-recovery sensitivity calibration curve
uv run jupiter-flash calibrate --out-dir results/calibration

# 6. Benchmark CPU vs. Apple Silicon MLX Metal GPU on your Mac
uv run jupiter-flash benchmark --frames 1500

# 7. Run the full 18-test suite
uv run pytest -v
```

## Using the `v0.6.0` Science Features
* **Chromatic R/G/B verification & blackbody temperature (T<sub>eff</sub>):** Runs **automatically** on any color capture (raw Bayer `.ser`, RGB/BGR `.ser`, or color `.avi`/`.mp4`/`.ogv`). Reports per-channel RGB SNRs, R–B atmospheric dispersion (`rb_dispersion_px`), and Planck T<sub>eff</sub> [K] in CLI output, `scan_report.json`, `candidates_report.png`, PVOL logs, and the Web UI. Pass `--no-chromatic` to disable.
* **Per-capture bolide-template self-calibration (m<sub>V,50%</sub>, D<sub>min</sub>):** Runs **automatically** on every `scan` and `scan-dir` (<0.1 s), injecting canonical 0.55 s PSF bolide templates directly into the capture's real aligned residual noise cube to record 50% and 90% detection limits (`mag_limit_50`, `min_energy_kt_50`, `min_diameter_m_50`) in `pvol_monitoring_log.csv` and the Web UI. Pass `--no-sensitivity` to disable, or run `jupiter-flash calibrate` for a full multi-contrast completeness curve.
* **Non-rigid atmospheric seeing de-warping:** Opt-in via `--dewarp` on `scan` / `scan-dir` (or the **Non-rigid seeing de-warp** checkbox in `jupiter-flash ui`). Uses strongly smoothed Farnebäck optical flow (`sigma >= 7 px`) to cancel turbulent seeing ripples along cloud belts and the limb without absorbing compact ~2 px bolides. Test it synthetically with `jupiter-flash generate --seeing-warp`.

## Contributing & Community
See [CONTRIBUTING.md](CONTRIBUTING.md) and the **Real Telescope Capture Report** issue template if you test `jupiter-flash-detector` on real Jupiter `.ser`/`.avi` footage!

## Testing with Real Telescope Footage
Raw lossless `.ser` captures are typically hundreds of megabytes to several gigabytes and are not bundled here. To scan real amateur ZWO/FireCapture Jupiter footage, grab sample `.ser` files from the [Cloudy Nights Planetary Imaging Free SER File Thread](https://www.cloudynights.com/forums/topic/903741-the-planetary-imaging-free-ser-file-thread/) and run:

```bash
uv run jupiter-flash scan-dir path/to/your_jupiter_night/ --out-dir results/real_night
```

## License
MIT
