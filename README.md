# Jupiter Impact-Flash Detector (macOS / Python)

A lightweight, native-Python planetary impact-flash detector designed for **`.ser`** lucky-imaging videos of Jupiter (the standard lossless format from FireCapture, SharpCap, and ZWO cameras). Inspired by Marc Delcroix's Windows-only **DeTeCt** software (`DeTeCt-PSWS/DeTeCt-MFC`), built to run cleanly and fast on Apple Silicon Macs.

## What It Does
1. **Reads & writes standard SER v3 files** (178-byte header, 8-bit/16-bit mono/RGB/Bayer frames, optional per-frame UTC trailer timestamps).
2. **Generates realistic synthetic Jupiter `.ser` test footage** featuring:
   - Oblate banded Jupiter disk with limb darkening & Great Red Spot
   - Atmospheric seeing blur, telescope tracking drift, and frame-to-frame tip/tilt jitter
   - Photon shot noise + camera read noise
   - Injected **real bolide impact flashes** (PSF-shaped, realistic fast-rise / exponential-decay light curve lasting ~0.5–1.5 s)
   - Injected **false-positive traps** (single-frame cosmic ray, persistent camera hot pixel, limb seeing scintillation)
3. **Detects & classifies impact candidates**:
   - Sub-pixel planet registration via FFT phase correlation + center-of-mass coarse lock
   - Rolling-background differential photometry and DeTeCt-style **Max − Mean** detection image
   - Physics-based false-positive rejection (temporal duration, spatial PSF width, disk boundary check, signal-to-noise ratio)
4. **Produces diagnostic plots** (`differential_map.png` and `candidates_report.png`) for fast visual confirmation.

## Quickstart
```bash
uv sync --extra dev

# 1. Generate a realistic synthetic 15-second Jupiter .ser video (30 fps = 450 frames)
uv run jupiter-flash generate --output data/synthetic_jupiter.ser

# 2. Scan the .ser video for impact flashes and save diagnostic plots
uv run jupiter-flash scan data/synthetic_jupiter.ser --out-dir results/

# 3. Run the automated test suite
uv run pytest
```
