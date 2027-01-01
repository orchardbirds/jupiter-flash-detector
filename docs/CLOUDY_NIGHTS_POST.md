# Community Post Draft (Cloudy Nights Planetary Imaging / Mac Astrophotography)

**Suggested Title:** Open-source native macOS / Apple Silicon Jupiter impact-flash detector for `.ser` & `.avi` captures (DeTeCt-inspired, with RGB T_eff, seeing de-warping & drag-and-drop UI)

---

Hi everyone,

For those of us imaging Jupiter on macOS, running Marc Delcroix's **DeTeCt** software has always meant spinning up Wine or a Windows VM. I've been building an open-source native macOS/Python impact-flash detector (**`jupiter-flash-detector`**) designed specifically for `.ser` and `.avi` lucky-imaging recordings, accelerated on **Apple Silicon (M1/M2/M3/M4)** via MLX Metal GPU.

**GitHub:** https://github.com/orchardbirds/jupiter-flash-detector

### What it does right now (`v0.6.0`)
- **Reads FireCapture/SharpCap `.ser` v3** (8/16-bit mono, RGB/BGR, and **OpenCV Bayer RGGB/GRBG/GBRG/BGGR demosaicing**, plus UTC per-frame trailer timestamps) and **`.avi`/`.mp4`/`.ogv`/`.webm`**.
- **Overnight folder scanning + local drag-and-drop Web UI (`jupiter-flash ui`):** drop a file or point directly at a multi-GB capture folder (zero copying), watch live progress, review **side-by-side animated blink GIFs**, and export **DeTeCt/PVOL-compatible UTC monitoring logs**.
- **Three features going beyond classic rigid grayscale differencing:**
  1. **Chromatic R/G/B Bayer verification & blackbody temperature (T_eff):** checks differential photometry separately in R, G, and B to reject single-channel sensor artifacts and estimate the fireball's Planck plasma temperature in Kelvin.
  2. **Per-capture self-calibrating detection limits:** injects canonical PSF bolide templates directly into each capture's real residual noise cube (<0.1 s) to log empirical 50%/90% detection limits (`m_V,50%`, `E_min`, `D_min` in meters) into `pvol_monitoring_log.csv` — even on null-detection nights.
  3. **Regularized non-rigid seeing de-warping (`--dewarp`):** smooth low-frequency optical-flow de-warping cancels turbulent atmospheric seeing ripple along belts and the limb without absorbing compact ~2 px bolide flashes.
- **Validated on real 2010 impact footage:** running `jupiter-flash scan --dewarp` blindly on Christopher Go's archival June 3, 2010 capture detected the 0.73 s fireball with **0 false positives**, estimated `|Lat| ≈ 15.1°` (within 1.0° of the published 16.1° S in Hueso et al. 2010), `m_V ≈ +7.1`, `~49 kt TNT`, `D ≈ 6 m`, and self-calibrated the capture's 50% limit to `m_V = 8.7` (`D_min = 3.7 m`).
- **Fast on Apple Silicon:** ~142 frames/s on an M3 (~70 seconds for a 10,000-frame capture at constant memory).

### Try it in one command (macOS / Linux with `uv`)
```bash
uvx --from git+https://github.com/orchardbirds/jupiter-flash-detector jupiter-flash ui
```
*(There's a built-in "Run 2-Capture Synthetic Night Demo" button in the UI if you want to see the blink GIFs, physics readouts, and PVOL logs without loading a capture first.)*

### Looking for real-world feedback!
I'd love feedback from Mac planetary imagers willing to point it at a night of real Jupiter `.ser` captures—especially regarding false-positive rates on 8-bit high-gain captures, tight ROIs, or Galilean moon/shadow transits!

Clear skies!
