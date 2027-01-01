# Community Post Draft (Cloudy Nights Planetary Imaging / Mac Astrophotography)

**Suggested Title:** Open-source native macOS / Apple Silicon Jupiter impact-flash detector for `.ser` & `.avi` captures (DeTeCt-inspired, with local drag-and-drop UI)

---

Hi everyone,

For those of us imaging Jupiter on macOS, running Marc Delcroix's **DeTeCt** software has always meant spinning up Wine or a Windows VM. I've been building a lightweight, open-source native macOS/Python impact-flash detector (**`jupiter-flash-detector`**) designed specifically for `.ser` and `.avi` lucky-imaging recordings, accelerated on **Apple Silicon (M1/M2/M3/M4)** via MLX Metal GPU.

**GitHub:** https://github.com/orchardbirds/jupiter-flash-detector

### What it does right now (`v0.5.0`)
- **Reads FireCapture/SharpCap `.ser` v3** (8/16-bit mono, RGB/BGR, and **OpenCV Bayer RGGB/GRBG/GBRG/BGGR demosaicing**, plus UTC per-frame trailer timestamps) and **`.avi`/`.mp4`**.
- **Overnight folder scanning + local drag-and-drop Web UI (`jupiter-flash ui`):** drop a file or point directly at a multi-GB capture folder (zero copying), watch live progress, review **side-by-side animated blink GIFs**, and export **DeTeCt/PVOL-compatible UTC monitoring logs** (including null-detection time for impact-rate statistics).
- **Rotation-safe rolling background + 3D matched filtering:** tracks Jupiter's axial rotation and alt-az field rotation across multi-minute captures, while rejecting bad frames (clouds / seeing blowouts), camera hot pixels (checked in raw sensor coordinates), cosmic rays, streaking satellites, and seeing-warp dipoles.
- **Bolide physics estimates:** calibrates confirmed flashes against Jupiter's disk brightness ($V \approx -2.7$) to estimate peak magnitude, optical/kinetic energy (kt TNT), approximate impactor size, and Jupiter planetographic lat/lon.
- **Fast on Apple Silicon:** ~140 frames/s on an M3 (~70 seconds for a 10,000-frame capture at constant memory).

### Try it in one command (macOS / Linux with `uv`)
```bash
uvx --from git+https://github.com/orchardbirds/jupiter-flash-detector jupiter-flash ui
```
*(There's a built-in "Run Synthetic Night Demo" button in the UI if you want to see the blink GIFs and reports without loading a capture first.)*

### Looking for real-world feedback!
So far it's been validated on a synthetic test suite (covering Bayer RGGB, clouds, satellites, alt-az field rotation, and tight ROIs) plus a couple of short real ZWO `.ser`/`.avi` clips. I'd love feedback from Mac planetary imagers willing to point it at a night of real Jupiter `.ser` captures—especially regarding false-positive rates on 8-bit high-gain captures, tight ROIs, or Galilean moon/shadow transits!

Clear skies!
