# Contributing to `jupiter-flash-detector`

Contributions from planetary imagers, astronomers, and Python/Apple Silicon developers are very welcome!

## Highest-Value Ways to Help
1. **Test on real Jupiter `.ser` / `.avi` captures:**
   Real amateur optics (atmospheric dispersion, tight ROIs, moon transits, Bayer CFA patterns, 8-bit high-gain captures) are the best way to sharpen detection thresholds and false-positive filters. Use the **Real Capture Report** issue template to share header metadata and findings.
2. **Algorithm & false-positive tuning:**
   Improvements to sub-pixel planet registration, seeing-warp dipole filtering, or Galilean moon/shadow transit handling.
3. **Apple Silicon MLX & cross-platform performance:**
   Profiling and speeding up batched registration, rolling medians, and 3D matched filtering on M-series Macs and CPU hosts.

## Local Development Setup
```bash
git clone https://github.com/orchardbirds/jupiter-flash-detector.git
cd jupiter-flash-detector
uv sync --extra dev --extra mlx   # omit --extra mlx on Linux/Windows
uv run pytest -v
```

## Opening a Pull Request
* Please add or update tests in `tests/test_pipeline.py` for any behavioral changes.
* Keep core dependencies minimal so `uvx` launches cleanly with zero heavy system deps.
* Verify `uv run pytest -v` passes locally before opening a PR.
