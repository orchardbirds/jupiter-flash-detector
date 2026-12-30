"""Diagnostic plots for Jupiter impact-flash scans."""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from jupiter_flash.detector import ScanResult


def save_diagnostic_plots(result: ScanResult, out_dir: str | Path) -> list[Path]:
    """Save overview differential map and per-candidate light-curve + cutout report."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Overview figure: Reference Jupiter | Max - Median | Matched-Filter SNR Map
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    fig.suptitle(
        f"Jupiter Impact-Flash Scan ({result.num_frames} frames @ {result.fps:.1f} fps) — "
        f"{len(result.confirmed_bolides)} Confirmed / {len(result.rejected_candidates)} Rejected",
        fontsize=13,
        fontweight="bold",
    )

    axes[0].imshow(result.median_image, cmap="copper", origin="lower")
    axes[0].set_title("Aligned Median Jupiter")
    axes[0].set_xlabel("X (px)")
    axes[0].set_ylabel("Y (px)")

    vmax_diff = max(float(np.percentile(result.max_minus_median[result.disk_mask], 99.8)), 100.0)
    im1 = axes[1].imshow(
        result.max_minus_median, cmap="inferno", origin="lower", vmin=0, vmax=vmax_diff
    )
    axes[1].set_title("DeTeCt-Style Max − Median")
    axes[1].set_xlabel("X (px)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Residual ADU")

    vmax_snr = max(float(np.max(result.max_mf_snr_map)), 8.0)
    im2 = axes[2].imshow(
        result.max_mf_snr_map, cmap="magma", origin="lower", vmin=0, vmax=vmax_snr
    )
    axes[2].set_title("Peak Matched-Filter SNR")
    axes[2].set_xlabel("X (px)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="SNR (σ)")

    # Overlay candidate markers on all three panels
    for c in result.candidates:
        color = "#22ff88" if c.is_bolide else "#ff5566"
        ls = "-" if c.is_bolide else "--"
        label = f"B{c.candidate_id}" if c.is_bolide else f"X{c.candidate_id}"
        for ax in axes:
            ax.add_patch(Circle((c.x, c.y), radius=8, fill=False, edgecolor=color, lw=1.8, ls=ls))
            ax.text(
                c.x + 9,
                c.y + 6,
                label,
                color=color,
                fontsize=9,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65),
            )

    overview_path = out_path / "differential_map.png"
    fig.savefig(overview_path, dpi=150)
    plt.close(fig)
    saved.append(overview_path)

    # 2. Candidate detail grid (zoomed peak residual cutout + light curve)
    if result.candidates:
        n_show = min(len(result.candidates), 8)
        fig, axes = plt.subplots(
            n_show,
            2,
            figsize=(12, 2.8 * n_show),
            gridspec_kw={"width_ratios": [1.0, 2.6]},
            constrained_layout=True,
        )
        if n_show == 1:
            axes = np.array([axes])

        h, w = result.median_image.shape
        t_sec = result.timestamps_sec

        for row, c in enumerate(result.candidates[:n_show]):
            ax_img, ax_lc = axes[row]
            r = 14
            py, px = int(round(c.y)), int(round(c.x))
            y0, y1 = max(0, py - r), min(h, py + r + 1)
            x0, x1 = max(0, px - r), min(w, px + r + 1)
            patch = result.residual_cube[c.peak_frame, y0:y1, x0:x1]

            ax_img.imshow(patch, cmap="inferno", origin="lower")
            status = "BOLIDE CANDIDATE" if c.is_bolide else "REJECTED"
            title_color = "#0b875b" if c.is_bolide else "#c0392b"
            ax_img.set_title(
                f"#{c.candidate_id} {status}\nt={c.peak_time_sec:.2f}s (frame {c.peak_frame})",
                color=title_color,
                fontsize=10,
                fontweight="bold",
            )
            ax_img.set_xticks([])
            ax_img.set_yticks([])

            lc_snr = np.asarray(c.lightcurve_snr)
            ax_lc.plot(t_sec, lc_snr, color="#1f77b4", lw=1.1, label="Aperture SNR")
            ax_lc.axhline(3.0, color="#999999", ls=":", lw=1.0, label="3σ threshold")
            ax_lc.axvspan(
                t_sec[c.start_frame],
                t_sec[c.end_frame],
                color="#22cc77" if c.is_bolide else "#ee5566",
                alpha=0.22,
            )
            ax_lc.set_ylabel("SNR (σ)")
            if row == n_show - 1:
                ax_lc.set_xlabel("Time (s)")

            meta = (
                f"MF SNR={c.peak_mf_snr:.1f}σ | Raw={c.peak_raw_snr:.1f}σ | "
                f"Dur={c.duration_frames}f ({c.duration_sec:.2f}s) | "
                f"PSF σ={c.psf_sigma_px:.2f}px | Limb={c.limb_distance_px:.1f}px"
            )
            if not c.is_bolide:
                wrapped_reasons = textwrap.fill(
                    f"Rejected: {'; '.join(c.rejection_reasons)}", width=92
                )
                meta += f"\n{wrapped_reasons}"
            ax_lc.set_title(meta, fontsize=8.5, loc="left")
            ax_lc.grid(alpha=0.25)

        detail_path = out_path / "candidates_report.png"
        fig.savefig(detail_path, dpi=150)
        plt.close(fig)
        saved.append(detail_path)

    return saved
