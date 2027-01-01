"""Diagnostic plots and side-by-side animated blink GIFs for Jupiter impact-flash scans."""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from PIL import Image, ImageDraw

from jupiter_flash.detector import FlashCandidate, ScanResult


def _apply_colormap_u8(arr: np.ndarray, cmap_name: str, vmin: float, vmax: float) -> np.ndarray:
    """Map a 2D float array to an (H, W, 3) uint8 RGB image using a Matplotlib colormap."""
    denom = max(vmax - vmin, 1e-6)
    norm = np.clip((arr - vmin) / denom, 0.0, 1.0)
    cmap = matplotlib.colormaps[cmap_name]
    rgba = cmap(norm)
    return (rgba[..., :3] * 255.0).astype(np.uint8)


def save_candidate_blink_gif(
    candidate: FlashCandidate,
    output_path: str | Path,
    *,
    frame_duration_ms: int = 110,
    scale: int = 8,
) -> Path:
    """Export a side-by-side animated blink GIF (Aligned Jupiter | Residual Flash) for rapid verification."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    aligned_seq = candidate.blink_aligned
    res_seq = candidate.blink_residual
    n_k, ph, pw = aligned_seq.shape
    if n_k == 0:
        raise ValueError("Candidate has empty blink sequence.")

    # Flip vertically so origin='lower' matches diagnostic PNG plots
    aligned_seq = aligned_seq[:, ::-1, :]
    res_seq = res_seq[:, ::-1, :]

    a_vmin = float(np.percentile(aligned_seq, 2))
    a_vmax = max(float(np.percentile(aligned_seq, 99.5)), a_vmin + 10.0)
    r_vmax = max(float(np.percentile(np.abs(res_seq), 99.8)), 50.0)
    r_vmin = -0.35 * r_vmax

    panel_w = pw * scale
    panel_h = ph * scale
    header_h = 44
    gap = 12
    pad = 12
    canvas_w = pad * 2 + panel_w * 2 + gap
    canvas_h = header_h + panel_h + pad

    pil_frames: list[Image.Image] = []
    cx_p = panel_w // 2
    cy_p = panel_h // 2

    for k in range(n_k):
        f_num = candidate.blink_frames[k]
        t_sec = candidate.blink_times_sec[k]
        is_active = candidate.start_frame <= f_num <= candidate.end_frame
        is_peak = f_num == candidate.peak_frame

        left_rgb = _apply_colormap_u8(aligned_seq[k], "copper", a_vmin, a_vmax)
        right_rgb = _apply_colormap_u8(res_seq[k], "inferno", r_vmin, r_vmax)

        left_img = Image.fromarray(left_rgb).resize((panel_w, panel_h), Image.Resampling.NEAREST)
        right_img = Image.fromarray(right_rgb).resize((panel_w, panel_h), Image.Resampling.NEAREST)

        canvas = Image.new("RGB", (canvas_w, canvas_h), color=(18, 20, 26))
        canvas.paste(left_img, (pad, header_h))
        canvas.paste(right_img, (pad + panel_w + gap, header_h))

        draw = ImageDraw.Draw(canvas)
        tag = "BOLIDE" if candidate.is_bolide else "REJECTED"
        accent = (46, 224, 130) if candidate.is_bolide else (245, 92, 108)
        if is_peak:
            border_color = (255, 225, 80)
        elif is_active:
            border_color = accent
        else:
            border_color = (70, 76, 90)

        # Draw crisp frame border & subtle open reticle around target center
        for px0 in (pad, pad + panel_w + gap):
            draw.rectangle(
                [px0 - 1, header_h - 1, px0 + panel_w, header_h + panel_h],
                outline=border_color,
                width=2 if is_active else 1,
            )
            rx = px0 + cx_p
            ry = header_h + cy_p
            arm_in = 14
            arm_out = 24
            draw.line([(rx - arm_out, ry), (rx - arm_in, ry)], fill=accent, width=1)
            draw.line([(rx + arm_in, ry), (rx + arm_out, ry)], fill=accent, width=1)
            draw.line([(rx, ry - arm_out), (rx, ry - arm_in)], fill=accent, width=1)
            draw.line([(rx, ry + arm_in), (rx, ry + arm_out)], fill=accent, width=1)

        peak_badge = "  [PEAK]" if is_peak else ("  [FLASH]" if is_active else "")
        title = (
            f"#{candidate.candidate_id} {tag} | Frame {f_num} | t={t_sec:.2f}s | "
            f"MF SNR={candidate.peak_mf_snr:.1f}s{peak_badge}"
        )
        draw.text((pad, 8), title, fill=accent if is_active else (220, 226, 236))
        draw.text((pad, 26), "Aligned Jupiter", fill=(170, 178, 194))
        draw.text((pad + panel_w + gap, 26), "Background-Subtracted Residual", fill=(170, 178, 194))

        pil_frames.append(canvas)

    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=frame_duration_ms,
        loop=0,
        optimize=False,
    )
    return out_path


def save_candidate_blink_gifs(
    result: ScanResult,
    out_dir: str | Path,
    *,
    include_rejected: bool = False,
) -> dict[int, Path]:
    """Export animated blink GIFs for confirmed bolides (and optionally rejected candidates)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: dict[int, Path] = {}
    for c in result.candidates:
        if not c.is_bolide and not include_rejected:
            continue
        if c.blink_aligned.size == 0:
            continue
        prefix = "bolide" if c.is_bolide else "rejected"
        gif_path = out_path / f"{prefix}_{c.candidate_id:02d}_blink.gif"
        save_candidate_blink_gif(c, gif_path)
        saved[c.candidate_id] = gif_path
    return saved


def save_diagnostic_plots(result: ScanResult, out_dir: str | Path) -> list[Path]:
    """Save overview differential map and per-candidate light-curve + cutout report."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    dropped_note = (
        f", dropped={result.frames_dropped_quality}" if result.frames_dropped_quality > 0 else ""
    )
    fig.suptitle(
        f"Jupiter Impact-Flash Scan ({result.frames_analyzed}/{result.num_frames} frames @ {result.fps:.1f} fps | "
        f"bg={result.background_mode}, backend={result.backend_used}{dropped_note}) — "
        f"{len(result.confirmed_bolides)} Confirmed / {len(result.rejected_candidates)} Rejected",
        fontsize=11.5,
        fontweight="bold",
    )

    axes[0].imshow(result.median_image, cmap="copper", origin="lower")
    axes[0].set_title("Aligned Reference Jupiter")
    axes[0].set_xlabel("X (px)")
    axes[0].set_ylabel("Y (px)")

    vmax_diff = max(float(np.percentile(result.max_minus_median[result.disk_mask], 99.8)), 100.0)
    im1 = axes[1].imshow(
        result.max_minus_median, cmap="inferno", origin="lower", vmin=0, vmax=vmax_diff
    )
    axes[1].set_title("Max Residual (Rolling BG Subtracted)")
    axes[1].set_xlabel("X (px)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Residual ADU")

    vmax_snr = max(float(np.max(result.max_mf_snr_map)), 8.0)
    im2 = axes[2].imshow(
        result.max_mf_snr_map, cmap="magma", origin="lower", vmin=0, vmax=vmax_snr
    )
    axes[2].set_title("Peak 3D Matched-Filter SNR")
    axes[2].set_xlabel("X (px)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="SNR (σ)")

    # Always show every confirmed bolide; cap rejected markers to top 8 so noisy captures stay legible
    to_overlay = list(result.confirmed_bolides) + list(result.rejected_candidates[:8])
    for c in to_overlay:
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

    if result.candidates:
        n_show = min(len(result.candidates), 8)
        fig, axes = plt.subplots(
            n_show,
            2,
            figsize=(12, 2.9 * n_show),
            gridspec_kw={"width_ratios": [1.0, 2.6]},
            constrained_layout=True,
        )
        if n_show == 1:
            axes = np.array([axes])

        for row, c in enumerate(result.candidates[:n_show]):
            ax_img, ax_lc = axes[row]
            ax_img.imshow(c.peak_patch, cmap="inferno", origin="lower")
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

            t_sec = np.asarray(c.lightcurve_time_sec)
            lc_snr = np.asarray(c.lightcurve_snr)
            ax_lc.plot(t_sec, lc_snr, color="#1f77b4", lw=1.1, label="Aperture SNR")
            ax_lc.axhline(3.0, color="#999999", ls=":", lw=1.0, label="3σ threshold")

            t_start = c.peak_time_sec - (c.peak_frame - c.start_frame) / result.fps
            t_end = c.peak_time_sec + (c.end_frame - c.peak_frame) / result.fps
            ax_lc.axvspan(
                t_start,
                t_end,
                color="#22cc77" if c.is_bolide else "#ee5566",
                alpha=0.22,
            )
            ax_lc.set_ylabel("SNR (σ)")
            if row == n_show - 1:
                ax_lc.set_xlabel("Time (s)")

            meta = (
                f"MF SNR={c.peak_mf_snr:.1f}σ | Raw={c.peak_raw_snr:.1f}σ | "
                f"Dur={c.duration_frames}f ({c.duration_sec:.2f}s) | "
                f"PSF σ={c.psf_sigma_px:.2f}px | Drift={c.centroid_drift_px:.1f}px | Limb={c.limb_distance_px:.1f}px"
            )
            if c.is_bolide and c.physics is not None and c.physics.peak_apparent_mag is not None:
                p = c.physics
                lat_s = f"{p.planetographic_lat_deg:+.1f}°" if p.planetographic_lat_deg is not None else "N/A"
                lon_s = f"CM{p.cm_offset_lon_deg:+.1f}°" if p.cm_offset_lon_deg is not None else "N/A"
                meta += (
                    f"\nEst. Physics: m_V≈{p.peak_apparent_mag:.1f} | "
                    f"E_kin≈{p.kinetic_energy_kt_tnt:.1f} kt TNT ({p.optical_energy_gj:.0f} GJ opt) | "
                    f"D≈{p.impactor_diameter_m:.1f} m | Lat={lat_s}, {lon_s}"
                )
            elif not c.is_bolide:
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
