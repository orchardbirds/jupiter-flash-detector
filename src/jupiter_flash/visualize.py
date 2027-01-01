"""Diagnostic plots and side-by-side animated blink GIFs for Jupiter impact-flash scans."""

from __future__ import annotations

from pathlib import Path
import textwrap
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from PIL import Image, ImageDraw

from jupiter_flash.detector import FlashCandidate, ScanResult, align_planet_frames
from jupiter_flash.io import open_video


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


def save_showcase_gif(
    video_path: str | Path,
    result: ScanResult,
    candidate: FlashCandidate,
    output_path: str | Path,
    *,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    frame_duration_ms: int = 95,
    max_frames: int = 56,
) -> Path:
    """Render a crisp 3-panel README/presentation animated GIF for a confirmed bolide.

    Panels:
      1. Full aligned Jupiter disk with animated targeting box & reticle
      2. Zoomed background-subtracted residual showing the bolide erupting
      3. Live animated Aperture SNR light curve with sweeping playhead & physics readout
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load only the window around the candidate (or full clip if short enough)
    if result.num_frames <= max_frames:
        f_lo, f_hi = 0, result.num_frames
    else:
        f_lo = max(0, min(candidate.blink_frames[0], candidate.start_frame - 16))
        f_hi = min(result.num_frames, max(candidate.blink_frames[-1] + 1, candidate.end_frame + 12))
        if f_hi - f_lo > max_frames:
            center_f = candidate.peak_frame
            f_lo = max(0, center_f - max_frames // 2)
            f_hi = min(result.num_frames, f_lo + max_frames)

    with open_video(video_path, default_fps=result.fps) as stream:
        raw_chunk, ts_chunk = stream.read_chunk(f_lo, f_hi)

    aligned_seq, _, _ = align_planet_frames(
        raw_chunk, reference_template=result.median_image, backend="cpu"
    )
    n_k, h, w = aligned_seq.shape

    # Tight square crop around Jupiter's illuminated disk
    ys, xs = np.nonzero(result.disk_mask)
    if len(ys) > 0:
        cy_d = int(round(0.5 * (int(ys.min()) + int(ys.max()))))
        cx_d = int(round(0.5 * (int(xs.min()) + int(xs.max()))))
        rad_d = int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.62)
    else:
        cy_d, cx_d, rad_d = h // 2, w // 2, min(h, w) // 2

    y0 = max(0, cy_d - rad_d)
    y1 = min(h, cy_d + rad_d)
    x0 = max(0, cx_d - rad_d)
    x1 = min(w, cx_d + rad_d)
    disk_crop = aligned_seq[:, y0:y1, x0:x1]

    # Map blink residual sequence onto frame index for exact sync
    blink_res_map = {
        f_idx: candidate.blink_residual[k] for k, f_idx in enumerate(candidate.blink_frames)
    }
    blank_res = np.zeros_like(candidate.peak_patch)

    # Full light curve arrays
    lc_t = np.asarray(candidate.lightcurve_time_sec, dtype=np.float64)
    lc_snr = np.asarray(candidate.lightcurve_snr, dtype=np.float64)

    # Color limits
    d_vmin = float(np.percentile(disk_crop, 2))
    d_vmax = max(float(np.percentile(disk_crop, 99.7)), d_vmin + 10.0)
    r_vmax = max(float(np.percentile(np.abs(candidate.blink_residual), 99.8)), 10.0)
    r_vmin = -0.25 * r_vmax

    # Candidate position inside cropped disk coordinates
    cx_rel = candidate.x - x0
    cy_rel = candidate.y - y0

    header_text = title or "jupiter-flash-detector — Automated Bolide Detection"
    if subtitle is None and candidate.physics is not None and candidate.physics.peak_apparent_mag is not None:
        p = candidate.physics
        subtitle = (
            f"Peak t={candidate.peak_time_sec:.2f}s (frame {candidate.peak_frame})  |  "
            f"Dur={candidate.duration_sec:.2f}s  |  PSF σ={candidate.psf_sigma_px:.2f}px  |  "
            f"Est: m_V≈{p.peak_apparent_mag:.1f} · ~{p.kinetic_energy_kt_tnt:.0f} kt TNT · "
            f"D≈{p.impactor_diameter_m:.1f} m · |Lat|≈{abs(p.planetographic_lat_deg):.1f}°"
        )

    pil_frames: list[Image.Image] = []
    plt.style.use("dark_background")

    for k in range(n_k):
        f_num = f_lo + k
        t_now = float(ts_chunk[k])
        is_active = candidate.start_frame <= f_num <= candidate.end_frame
        is_peak = abs(f_num - candidate.peak_frame) <= 1

        fig = plt.figure(figsize=(10.2, 3.85), dpi=96, facecolor="#0d1117")
        gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.45], wspace=0.22)
        fig.subplots_adjust(left=0.03, right=0.97, top=0.80, bottom=0.19)

        # Panel 1: Full aligned Jupiter disk
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.set_facecolor("#0d1117")
        ax1.imshow(disk_crop[k], cmap="copper", origin="lower", vmin=d_vmin, vmax=d_vmax)
        box_color = "#fde047" if is_peak else ("#2ee082" if is_active else "#38bdf8")
        box_lw = 2.0 if is_active else 1.2
        ax1.add_patch(
            Circle((cx_rel, cy_rel), radius=18, fill=False, edgecolor=box_color, lw=box_lw)
        )
        ax1.set_title("Aligned Jupiter Disk", fontsize=10, color="#e6edf3", pad=6)
        ax1.set_xticks([])
        ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_edgecolor("#30363d")

        # Panel 2: Zoomed residual patch
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.set_facecolor("#0d1117")
        res_patch = blink_res_map.get(f_num, blank_res)
        ax2.imshow(
            res_patch, cmap="inferno", origin="lower", vmin=r_vmin, vmax=r_vmax, interpolation="nearest"
        )
        ph, pw = res_patch.shape
        ax2.plot([pw / 2 - 4, pw / 2 - 2], [ph / 2, ph / 2], color=box_color, lw=1.2)
        ax2.plot([pw / 2 + 2, pw / 2 + 4], [ph / 2, ph / 2], color=box_color, lw=1.2)
        ax2.plot([pw / 2, pw / 2], [ph / 2 - 4, ph / 2 - 2], color=box_color, lw=1.2)
        ax2.plot([pw / 2, pw / 2], [ph / 2 + 2, ph / 2 + 4], color=box_color, lw=1.2)
        badge = "  ● IMPACT FLASH" if is_active else ""
        ax2.set_title(
            f"Zoomed Residual{badge}",
            fontsize=10,
            color="#2ee082" if is_active else "#e6edf3",
            fontweight="bold" if is_active else "normal",
            pad=6,
        )
        ax2.set_xticks([])
        ax2.set_yticks([])
        for sp in ax2.spines.values():
            sp.set_edgecolor(box_color if is_active else "#30363d")
            sp.set_linewidth(2.0 if is_active else 1.0)

        # Panel 3: Animated Aperture SNR light curve
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.set_facecolor("#161b22")
        ax3.plot(lc_t, lc_snr, color="#30363d", lw=1.2)
        mask_so_far = lc_t <= t_now + 1e-6
        ax3.plot(lc_t[mask_so_far], lc_snr[mask_so_far], color="#38bdf8", lw=2.0)
        ax3.axhline(3.0, color="#6e7681", ls=":", lw=1.0)

        t_start = candidate.peak_time_sec - (candidate.peak_frame - candidate.start_frame) / result.fps
        t_end = candidate.peak_time_sec + (candidate.end_frame - candidate.peak_frame) / result.fps
        ax3.axvspan(t_start, t_end, color="#2ee082", alpha=0.16)
        ax3.axvline(t_now, color=box_color, lw=1.6, ls="--")

        # Current point dot
        cur_idx = int(np.argmin(np.abs(lc_t - t_now)))
        ax3.scatter([lc_t[cur_idx]], [lc_snr[cur_idx]], color=box_color, s=36, zorder=5)

        ax3.set_xlim(float(lc_t[0]), float(lc_t[-1]))
        y_top = max(float(np.max(lc_snr)) * 1.18, 6.0)
        ax3.set_ylim(min(float(np.min(lc_snr)) - 0.8, -2.0), y_top)
        ax3.set_xlabel("Time (s)", fontsize=9, color="#8b949e")
        ax3.set_ylabel("Aperture SNR (σ)", fontsize=9, color="#8b949e")
        ax3.set_title(
            f"Light Curve — t = {t_now:.2f}s (frame {f_num})",
            fontsize=10,
            color="#e6edf3",
            pad=6,
        )
        ax3.tick_params(colors="#8b949e", labelsize=8)
        ax3.grid(color="#30363d", alpha=0.45)

        fig.suptitle(header_text, fontsize=12.5, fontweight="bold", color="#f0f6fc", y=0.95)
        if subtitle:
            fig.text(0.5, 0.04, subtitle, ha="center", va="center", fontsize=8.8, color="#93c5fd")

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        pil_frames.append(Image.fromarray(rgba[..., :3]).convert("P", palette=Image.Palette.ADAPTIVE, colors=160))
        plt.close(fig)

    # Pause slightly longer on peak flash frames for visual impact
    durations = [
        frame_duration_ms * 2 if abs((f_lo + k) - candidate.peak_frame) <= 1 else frame_duration_ms
        for k in range(len(pil_frames))
    ]
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    plt.style.use("default")
    return out_path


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
                chrom_s = ""
                if c.chromatic is not None and c.chromatic.blackbody_temp_k is not None:
                    chrom_s = f" | T_eff≈{c.chromatic.blackbody_temp_k:.0f}K"
                meta += (
                    f"\nEst. Physics: m_V≈{p.peak_apparent_mag:.1f} | "
                    f"E_kin≈{p.kinetic_energy_kt_tnt:.1f} kt TNT ({p.optical_energy_gj:.0f} GJ opt) | "
                    f"D≈{p.impactor_diameter_m:.1f} m | Lat={lat_s}, {lon_s}{chrom_s}"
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


def save_showcase_gif(
    video_path: str | Path,
    result: ScanResult,
    candidate: FlashCandidate,
    output_path: str | Path,
    *,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    frame_duration_ms: int = 95,
    max_frames: int = 56,
) -> Path:
    """Render a crisp 3-panel README/presentation animated GIF for a confirmed bolide.

    Panels:
      1. Full aligned Jupiter disk with animated targeting box & reticle
      2. Zoomed background-subtracted residual showing the bolide erupting
      3. Live animated Aperture SNR light curve with sweeping playhead & physics readout
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load only the window around the candidate (or full clip if short enough)
    if result.num_frames <= max_frames:
        f_lo, f_hi = 0, result.num_frames
    else:
        f_lo = max(0, min(candidate.blink_frames[0], candidate.start_frame - 16))
        f_hi = min(result.num_frames, max(candidate.blink_frames[-1] + 1, candidate.end_frame + 12))
        if f_hi - f_lo > max_frames:
            center_f = candidate.peak_frame
            f_lo = max(0, center_f - max_frames // 2)
            f_hi = min(result.num_frames, f_lo + max_frames)

    with open_video(video_path, default_fps=result.fps) as stream:
        raw_chunk, ts_chunk = stream.read_chunk(f_lo, f_hi)

    aligned_seq, _, _ = align_planet_frames(
        raw_chunk, reference_template=result.median_image, backend="cpu"
    )
    n_k, h, w = aligned_seq.shape

    # Tight square crop around Jupiter's illuminated disk
    ys, xs = np.nonzero(result.disk_mask)
    if len(ys) > 0:
        cy_d = int(round(0.5 * (int(ys.min()) + int(ys.max()))))
        cx_d = int(round(0.5 * (int(xs.min()) + int(xs.max()))))
        rad_d = int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.62)
    else:
        cy_d, cx_d, rad_d = h // 2, w // 2, min(h, w) // 2

    y0 = max(0, cy_d - rad_d)
    y1 = min(h, cy_d + rad_d)
    x0 = max(0, cx_d - rad_d)
    x1 = min(w, cx_d + rad_d)
    disk_crop = aligned_seq[:, y0:y1, x0:x1]

    # Map blink residual sequence onto frame index for exact sync
    blink_res_map = {
        f_idx: candidate.blink_residual[k] for k, f_idx in enumerate(candidate.blink_frames)
    }
    blank_res = np.zeros_like(candidate.peak_patch)

    # Full light curve arrays
    lc_t = np.asarray(candidate.lightcurve_time_sec, dtype=np.float64)
    lc_snr = np.asarray(candidate.lightcurve_snr, dtype=np.float64)

    # Color limits
    d_vmin = float(np.percentile(disk_crop, 2))
    d_vmax = max(float(np.percentile(disk_crop, 99.7)), d_vmin + 10.0)
    r_vmax = max(float(np.percentile(np.abs(candidate.blink_residual), 99.8)), 10.0)
    r_vmin = -0.25 * r_vmax

    # Candidate position inside cropped disk coordinates
    cx_rel = candidate.x - x0
    cy_rel = candidate.y - y0

    header_text = title or "jupiter-flash-detector — Automated Bolide Detection"
    if subtitle is None and candidate.physics is not None and candidate.physics.peak_apparent_mag is not None:
        p = candidate.physics
        subtitle = (
            f"Peak t={candidate.peak_time_sec:.2f}s (frame {candidate.peak_frame})  |  "
            f"Dur={candidate.duration_sec:.2f}s  |  PSF σ={candidate.psf_sigma_px:.2f}px  |  "
            f"Est: m_V≈{p.peak_apparent_mag:.1f} · ~{p.kinetic_energy_kt_tnt:.0f} kt TNT · "
            f"D≈{p.impactor_diameter_m:.1f} m · |Lat|≈{abs(p.planetographic_lat_deg):.1f}°"
        )

    pil_frames: list[Image.Image] = []
    plt.style.use("dark_background")

    for k in range(n_k):
        f_num = f_lo + k
        t_now = float(ts_chunk[k])
        is_active = candidate.start_frame <= f_num <= candidate.end_frame
        is_peak = abs(f_num - candidate.peak_frame) <= 1

        fig = plt.figure(figsize=(10.2, 3.85), dpi=96, facecolor="#0d1117")
        gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.45], wspace=0.22)
        fig.subplots_adjust(left=0.03, right=0.97, top=0.80, bottom=0.19)

        # Panel 1: Full aligned Jupiter disk
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.set_facecolor("#0d1117")
        ax1.imshow(disk_crop[k], cmap="copper", origin="lower", vmin=d_vmin, vmax=d_vmax)
        box_color = "#fde047" if is_peak else ("#2ee082" if is_active else "#38bdf8")
        box_lw = 2.0 if is_active else 1.2
        ax1.add_patch(
            Circle((cx_rel, cy_rel), radius=18, fill=False, edgecolor=box_color, lw=box_lw)
        )
        ax1.set_title("Aligned Jupiter Disk", fontsize=10, color="#e6edf3", pad=6)
        ax1.set_xticks([])
        ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_edgecolor("#30363d")

        # Panel 2: Zoomed residual patch
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.set_facecolor("#0d1117")
        res_patch = blink_res_map.get(f_num, blank_res)
        ax2.imshow(
            res_patch, cmap="inferno", origin="lower", vmin=r_vmin, vmax=r_vmax, interpolation="nearest"
        )
        ph, pw = res_patch.shape
        ax2.plot([pw / 2 - 4, pw / 2 - 2], [ph / 2, ph / 2], color=box_color, lw=1.2)
        ax2.plot([pw / 2 + 2, pw / 2 + 4], [ph / 2, ph / 2], color=box_color, lw=1.2)
        ax2.plot([pw / 2, pw / 2], [ph / 2 - 4, ph / 2 - 2], color=box_color, lw=1.2)
        ax2.plot([pw / 2, pw / 2], [ph / 2 + 2, ph / 2 + 4], color=box_color, lw=1.2)
        badge = "  ● IMPACT FLASH" if is_active else ""
        ax2.set_title(
            f"Zoomed Residual{badge}",
            fontsize=10,
            color="#2ee082" if is_active else "#e6edf3",
            fontweight="bold" if is_active else "normal",
            pad=6,
        )
        ax2.set_xticks([])
        ax2.set_yticks([])
        for sp in ax2.spines.values():
            sp.set_edgecolor(box_color if is_active else "#30363d")
            sp.set_linewidth(2.0 if is_active else 1.0)

        # Panel 3: Animated Aperture SNR light curve
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.set_facecolor("#161b22")
        ax3.plot(lc_t, lc_snr, color="#30363d", lw=1.2)
        mask_so_far = lc_t <= t_now + 1e-6
        ax3.plot(lc_t[mask_so_far], lc_snr[mask_so_far], color="#38bdf8", lw=2.0)
        ax3.axhline(3.0, color="#6e7681", ls=":", lw=1.0)

        t_start = candidate.peak_time_sec - (candidate.peak_frame - candidate.start_frame) / result.fps
        t_end = candidate.peak_time_sec + (candidate.end_frame - candidate.peak_frame) / result.fps
        ax3.axvspan(t_start, t_end, color="#2ee082", alpha=0.16)
        ax3.axvline(t_now, color=box_color, lw=1.6, ls="--")

        # Current point dot
        cur_idx = int(np.argmin(np.abs(lc_t - t_now)))
        ax3.scatter([lc_t[cur_idx]], [lc_snr[cur_idx]], color=box_color, s=36, zorder=5)

        ax3.set_xlim(float(lc_t[0]), float(lc_t[-1]))
        y_top = max(float(np.max(lc_snr)) * 1.18, 6.0)
        ax3.set_ylim(min(float(np.min(lc_snr)) - 0.8, -2.0), y_top)
        ax3.set_xlabel("Time (s)", fontsize=9, color="#8b949e")
        ax3.set_ylabel("Aperture SNR (σ)", fontsize=9, color="#8b949e")
        ax3.set_title(
            f"Light Curve — t = {t_now:.2f}s (frame {f_num})",
            fontsize=10,
            color="#e6edf3",
            pad=6,
        )
        ax3.tick_params(colors="#8b949e", labelsize=8)
        ax3.grid(color="#30363d", alpha=0.45)

        fig.suptitle(header_text, fontsize=12.5, fontweight="bold", color="#f0f6fc", y=0.95)
        if subtitle:
            fig.text(0.5, 0.04, subtitle, ha="center", va="center", fontsize=8.8, color="#93c5fd")

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        pil_frames.append(Image.fromarray(rgba[..., :3]).convert("P", palette=Image.Palette.ADAPTIVE, colors=160))
        plt.close(fig)

    # Pause slightly longer on peak flash frames for visual impact
    durations = [
        frame_duration_ms * 2 if abs((f_lo + k) - candidate.peak_frame) <= 1 else frame_duration_ms
        for k in range(len(pil_frames))
    ]
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    plt.style.use("default")
    return out_path
