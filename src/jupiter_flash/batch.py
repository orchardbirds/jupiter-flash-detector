"""Overnight batch directory scanner, DeTeCt/PVOL monitoring logs, and HTML night report."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import html
import json
from pathlib import Path
import time
from typing import Callable, Optional

from jupiter_flash import __version__
from jupiter_flash.detector import DetectorConfig, scan_file
from jupiter_flash.visualize import save_candidate_blink_gifs, save_diagnostic_plots

SUPPORTED_EXTENSIONS = {".ser", ".avi", ".mp4", ".mov", ".mkv", ".ogv", ".webm"}


@dataclass
class BatchFileEntry:
    filename: str
    relative_path: str
    file_size_bytes: int
    mtime_ns: int
    utc_start: str
    utc_end: str
    duration_sec: float
    monitored_sec: float
    frames_total: int
    frames_analyzed: int
    frames_dropped_quality: int
    fps: float
    backend: str
    elapsed_sec: float
    confirmed_count: int
    rejected_count: int
    observer: str
    instrument: str
    telescope: str
    mag_limit_50: Optional[float]
    min_diameter_m_50: Optional[float]
    min_energy_kt_50: Optional[float]
    mean_dewarp_px: float
    confirmed_candidates: list[dict]
    differential_map_rel: str
    candidates_report_rel: str
    blink_gifs_rel: dict[str, str]  # str(candidate_id) -> relative gif path


@dataclass
class BatchSummary:
    input_dir: str
    output_dir: str
    generated_utc: str
    files_total: int
    files_scanned_now: int
    files_resumed: int
    total_monitored_sec: float
    total_frames_analyzed: int
    total_frames_dropped_quality: int
    total_confirmed_bolides: int
    total_rejected_candidates: int
    pvol_csv_path: str
    pvol_txt_path: str
    html_report_path: str
    entries: list[BatchFileEntry]


def _fmt_utc(dt: Optional[datetime]) -> str:
    if dt is None:
        return ""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def discover_video_files(input_dir: str | Path) -> list[Path]:
    """Recursively discover supported planetary video files sorted deterministically."""
    root = Path(input_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {root}")
    found = [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and not p.name.startswith(".")
    ]
    found.sort(key=lambda p: str(p.relative_to(root)))
    return found


def _write_pvol_csv(entries: list[BatchFileEntry], csv_path: Path) -> None:
    fieldnames = [
        "filename",
        "relative_path",
        "utc_start",
        "utc_end",
        "duration_sec",
        "monitored_sec",
        "frames_total",
        "frames_analyzed",
        "frames_dropped_quality",
        "fps",
        "confirmed_bolides",
        "rejected_candidates",
        "mag_limit_50",
        "min_energy_kt_50",
        "min_diameter_m_50",
        "mean_dewarp_px",
        "observer",
        "instrument",
        "telescope",
        "backend",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for e in entries:
            writer.writerow(
                {
                    "filename": e.filename,
                    "relative_path": e.relative_path,
                    "utc_start": e.utc_start,
                    "utc_end": e.utc_end,
                    "duration_sec": f"{e.duration_sec:.2f}",
                    "monitored_sec": f"{e.monitored_sec:.2f}",
                    "frames_total": e.frames_total,
                    "frames_analyzed": e.frames_analyzed,
                    "frames_dropped_quality": e.frames_dropped_quality,
                    "fps": f"{e.fps:.2f}",
                    "confirmed_bolides": e.confirmed_count,
                    "rejected_candidates": e.rejected_count,
                    "mag_limit_50": f"{e.mag_limit_50:.2f}" if e.mag_limit_50 is not None else "",
                    "min_energy_kt_50": f"{e.min_energy_kt_50:.2f}" if e.min_energy_kt_50 is not None else "",
                    "min_diameter_m_50": f"{e.min_diameter_m_50:.2f}" if e.min_diameter_m_50 is not None else "",
                    "mean_dewarp_px": f"{e.mean_dewarp_px:.2f}",
                    "observer": e.observer,
                    "instrument": e.instrument,
                    "telescope": e.telescope,
                    "backend": e.backend,
                }
            )


def _write_pvol_txt(summary: BatchSummary, txt_path: Path) -> None:
    """Write a DeTeCt/PVOL-style human-readable observing & impact-monitoring log."""
    lines = [
        "======================================================================",
        f"Jupiter Impact-Flash Monitoring Log (jupiter-flash-detector v{__version__})",
        "Compatible with DeTeCt / PVOL Jupiter impact-rate statistical reporting",
        "======================================================================",
        f"Generated UTC:          {summary.generated_utc}",
        f"Source directory:       {summary.input_dir}",
        f"Videos monitored:       {summary.files_total}",
        f"Net monitored time:     {summary.total_monitored_sec:.1f} s "
        f"({summary.total_monitored_sec / 60.0:.2f} min)",
        f"Frames analyzed:        {summary.total_frames_analyzed} "
        f"(quality-dropped: {summary.total_frames_dropped_quality})",
        f"Confirmed candidates:   {summary.total_confirmed_bolides}",
        f"Rejected false alarms:  {summary.total_rejected_candidates}",
        "",
        "--- Per-Capture Monitoring Intervals (including null detections) ---",
    ]
    for e in summary.entries:
        status = f"{e.confirmed_count} BOLIDE CANDIDATE(S)" if e.confirmed_count > 0 else "No impact detected"
        limit_str = (
            f" | 50% limit: m_V={e.mag_limit_50:.1f} (D_min={e.min_diameter_m_50:.1f}m)"
            if e.mag_limit_50 is not None and e.min_diameter_m_50 is not None
            else ""
        )
        lines.append(
            f"* {e.relative_path} | UTC {e.utc_start or 'N/A'} -> {e.utc_end or 'N/A'} | "
            f"monitored={e.monitored_sec:.1f}s ({e.frames_analyzed}/{e.frames_total}f @ {e.fps:.1f}fps)"
            f"{limit_str} | {status}"
        )
        for c in e.confirmed_candidates:
            peak_utc_str = ""
            if e.utc_start:
                try:
                    t0 = datetime.fromisoformat(e.utc_start.replace("Z", "+00:00"))
                    peak_utc_str = " UTC=" + _fmt_utc(t0 + timedelta(seconds=float(c["peak_time_sec"])))
                except ValueError:
                    pass
            phys = c.get("physics") or {}
            phys_str = ""
            if phys.get("peak_apparent_mag") is not None:
                phys_str = (
                    f" | m_V≈{phys['peak_apparent_mag']:.1f} | "
                    f"E_kin≈{phys['kinetic_energy_kt_tnt']:.1f} kt TNT | "
                    f"D≈{phys['impactor_diameter_m']:.1f}m | "
                    f"Lat={phys['planetographic_lat_deg']:+.1f}°, CM{phys['cm_offset_lon_deg']:+.1f}°"
                )
            chrom = c.get("chromatic") or {}
            if chrom.get("blackbody_temp_k") is not None:
                phys_str += (
                    f" | T_eff≈{chrom['blackbody_temp_k']:.0f}K "
                    f"(RGB SNR {chrom['snr_r']:.1f}/{chrom['snr_g']:.1f}/{chrom['snr_b']:.1f}σ)"
                )
            lines.append(
                f"    -> Candidate #{c['candidate_id']}: t={c['peak_time_sec']:.2f}s "
                f"(frame {c['peak_frame']}){peak_utc_str} | "
                f"offset=({c['planet_dx']:+.1f}, {c['planet_dy']:+.1f})px | "
                f"MF_SNR={c['peak_mf_snr']:.1f}σ | dur={c['duration_sec']:.2f}s | "
                f"PSF_σ={c['psf_sigma_px']:.2f}px{phys_str}"
            )
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_html_report(summary: BatchSummary, html_path: Path) -> None:
    """Write a standalone dark-mode HTML night report with embedded blink GIFs & maps."""
    cards_html: list[str] = []
    for e in summary.entries:
        badge_cls = "badge-hit" if e.confirmed_count > 0 else "badge-clear"
        badge_text = (
            f"{e.confirmed_count} CONFIRMED BOLIDE"
            if e.confirmed_count == 1
            else (
                f"{e.confirmed_count} CONFIRMED BOLIDES"
                if e.confirmed_count > 1
                else "CLEAR (0 IMPACTS)"
            )
        )

        gif_blocks: list[str] = []
        for c in e.confirmed_candidates:
            cid = str(c["candidate_id"])
            gif_rel = e.blink_gifs_rel.get(cid, "")
            gif_img = (
                f'<img class="blink-gif" src="{html.escape(gif_rel)}" alt="Blink GIF #{cid}" />'
                if gif_rel
                else ""
            )
            phys = c.get("physics") or {}
            phys_line = ""
            chrom = c.get("chromatic") or {}
            chrom_line = ""
            if chrom.get("blackbody_temp_k") is not None:
                chrom_line = (
                    f" &middot; Blackbody T<sub>eff</sub> &approx; {chrom['blackbody_temp_k']:.0f} K "
                    f"(RGB SNR {chrom['snr_r']:.1f}/{chrom['snr_g']:.1f}/{chrom['snr_b']:.1f}&sigma;)"
                )
            if phys.get("peak_apparent_mag") is not None:
                phys_line = (
                    f"<br/><span style='color:#9dd9ff'>"
                    f"Est. Physics: m<sub>V</sub> &approx; {phys['peak_apparent_mag']:.1f} | "
                    f"E<sub>kin</sub> &approx; {phys['kinetic_energy_kt_tnt']:.1f} kt TNT "
                    f"({phys['optical_energy_gj']:.0f} GJ optical) | "
                    f"Diameter &approx; {phys['impactor_diameter_m']:.1f} m | "
                    f"Jupiter Lat {phys['planetographic_lat_deg']:+.1f}&deg;, "
                    f"CM{phys['cm_offset_lon_deg']:+.1f}&deg;{chrom_line}</span>"
                )
            gif_blocks.append(
                f"""
                <div class="cand-box">
                  <div class="cand-meta">
                    <strong>Bolide Candidate #{cid}</strong> &mdash;
                    t = {c['peak_time_sec']:.2f}s (frame {c['peak_frame']}) |
                    MF SNR = <strong>{c['peak_mf_snr']:.1f}&sigma;</strong> |
                    Duration = {c['duration_frames']}f ({c['duration_sec']:.2f}s) |
                    PSF &sigma; = {c['psf_sigma_px']:.2f}px |
                    Drift = {c['centroid_drift_px']:.1f}px |
                    Offset = ({c['planet_dx']:+.1f}, {c['planet_dy']:+.1f})px{phys_line}
                  </div>
                  {gif_img}
                </div>
                """
            )

        diff_img = (
            f'<img class="diff-map" src="{html.escape(e.differential_map_rel)}" alt="Differential Map" />'
            if e.differential_map_rel
            else ""
        )
        cand_report_link = (
            f' &middot; <a href="{html.escape(e.candidates_report_rel)}">Candidate Light Curves PNG</a>'
            if e.candidates_report_rel
            else ""
        )

        limit_badge = (
            f" &middot; 50% limit: <strong>m<sub>V</sub>={e.mag_limit_50:.1f}</strong> "
            f"(D<sub>min</sub>={e.min_diameter_m_50:.1f} m)"
            if e.mag_limit_50 is not None and e.min_diameter_m_50 is not None
            else ""
        )
        cards_html.append(
            f"""
            <section class="file-card">
              <div class="file-header">
                <div>
                  <h2>{html.escape(e.relative_path)}</h2>
                  <p class="sub">
                    UTC: {html.escape(e.utc_start or 'N/A')} &rarr; {html.escape(e.utc_end or 'N/A')} &middot;
                    Monitored: <strong>{e.monitored_sec:.1f}s</strong> ({e.frames_analyzed}/{e.frames_total} frames, {e.frames_dropped_quality} dropped) &middot;
                    {e.fps:.1f} fps &middot; backend: {html.escape(e.backend)}{limit_badge}{cand_report_link}
                  </p>
                </div>
                <span class="badge {badge_cls}">{badge_text}</span>
              </div>
              {''.join(gif_blocks)}
              {diff_img}
            </section>
            """
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Jupiter Impact-Flash Night Report</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0f1218; --card: #171c26; --border: #283042;
      --text: #e6ecf5; --muted: #9aa7bd; --green: #2ee082; --blue: #58a6ff;
    }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
      background: var(--bg); color: var(--text); margin: 0; padding: 28px; line-height: 1.45; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 26px; }}
    .sub {{ color: var(--muted); font-size: 13px; margin: 4px 0 0; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 20px 0 28px; }}
    .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
    .kpi .label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
    .file-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 20px; }}
    .file-header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 14px; }}
    .file-header h2 {{ margin: 0; font-size: 18px; }}
    .badge {{ padding: 5px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; white-space: nowrap; }}
    .badge-hit {{ background: rgba(46, 224, 130, 0.16); color: var(--green); border: 1px solid rgba(46, 224, 130, 0.45); }}
    .badge-clear {{ background: rgba(154, 167, 189, 0.12); color: var(--muted); border: 1px solid var(--border); }}
    .cand-box {{ background: #10141c; border: 1px solid #263547; border-radius: 8px; padding: 12px; margin-bottom: 14px; }}
    .cand-meta {{ font-size: 13px; margin-bottom: 10px; color: #d5e3f7; }}
    .blink-gif {{ max-width: 100%; border-radius: 6px; image-rendering: pixelated; }}
    .diff-map {{ width: 100%; border-radius: 8px; margin-top: 6px; border: 1px solid var(--border); }}
    a {{ color: var(--blue); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Jupiter Impact-Flash Night Summary</h1>
    <p class="sub">
      Generated {html.escape(summary.generated_utc)} &middot; Source: <code>{html.escape(summary.input_dir)}</code> &middot;
      <a href="pvol_monitoring_log.csv">PVOL CSV Log</a> &middot;
      <a href="pvol_monitoring_log.txt">DeTeCt/PVOL Text Log</a> &middot;
      <a href="batch_summary.json">JSON Summary</a>
    </p>
    <div class="kpis">
      <div class="kpi"><div class="label">Videos Monitored</div><div class="val">{summary.files_total}</div></div>
      <div class="kpi"><div class="label">Net Monitored Time</div><div class="val">{summary.total_monitored_sec / 60.0:.2f} min</div></div>
      <div class="kpi"><div class="label">Confirmed Bolides</div><div class="val" style="color: var(--green)">{summary.total_confirmed_bolides}</div></div>
      <div class="kpi"><div class="label">Rejected Artifacts</div><div class="val">{summary.total_rejected_candidates}</div></div>
      <div class="kpi"><div class="label">Quality-Dropped Frames</div><div class="val">{summary.total_frames_dropped_quality}</div></div>
    </div>
    {''.join(cards_html)}
  </div>
</body>
</html>
"""
    html_path.write_text(doc, encoding="utf-8")


def scan_directory(
    input_dir: str | Path,
    out_dir: str | Path,
    *,
    config: Optional[DetectorConfig] = None,
    default_fps: float = 30.0,
    resume: bool = True,
    gif_include_rejected: bool = False,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> BatchSummary:
    """Batch-scan a directory of .ser/.avi captures with resume, blink GIFs, PVOL logs, and HTML."""
    in_root = Path(input_dir).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cfg = config or DetectorConfig()

    videos = discover_video_files(in_root)
    summary_json_path = out_root / "batch_summary.json"

    # Load previous entries for resume support
    cached_by_rel: dict[str, BatchFileEntry] = {}
    if resume and summary_json_path.exists():
        try:
            prev = json.loads(summary_json_path.read_text(encoding="utf-8"))
            for item in prev.get("entries", []):
                entry = BatchFileEntry(**item)
                cached_by_rel[entry.relative_path] = entry
        except Exception:
            cached_by_rel = {}

    entries: list[BatchFileEntry] = []
    scanned_now = 0
    resumed_count = 0

    for idx, vid_path in enumerate(videos):
        rel_str = str(vid_path.relative_to(in_root))
        if on_progress is not None:
            on_progress(idx, len(videos), f"Scanning {rel_str} ({idx + 1}/{len(videos)})...")
        stat = vid_path.stat()

        cached = cached_by_rel.get(rel_str)
        if (
            resume
            and cached is not None
            and cached.file_size_bytes == stat.st_size
            and cached.mtime_ns == stat.st_mtime_ns
        ):
            entries.append(cached)
            resumed_count += 1
            continue

        safe_slug = rel_str.replace("/", "__").replace("\\", "__")
        file_out_dir = out_root / "files" / Path(safe_slug).stem
        file_out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        result = scan_file(vid_path, config=cfg, default_fps=default_fps)
        dt = time.perf_counter() - t0
        scanned_now += 1

        plots = save_diagnostic_plots(result, file_out_dir)
        gifs = save_candidate_blink_gifs(
            result, file_out_dir, include_rejected=gif_include_rejected
        )

        # Save per-file JSON report too
        (file_out_dir / "scan_report.json").write_text(
            json.dumps(
                {
                    "input": str(vid_path),
                    "num_frames": result.num_frames,
                    "frames_analyzed": result.frames_analyzed,
                    "frames_dropped_quality": result.frames_dropped_quality,
                    "fps": result.fps,
                    "backend": result.backend_used,
                    "background_mode": result.background_mode,
                    "mean_dewarp_px": result.mean_dewarp_px,
                    "sensitivity": asdict(result.sensitivity) if result.sensitivity else None,
                    "elapsed_sec": round(dt, 3),
                    "confirmed_count": len(result.confirmed_bolides),
                    "rejected_count": len(result.rejected_candidates),
                    "candidates": [c.to_summary_dict() for c in result.candidates],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        diff_rel = ""
        cand_rel = ""
        for p in plots:
            if p.name == "differential_map.png":
                diff_rel = str(p.relative_to(out_root))
            elif p.name == "candidates_report.png":
                cand_rel = str(p.relative_to(out_root))

        gifs_rel = {str(cid): str(gp.relative_to(out_root)) for cid, gp in gifs.items()}

        entry = BatchFileEntry(
            filename=vid_path.name,
            relative_path=rel_str,
            file_size_bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            utc_start=_fmt_utc(result.start_time_utc),
            utc_end=_fmt_utc(result.end_time_utc),
            duration_sec=result.num_frames / max(result.fps, 1e-6),
            monitored_sec=result.monitored_duration_sec,
            frames_total=result.num_frames,
            frames_analyzed=result.frames_analyzed,
            frames_dropped_quality=result.frames_dropped_quality,
            fps=result.fps,
            backend=result.backend_used,
            elapsed_sec=round(dt, 3),
            confirmed_count=len(result.confirmed_bolides),
            rejected_count=len(result.rejected_candidates),
            observer=result.observer,
            instrument=result.instrument,
            telescope=result.telescope,
            mag_limit_50=result.sensitivity.mag_limit_50 if result.sensitivity else None,
            min_diameter_m_50=result.sensitivity.min_impactor_diameter_m_50 if result.sensitivity else None,
            min_energy_kt_50=result.sensitivity.min_kinetic_energy_kt_50 if result.sensitivity else None,
            mean_dewarp_px=result.mean_dewarp_px,
            confirmed_candidates=[c.to_summary_dict() for c in result.confirmed_bolides],
            differential_map_rel=diff_rel,
            candidates_report_rel=cand_rel,
            blink_gifs_rel=gifs_rel,
        )
        entries.append(entry)

    pvol_csv = out_root / "pvol_monitoring_log.csv"
    pvol_txt = out_root / "pvol_monitoring_log.txt"
    html_report = out_root / "index.html"

    summary = BatchSummary(
        input_dir=str(in_root),
        output_dir=str(out_root),
        generated_utc=_fmt_utc(datetime.now(timezone.utc)),
        files_total=len(entries),
        files_scanned_now=scanned_now,
        files_resumed=resumed_count,
        total_monitored_sec=sum(e.monitored_sec for e in entries),
        total_frames_analyzed=sum(e.frames_analyzed for e in entries),
        total_frames_dropped_quality=sum(e.frames_dropped_quality for e in entries),
        total_confirmed_bolides=sum(e.confirmed_count for e in entries),
        total_rejected_candidates=sum(e.rejected_count for e in entries),
        pvol_csv_path=str(pvol_csv),
        pvol_txt_path=str(pvol_txt),
        html_report_path=str(html_report),
        entries=entries,
    )

    _write_pvol_csv(entries, pvol_csv)
    _write_pvol_txt(summary, pvol_txt)
    _write_html_report(summary, html_report)
    summary_json_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    if on_progress is not None:
        on_progress(len(videos), len(videos), "Completed batch scan.")

    return summary
