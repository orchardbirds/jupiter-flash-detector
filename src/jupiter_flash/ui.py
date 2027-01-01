"""Zero-dependency local drag-and-drop web UI for jupiter-flash-detector.

Launch with:
    jupiter-flash ui --port 8765

Features:
- Drag-and-drop upload for .ser, .avi, .mp4, .mov files (streamed directly to disk)
- Direct local path / folder scanning (zero copying for multi-GB FireCapture directories)
- One-click synthetic night demo (Bayer RGGB + clouds + satellite + 2 bolides)
- Live progress bar, Apple Silicon MLX GPU status indicator, interactive blink GIF gallery,
  bolide physics badges, and one-click PVOL CSV/TXT log downloads.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any, Optional
import urllib.parse
import uuid
import webbrowser

from jupiter_flash import __version__
from jupiter_flash.accel import mlx_available, resolve_backend
from jupiter_flash.batch import SUPPORTED_EXTENSIONS, BatchSummary, scan_directory
from jupiter_flash.detector import DetectorConfig
from jupiter_flash.synthetic import generate_synthetic_jupiter


@dataclass
class ScanJob:
    job_id: str
    label: str
    status: str = "queued"  # queued | running | completed | failed
    completed_files: int = 0
    total_files: int = 0
    message: str = "Queued..."
    created_utc: str = ""
    elapsed_sec: float = 0.0
    error: str = ""
    logs: list[str] = field(default_factory=list)
    summary: Optional[dict[str, Any]] = None
    out_dir: str = ""


class JobManager:
    """Thread-safe background job runner for the local web UI."""

    def __init__(self, work_dir: str | Path) -> None:
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, ScanJob] = {}
        self._lock = threading.Lock()

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_utc, reverse=True)
            return [self._serialize(j) for j in ordered[:20]]

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._serialize(job) if job else None

    def get_job_out_dir(self, job_id: str) -> Optional[Path]:
        with self._lock:
            job = self._jobs.get(job_id)
            return Path(job.out_dir) if job and job.out_dir else None

    def _serialize(self, job: ScanJob) -> dict[str, Any]:
        d = asdict(job)
        d.pop("out_dir", None)
        d["pct"] = (
            int(round(100.0 * job.completed_files / job.total_files))
            if job.total_files > 0
            else (100 if job.status == "completed" else 0)
        )
        return d

    def _log(self, job_id: str, msg: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.message = msg
                ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
                job.logs.append(f"[{ts}] {msg}")
                if len(job.logs) > 200:
                    job.logs = job.logs[-200:]

    def start_path_job(
        self,
        target_path: str | Path,
        *,
        config: DetectorConfig,
        gif_all: bool = False,
        resume: bool = False,
    ) -> str:
        target = Path(target_path).expanduser().resolve()
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {target}")

        job_id = uuid.uuid4().hex[:10]
        job_root = self.work_dir / f"job_{job_id}"
        out_dir = job_root / "results"
        out_dir.mkdir(parents=True, exist_ok=True)

        job = ScanJob(
            job_id=job_id,
            label=target.name,
            status="queued",
            created_utc=datetime.now(timezone.utc).isoformat(),
            out_dir=str(out_dir),
        )
        with self._lock:
            self._jobs[job_id] = job

        def _worker() -> None:
            t0 = time.perf_counter()
            try:
                with self._lock:
                    job.status = "running"
                self._log(
                    job_id,
                    f"Starting scan on {target} (backend={resolve_backend(config.backend)}, bg={config.background_mode})",
                )

                # If user pointed at a single file, symlink it into a temp scan dir so scan_directory handles it uniformly
                if target.is_file():
                    if target.suffix.lower() not in SUPPORTED_EXTENSIONS:
                        raise ValueError(f"Unsupported file extension: {target.suffix}")
                    stage_dir = job_root / "single_stage"
                    stage_dir.mkdir(parents=True, exist_ok=True)
                    link_path = stage_dir / target.name
                    if not link_path.exists():
                        link_path.symlink_to(target)
                    scan_root = stage_dir
                else:
                    scan_root = target

                def _progress(done: int, total: int, msg: str) -> None:
                    with self._lock:
                        job.completed_files = done
                        job.total_files = total
                    self._log(job_id, msg)

                summary: BatchSummary = scan_directory(
                    scan_root,
                    out_dir,
                    config=config,
                    resume=resume,
                    gif_include_rejected=gif_all,
                    on_progress=_progress,
                )
                dt = time.perf_counter() - t0
                with self._lock:
                    job.status = "completed"
                    job.elapsed_sec = round(dt, 2)
                    job.completed_files = summary.files_total
                    job.total_files = summary.files_total
                    job.summary = asdict(summary)
                self._log(
                    job_id,
                    f"Done in {dt:.1f}s — {summary.total_confirmed_bolides} confirmed bolide(s), "
                    f"{summary.total_rejected_candidates} rejected artifact(s).",
                )
            except Exception as exc:
                dt = time.perf_counter() - t0
                with self._lock:
                    job.status = "failed"
                    job.elapsed_sec = round(dt, 2)
                    job.error = str(exc)
                self._log(job_id, f"ERROR: {exc}")

        threading.Thread(target=_worker, daemon=True).start()
        return job_id

    def start_demo_job(self, *, config: DetectorConfig, gif_all: bool = False) -> str:
        """Generate a 2-capture synthetic Jupiter night and scan it so users can try the UI in 1 click."""
        job_id = uuid.uuid4().hex[:10]
        job_root = self.work_dir / f"job_{job_id}"
        demo_in = job_root / "demo_night"
        out_dir = job_root / "results"
        demo_in.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        job = ScanJob(
            job_id=job_id,
            label="Synthetic Jupiter Night Demo (2 captures)",
            status="queued",
            total_files=2,
            created_utc=datetime.now(timezone.utc).isoformat(),
            out_dir=str(out_dir),
        )
        with self._lock:
            self._jobs[job_id] = job

        def _worker() -> None:
            t0 = time.perf_counter()
            try:
                with self._lock:
                    job.status = "running"
                t_utc = datetime.now(timezone.utc)
                self._log(job_id, "Generating synthetic Bayer RGGB capture (clouds + satellite + 2 bolides)...")
                generate_synthetic_jupiter(
                    demo_in / "01_jupiter_bayer_impact.ser",
                    num_frames=360,
                    fps=30.0,
                    size=256,
                    seed=42,
                    bayer_rggb=True,
                    inject_cloud_dropout=True,
                    inject_satellite_transit=True,
                    start_time_utc=t_utc,
                    save_manifest=False,
                )
                self._log(job_id, "Generating synthetic null-detection clear capture...")
                generate_synthetic_jupiter(
                    demo_in / "02_jupiter_clear_null.ser",
                    num_frames=240,
                    fps=30.0,
                    size=256,
                    seed=99,
                    inject_bolides=False,
                    start_time_utc=t_utc + timedelta(minutes=2),
                    save_manifest=False,
                )

                def _progress(done: int, total: int, msg: str) -> None:
                    with self._lock:
                        job.completed_files = done
                        job.total_files = total
                    self._log(job_id, msg)

                summary = scan_directory(
                    demo_in,
                    out_dir,
                    config=config,
                    resume=False,
                    gif_include_rejected=gif_all,
                    on_progress=_progress,
                )
                dt = time.perf_counter() - t0
                with self._lock:
                    job.status = "completed"
                    job.elapsed_sec = round(dt, 2)
                    job.completed_files = summary.files_total
                    job.total_files = summary.files_total
                    job.summary = asdict(summary)
                self._log(
                    job_id,
                    f"Demo complete in {dt:.1f}s — {summary.total_confirmed_bolides} confirmed bolide(s).",
                )
            except Exception as exc:
                dt = time.perf_counter() - t0
                with self._lock:
                    job.status = "failed"
                    job.elapsed_sec = round(dt, 2)
                    job.error = str(exc)
                self._log(job_id, f"ERROR: {exc}")

        threading.Thread(target=_worker, daemon=True).start()
        return job_id


_INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Jupiter Impact-Flash Detector — Local Studio</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b0e14; --panel: #131823; --panel-2: #192030; --border: #273248;
      --text: #e8eef7; --muted: #8f9eb8; --green: #2ee082; --amber: #fbbf24;
      --red: #f87171; --blue: #60a5fa; --accent: #38bdf8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif;
      background: radial-gradient(circle at top right, #162036 0%, var(--bg) 50%);
      color: var(--text); min-height: 100vh; padding: 24px; line-height: 1.45;
    }
    .wrap { max-width: 1180px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; margin-bottom: 22px; }
    .brand h1 { margin: 0; font-size: 24px; letter-spacing: -0.02em; }
    .brand p { margin: 3px 0 0; color: var(--muted); font-size: 13px; }
    .pill { display: inline-flex; align-items: center; gap: 7px; padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; border: 1px solid var(--border); background: var(--panel); }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); }
    .dot.cpu { background: var(--amber); }

    .grid-2 { display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; margin-bottom: 16px; }
    @media (max-width: 820px) { .grid-2 { grid-template-columns: 1fr; } }

    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; }
    .card h2 { margin: 0 0 10px; font-size: 15px; font-weight: 700; color: #dbe7fb; }
    .dropzone {
      border: 2px dashed #334566; border-radius: 12px; padding: 28px 18px; text-align: center;
      cursor: pointer; transition: all 0.15s ease; background: rgba(25, 32, 48, 0.55);
    }
    .dropzone:hover, .dropzone.drag { border-color: var(--accent); background: rgba(56, 189, 248, 0.08); }
    .dropzone strong { display: block; font-size: 15px; margin-bottom: 4px; }
    .dropzone span { color: var(--muted); font-size: 12.5px; }

    .row { display: flex; gap: 8px; align-items: center; }
    input[type="text"], input[type="number"], select {
      background: #0e131d; color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 9px 11px; font-size: 13px; width: 100%;
    }
    button {
      background: linear-gradient(180deg, #2563eb, #1d4ed8); color: #fff; border: none;
      border-radius: 8px; padding: 9px 14px; font-size: 13px; font-weight: 600; cursor: pointer;
      white-space: nowrap; transition: opacity 0.15s;
    }
    button:hover { opacity: 0.92; }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    button.secondary { background: var(--panel-2); border: 1px solid var(--border); color: var(--text); }
    button.demo-btn { background: linear-gradient(180deg, #059669, #047857); width: 100%; margin-top: 12px; padding: 10px; }

    .settings-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-top: 8px; }
    .field label { display: block; font-size: 11.5px; color: var(--muted); margin-bottom: 4px; text-transform: uppercase; letter-spacing: 0.04em; }
    .check-row { display: flex; gap: 16px; margin-top: 12px; font-size: 13px; color: #cbd5e1; flex-wrap: wrap; }
    .check-row label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }

    .progress-wrap { margin-top: 16px; display: none; }
    .bar-bg { height: 10px; background: #0e131d; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
    .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--accent), var(--green)); transition: width 0.25s ease; }
    .log-box {
      margin-top: 10px; background: #0a0d13; border: 1px solid var(--border); border-radius: 8px;
      padding: 10px 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
      color: #a7b6d0; max-height: 140px; overflow-y: auto; white-space: pre-wrap;
    }

    #results-section { margin-top: 20px; display: none; }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 14px 0 18px; }
    .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
    .kpi .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi .v { font-size: 22px; font-weight: 700; margin-top: 3px; }
    .exports { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; }
    .exports a {
      display: inline-flex; align-items: center; padding: 7px 12px; border-radius: 8px;
      background: var(--panel-2); border: 1px solid var(--border); color: var(--accent);
      text-decoration: none; font-size: 12.5px; font-weight: 600;
    }
    .exports a:hover { border-color: var(--accent); }

    .file-card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; margin-bottom: 16px; }
    .file-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }
    .file-head h3 { margin: 0; font-size: 16px; }
    .badge { padding: 4px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }
    .badge-hit { background: rgba(46, 224, 130, 0.16); color: var(--green); border: 1px solid rgba(46, 224, 130, 0.45); }
    .badge-clear { background: rgba(143, 158, 184, 0.12); color: var(--muted); border: 1px solid var(--border); }
    .cand-box { background: #0e131d; border: 1px solid #24334b; border-radius: 10px; padding: 12px; margin-bottom: 12px; }
    .cand-title { font-size: 13px; margin-bottom: 6px; }
    .phys { font-size: 12.5px; color: #93c5fd; margin-bottom: 10px; }
    .blink-gif { max-width: 100%; border-radius: 6px; image-rendering: pixelated; border: 1px solid #253047; }
    .diff-img { width: 100%; border-radius: 8px; border: 1px solid var(--border); margin-top: 8px; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="brand">
        <h1>Jupiter Impact-Flash Detector</h1>
        <p>Native Apple Silicon &amp; Python planetary bolide scanner &mdash; <span id="ver">v0.5.0</span></p>
      </div>
      <div class="pill" id="hw-pill"><span class="dot" id="hw-dot"></span><span id="hw-label">Checking hardware...</span></div>
    </header>

    <div class="grid-2">
      <div class="card">
        <h2>1. Drop a Planetary Capture (.ser, .avi, .mp4)</h2>
        <div class="dropzone" id="dropzone">
          <strong>Drop .ser / .avi / .mp4 file here</strong>
          <span>or click to browse &middot; streamed directly to local disk</span>
          <input type="file" id="file-input" accept=".ser,.avi,.mp4,.mov,.mkv" style="display:none" />
        </div>
        <button class="demo-btn" id="demo-btn">Run 2-Capture Synthetic Night Demo (No File Needed)</button>
      </div>

      <div class="card">
        <h2>2. Or Scan a Local Folder / File Path (Zero Copy)</h2>
        <p style="font-size:12.5px; color:var(--muted); margin:0 0 10px;">
          Best for multi-GB FireCapture / SharpCap night folders on your Mac.
        </p>
        <div class="row">
          <input type="text" id="local-path" placeholder="/Users/you/Captures/Jupiter_2027-01-01" />
          <button id="scan-path-btn">Scan Path</button>
        </div>

        <div class="settings-grid" style="margin-top:14px;">
          <div class="field">
            <label>Backend</label>
            <select id="opt-backend">
              <option value="auto" selected>Auto (MLX / CPU)</option>
              <option value="mlx">Apple Silicon MLX</option>
              <option value="cpu">CPU (NumPy/SciPy)</option>
            </select>
          </div>
          <div class="field">
            <label>Background</label>
            <select id="opt-bg">
              <option value="rolling" selected>Rolling (Rotation-Safe)</option>
              <option value="global">Global Median</option>
            </select>
          </div>
          <div class="field">
            <label>Min SNR (&sigma;)</label>
            <input type="number" id="opt-snr" value="6.0" step="0.5" min="3.5" max="20" />
          </div>
        </div>
        <div class="check-row">
          <label><input type="checkbox" id="opt-qgate" checked /> Cloud / seeing quality gate</label>
          <label><input type="checkbox" id="opt-dewarp" /> Non-rigid seeing de-warp</label>
          <label><input type="checkbox" id="opt-gif-all" /> Export blink GIFs for rejected artifacts</label>
        </div>
      </div>
    </div>

    <div class="card progress-wrap" id="progress-wrap">
      <div class="row" style="justify-content:space-between; margin-bottom:8px;">
        <strong id="prog-title">Scanning...</strong>
        <span id="prog-pct" style="font-size:12.5px; color:var(--muted);">0%</span>
      </div>
      <div class="bar-bg"><div class="bar-fill" id="bar-fill"></div></div>
      <div class="log-box" id="log-box"></div>
    </div>

    <section id="results-section">
      <div class="kpis" id="kpis"></div>
      <div class="exports" id="exports"></div>
      <div id="files-list"></div>
    </section>
  </div>

  <script>
    const $ = id => document.getElementById(id);
    let pollTimer = null;

    function getOpts() {
      return {
        backend: $("opt-backend").value,
        bg_mode: $("opt-bg").value,
        min_snr: parseFloat($("opt-snr").value) || 6.0,
        enable_quality_gate: $("opt-qgate").checked,
        enable_dewarp: $("opt-dewarp").checked,
        gif_all: $("opt-gif-all").checked,
      };
    }

    async function loadStatus() {
      const res = await fetch("/api/status");
      const data = await res.json();
      $("ver").textContent = "v" + data.version;
      if (data.mlx_available) {
        $("hw-label").textContent = "Apple Silicon MLX Metal GPU Ready";
        $("hw-dot").className = "dot";
      } else {
        $("hw-label").textContent = "CPU Backend Active (NumPy / SciPy)";
        $("hw-dot").className = "dot cpu";
      }
    }

    function showProgress(title) {
      $("progress-wrap").style.display = "block";
      $("results-section").style.display = "none";
      $("prog-title").textContent = title;
      $("bar-fill").style.width = "5%";
      $("prog-pct").textContent = "Working...";
      $("log-box").textContent = "";
    }

    function startPolling(jobId) {
      if (pollTimer) clearInterval(pollTimer);
      pollTimer = setInterval(async () => {
        const res = await fetch(`/api/jobs/${jobId}`);
        const job = await res.json();
        $("log-box").textContent = (job.logs || []).join("\n");
        $("log-box").scrollTop = $("log-box").scrollHeight;
        const pct = job.status === "completed" ? 100 : Math.max(8, job.pct || 0);
        $("bar-fill").style.width = pct + "%";
        $("prog-pct").textContent = job.status === "running" ? `${job.completed_files}/${job.total_files || "?"} files (${pct}%)` : job.status.toUpperCase();
        $("prog-title").textContent = `${job.label} — ${job.message}`;

        if (job.status === "completed") {
          clearInterval(pollTimer);
          renderSummary(jobId, job.summary);
        } else if (job.status === "failed") {
          clearInterval(pollTimer);
          $("prog-title").textContent = `Scan failed: ${job.error}`;
        }
      }, 500);
    }

    function esc(s) {
      return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
    }

    function renderSummary(jobId, s) {
      $("results-section").style.display = "block";
      $("kpis").innerHTML = `
        <div class="kpi"><div class="k">Videos Monitored</div><div class="v">${s.files_total}</div></div>
        <div class="kpi"><div class="k">Net Monitored Time</div><div class="v">${(s.total_monitored_sec / 60).toFixed(2)} min</div></div>
        <div class="kpi"><div class="k">Confirmed Bolides</div><div class="v" style="color:var(--green)">${s.total_confirmed_bolides}</div></div>
        <div class="kpi"><div class="k">Rejected Artifacts</div><div class="v">${s.total_rejected_candidates}</div></div>
        <div class="kpi"><div class="k">Quality-Dropped Frames</div><div class="v">${s.total_frames_dropped_quality}</div></div>
      `;
      const base = `/artifacts/${jobId}`;
      $("exports").innerHTML = `
        <a href="${base}/pvol_monitoring_log.csv" download>Download PVOL CSV Log</a>
        <a href="${base}/pvol_monitoring_log.txt" target="_blank">View DeTeCt/PVOL Text Log</a>
        <a href="${base}/index.html" target="_blank">Open Standalone Night Report</a>
        <a href="${base}/batch_summary.json" target="_blank">Raw JSON Summary</a>
      `;
      $("files-list").innerHTML = (s.entries || []).map(e => {
        const hit = e.confirmed_count > 0;
        const badge = hit ? `<span class="badge badge-hit">${e.confirmed_count} CONFIRMED BOLIDE(S)</span>` : `<span class="badge badge-clear">CLEAR (0 IMPACTS)</span>`;
        const cands = (e.confirmed_candidates || []).map(c => {
          const gifRel = (e.blink_gifs_rel || {})[String(c.candidate_id)];
          const p = c.physics || {};
          const ch = c.chromatic || {};
          const chromTxt = ch.blackbody_temp_k != null
            ? ` &middot; T<sub>eff</sub> &approx; ${Math.round(ch.blackbody_temp_k)} K (RGB ${ch.snr_r.toFixed(1)}/${ch.snr_g.toFixed(1)}/${ch.snr_b.toFixed(1)}&sigma;)`
            : "";
          const physHtml = p.peak_apparent_mag != null
            ? `<div class="phys">Est. Physics: m<sub>V</sub> &approx; ${p.peak_apparent_mag.toFixed(1)} &middot; E<sub>kin</sub> &approx; ${p.kinetic_energy_kt_tnt.toFixed(1)} kt TNT (${Math.round(p.optical_energy_gj)} GJ opt) &middot; Diameter &approx; ${p.impactor_diameter_m.toFixed(1)} m &middot; Jupiter Lat ${p.planetographic_lat_deg >= 0 ? "+" : ""}${p.planetographic_lat_deg.toFixed(1)}&deg;, CM${p.cm_offset_lon_deg >= 0 ? "+" : ""}${p.cm_offset_lon_deg.toFixed(1)}&deg;${chromTxt}</div>`
            : "";
          return `
            <div class="cand-box">
              <div class="cand-title"><strong>Bolide #${c.candidate_id}</strong> &mdash; t=${c.peak_time_sec.toFixed(2)}s (frame ${c.peak_frame}) &middot; <strong>${c.peak_mf_snr.toFixed(1)}&sigma;</strong> &middot; dur=${c.duration_frames}f (${c.duration_sec.toFixed(2)}s) &middot; PSF &sigma;=${c.psf_sigma_px.toFixed(2)}px</div>
              ${physHtml}
              ${gifRel ? `<img class="blink-gif" src="${base}/${esc(gifRel)}" alt="Blink GIF" />` : ""}
            </div>
          `;
        }).join("");
        const diffImg = e.differential_map_rel ? `<img class="diff-img" src="${base}/${esc(e.differential_map_rel)}" alt="Differential Map" />` : "";
        const lcLink = e.candidates_report_rel ? ` &middot; <a href="${base}/${esc(e.candidates_report_rel)}" target="_blank" style="color:var(--accent)">Candidate Light Curves</a>` : "";
        const limitTxt = e.mag_limit_50 != null
          ? ` &middot; 50% limit: <strong>m<sub>V</sub>=${e.mag_limit_50.toFixed(1)}</strong> (D<sub>min</sub>=${e.min_diameter_m_50.toFixed(1)} m)`
          : "";
        return `
          <div class="file-card">
            <div class="file-head">
              <div>
                <h3>${esc(e.relative_path)}</h3>
                <div style="font-size:12px; color:var(--muted); margin-top:3px;">
                  UTC ${esc(e.utc_start || "N/A")} &middot; Monitored ${e.monitored_sec.toFixed(1)}s (${e.frames_analyzed}/${e.frames_total}f, ${e.frames_dropped_quality} dropped) &middot; ${e.fps.toFixed(1)} fps &middot; ${esc(e.backend)}${limitTxt}${lcLink}
                </div>
              </div>
              ${badge}
            </div>
            ${cands}
            ${diffImg}
          </div>
        `;
      }).join("");
    }

    async function uploadFile(file) {
      if (!file) return;
      showProgress(`Uploading ${file.name}...`);
      const opts = getOpts();
      const qs = new URLSearchParams({
        filename: file.name,
        backend: opts.backend,
        bg_mode: opts.bg_mode,
        min_snr: String(opts.min_snr),
        enable_quality_gate: opts.enable_quality_gate ? "1" : "0",
        enable_dewarp: opts.enable_dewarp ? "1" : "0",
        gif_all: opts.gif_all ? "1" : "0",
      });
      const res = await fetch(`/api/upload?${qs.toString()}`, { method: "POST", body: file });
      const data = await res.json();
      if (!res.ok) { $("prog-title").textContent = "Upload error: " + (data.error || res.statusText); return; }
      startPolling(data.job_id);
    }

    const dz = $("dropzone");
    dz.addEventListener("click", () => $("file-input").click());
    $("file-input").addEventListener("change", e => uploadFile(e.target.files[0]));
    dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("drag"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
    dz.addEventListener("drop", e => { e.preventDefault(); dz.classList.remove("drag"); uploadFile(e.dataTransfer.files[0]); });

    $("scan-path-btn").addEventListener("click", async () => {
      const p = $("local-path").value.trim();
      if (!p) return;
      showProgress(`Scanning ${p}...`);
      const res = await fetch("/api/scan-path", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ path: p, ...getOpts() }),
      });
      const data = await res.json();
      if (!res.ok) { $("prog-title").textContent = "Error: " + (data.error || res.statusText); return; }
      startPolling(data.job_id);
    });

    $("demo-btn").addEventListener("click", async () => {
      showProgress("Generating & scanning synthetic Jupiter night demo...");
      const res = await fetch("/api/demo", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(getOpts()),
      });
      const data = await res.json();
      if (!res.ok) { $("prog-title").textContent = "Demo error: " + (data.error || res.statusText); return; }
      startPolling(data.job_id);
    });

    loadStatus();
  </script>
</body>
</html>
"""


def _config_from_params(params: dict[str, Any]) -> DetectorConfig:
    return DetectorConfig(
        backend=str(params.get("backend", "auto")),
        background_mode=str(params.get("bg_mode", "rolling")),
        min_confirmed_snr=float(params.get("min_snr", 6.0)),
        enable_quality_gate=bool(params.get("enable_quality_gate", True)),
        enable_dewarp=bool(params.get("enable_dewarp", False)),
    )


def create_ui_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    work_dir: Optional[str | Path] = None,
) -> tuple[ThreadingHTTPServer, JobManager]:
    """Create a ThreadingHTTPServer bound to localhost for the drag-and-drop dashboard."""
    resolved_work = (
        Path(work_dir)
        if work_dir is not None
        else Path(tempfile.gettempdir()) / "jupiter_flash_ui_workspace"
    )
    manager = JobManager(resolved_work)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output clean
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                body = _INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/status":
                self._send_json(
                    {
                        "version": __version__,
                        "mlx_available": mlx_available(),
                        "default_backend": resolve_backend("auto"),
                        "jobs": manager.list_jobs(),
                    }
                )
                return

            if path.startswith("/api/jobs/"):
                job_id = path.removeprefix("/api/jobs/").strip("/")
                job = manager.get_job(job_id)
                if job is None:
                    self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(job)
                return

            if path.startswith("/artifacts/"):
                parts = path.removeprefix("/artifacts/").split("/", 1)
                if len(parts) != 2:
                    self._send_json({"error": "Invalid artifact path"}, HTTPStatus.BAD_REQUEST)
                    return
                job_id, rel = parts[0], urllib.parse.unquote(parts[1])
                out_dir = manager.get_job_out_dir(job_id)
                if out_dir is None:
                    self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
                    return
                target = (out_dir / rel).resolve()
                if not target.is_relative_to(out_dir.resolve()) or not target.is_file():
                    self._send_json({"error": "Artifact not found"}, HTTPStatus.NOT_FOUND)
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                data = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/api/scan-path":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                    cfg = _config_from_params(data)
                    job_id = manager.start_path_job(
                        data["path"],
                        config=cfg,
                        gif_all=bool(data.get("gif_all", False)),
                    )
                    self._send_json({"job_id": job_id}, HTTPStatus.ACCEPTED)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/demo":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                    cfg = _config_from_params(data)
                    job_id = manager.start_demo_job(
                        config=cfg,
                        gif_all=bool(data.get("gif_all", False)),
                    )
                    self._send_json({"job_id": job_id}, HTTPStatus.ACCEPTED)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/upload":
                qs = urllib.parse.parse_qs(parsed.query)
                filename = Path(qs.get("filename", ["capture.ser"])[0]).name
                if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
                    self._send_json(
                        {"error": f"Unsupported file extension for {filename}"},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return

                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    self._send_json({"error": "Empty upload body"}, HTTPStatus.BAD_REQUEST)
                    return

                upload_dir = manager.work_dir / "uploads" / uuid.uuid4().hex[:10]
                upload_dir.mkdir(parents=True, exist_ok=True)
                dest = upload_dir / filename

                # Stream upload directly to disk in 1 MB chunks (handles multi-GB SER files)
                remaining = length
                with dest.open("wb") as f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)

                cfg = DetectorConfig(
                    backend=qs.get("backend", ["auto"])[0],
                    background_mode=qs.get("bg_mode", ["rolling"])[0],
                    min_confirmed_snr=float(qs.get("min_snr", ["6.0"])[0]),
                    enable_quality_gate=qs.get("enable_quality_gate", ["1"])[0] != "0",
                    enable_dewarp=qs.get("enable_dewarp", ["0"])[0] == "1",
                )
                gif_all = qs.get("gif_all", ["0"])[0] == "1"
                job_id = manager.start_path_job(dest, config=cfg, gif_all=gif_all)
                self._send_json({"job_id": job_id}, HTTPStatus.ACCEPTED)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    server = ThreadingHTTPServer((host, port), Handler)
    return server, manager


def launch_ui(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    work_dir: Optional[str | Path] = None,
    open_browser: bool = True,
) -> None:
    """Start the local web UI server and optionally open the default browser."""
    server, manager = create_ui_server(host=host, port=port, work_dir=work_dir)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"Jupiter Impact-Flash Detector UI running at {url}")
    print(f"Workspace: {manager.work_dir}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down UI server...")
    finally:
        server.server_close()
