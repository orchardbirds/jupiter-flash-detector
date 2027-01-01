"""Chunked streaming video readers for .ser and .avi/.mp4 planetary recordings.

Allows scanning arbitrarily large multi-GB lucky-imaging captures in constant memory
by reading fixed-size frame slices directly from disk, preserving UTC observation
metadata for DeTeCt/PVOL monitoring logs.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from jupiter_flash.ser import (
    BAYER_IDS,
    COLOR_BGR,
    SER_HEADER_SIZE,
    SerHeader,
    demosaic_bayer_to_luminance,
    demosaic_bayer_to_rgb,
    read_ser_header,
    ticks_to_datetime,
)

_TICKS_PER_SECOND = 10_000_000


@dataclass(frozen=True)
class VideoMetadata:
    path: Path
    format: str  # "ser" or "avi" (or other cv2 container)
    width: int
    height: int
    num_frames: int
    fps: float
    pixel_depth: int
    is_color: bool = False
    start_time_utc: Optional[datetime] = None
    end_time_utc: Optional[datetime] = None
    observer: str = ""
    instrument: str = ""
    telescope: str = ""


class VideoStream:
    """Base interface for random-access / chunked planetary video reading."""

    metadata: VideoMetadata

    def read_chunk(self, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        """Read frames [start, end) as float32 luminance (M, H, W) and timestamps_sec (M,)."""
        raise NotImplementedError

    def read_chunk_rgb(self, start: int, end: int) -> Optional[np.ndarray]:
        """Read frames [start, end) as float32 RGB (M, H, W, 3) if source is color, else None."""
        return None

    def sample_frames(self, count: int = 120) -> np.ndarray:
        """Read up to `count` evenly spaced raw frames across the video."""
        n = self.metadata.num_frames
        if n <= 0:
            return np.empty((0, self.metadata.height, self.metadata.width), dtype=np.float32)
        indices = np.unique(np.linspace(0, n - 1, min(count, n), dtype=int))
        collected: list[np.ndarray] = []
        for idx in indices:
            chunk, _ = self.read_chunk(int(idx), int(idx) + 1)
            if len(chunk) > 0:
                collected.append(chunk[0])
        if not collected:
            return np.empty((0, self.metadata.height, self.metadata.width), dtype=np.float32)
        return np.stack(collected, axis=0)

    def iter_chunks(
        self, chunk_frames: int = 900, overlap_frames: int = 60, max_frames: Optional[int] = None
    ) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
        """Yield overlapping (start_idx, end_idx, frames, timestamps_sec) chunks."""
        total = self.metadata.num_frames
        if max_frames is not None:
            total = min(total, max_frames)
        if total <= 0:
            return

        step = max(1, chunk_frames - overlap_frames)
        start = 0
        while start < total:
            end = min(total, start + chunk_frames)
            frames, ts = self.read_chunk(start, end)
            yield start, end, frames, ts
            if end >= total:
                break
            start += step

    def close(self) -> None:
        pass

    def __enter__(self) -> "VideoStream":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class SerStream(VideoStream):
    """Constant-memory seek-based reader for standard SER v3 files (with Bayer demosaicing)."""

    def __init__(self, path: str | Path, *, default_fps: float = 30.0) -> None:
        self.path = Path(path)
        self.header: SerHeader = read_ser_header(self.path)
        self._file = self.path.open("rb")

        if self.header.bytes_per_sample == 1:
            self._dtype = np.dtype("u1")
        else:
            self._dtype = np.dtype("<u2" if self.header.little_endian != 0 else ">u2")

        start_utc = ticks_to_datetime(self.header.date_time_utc)
        end_utc: Optional[datetime] = None

        file_size = self.path.stat().st_size
        trailer_offset = SER_HEADER_SIZE + self.header.frame_count * self.header.frame_bytes
        if file_size >= trailer_offset + self.header.frame_count * 8:
            self._file.seek(trailer_offset)
            raw_ticks = np.fromfile(self._file, dtype="<i8", count=self.header.frame_count)
            if len(raw_ticks) == self.header.frame_count and raw_ticks[-1] > raw_ticks[0]:
                self._timestamps_sec = (
                    (raw_ticks - raw_ticks[0]).astype(np.float64) / _TICKS_PER_SECOND
                )
                diffs = np.diff(self._timestamps_sec)
                pos = diffs[diffs > 0]
                fps = float(1.0 / np.median(pos)) if len(pos) > 0 else default_fps
                t0 = ticks_to_datetime(int(raw_ticks[0]))
                t1 = ticks_to_datetime(int(raw_ticks[-1]))
                if t0 is not None:
                    start_utc = t0
                if t1 is not None:
                    end_utc = t1
            else:
                self._timestamps_sec = (
                    np.arange(self.header.frame_count, dtype=np.float64) / default_fps
                )
                fps = default_fps
        else:
            self._timestamps_sec = (
                np.arange(self.header.frame_count, dtype=np.float64) / default_fps
            )
            fps = default_fps

        if end_utc is None and start_utc is not None and len(self._timestamps_sec) > 0:
            from datetime import timedelta

            end_utc = start_utc + timedelta(seconds=float(self._timestamps_sec[-1]))

        self.metadata = VideoMetadata(
            path=self.path,
            format="ser",
            width=self.header.width,
            height=self.header.height,
            num_frames=self.header.frame_count,
            fps=fps,
            pixel_depth=self.header.pixel_depth,
            is_color=(self.header.num_planes == 3 or self.header.color_id in BAYER_IDS),
            start_time_utc=start_utc,
            end_time_utc=end_utc,
            observer=self.header.observer,
            instrument=self.header.instrument,
            telescope=self.header.telescope,
        )

    def read_chunk(self, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        start = max(0, start)
        end = min(self.header.frame_count, end)
        count = end - start
        if count <= 0:
            return (
                np.empty((0, self.header.height, self.header.width), dtype=np.float32),
                np.empty((0,), dtype=np.float64),
            )

        offset = SER_HEADER_SIZE + start * self.header.frame_bytes
        self._file.seek(offset)
        samples = count * self.header.height * self.header.width * self.header.num_planes
        raw = np.fromfile(self._file, dtype=self._dtype, count=samples)

        if self.header.num_planes == 3:
            raw = raw.reshape((count, self.header.height, self.header.width, 3)).astype(np.float32)
            if self.header.color_id == COLOR_BGR:
                frames = 0.114 * raw[..., 0] + 0.587 * raw[..., 1] + 0.299 * raw[..., 2]
            else:
                frames = 0.299 * raw[..., 0] + 0.587 * raw[..., 1] + 0.114 * raw[..., 2]
        else:
            reshaped = raw.reshape((count, self.header.height, self.header.width))
            if self.header.color_id in BAYER_IDS:
                frames = demosaic_bayer_to_luminance(reshaped, self.header.color_id)
            else:
                frames = reshaped.astype(np.float32)

        return frames, self._timestamps_sec[start:end].copy()

    def read_chunk_rgb(self, start: int, end: int) -> Optional[np.ndarray]:
        if not self.metadata.is_color:
            return None
        start = max(0, start)
        end = min(self.header.frame_count, end)
        count = end - start
        if count <= 0:
            return np.empty((0, self.header.height, self.header.width, 3), dtype=np.float32)

        offset = SER_HEADER_SIZE + start * self.header.frame_bytes
        self._file.seek(offset)
        samples = count * self.header.height * self.header.width * self.header.num_planes
        raw = np.fromfile(self._file, dtype=self._dtype, count=samples)

        if self.header.num_planes == 3:
            rgb = raw.reshape((count, self.header.height, self.header.width, 3)).astype(np.float32)
            if self.header.color_id == COLOR_BGR:
                rgb = rgb[..., ::-1].copy()
            return rgb
        reshaped = raw.reshape((count, self.header.height, self.header.width))
        return demosaic_bayer_to_rgb(reshaped, self.header.color_id)

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


class CvVideoStream(VideoStream):
    """Streaming reader for .avi / .mp4 / .mov planetary recordings via OpenCV."""

    def __init__(self, path: str | Path, *, default_fps: float = 30.0) -> None:
        self.path = Path(path)
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise ValueError(f"Could not open video file with OpenCV: {self.path}")

        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        num_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.1:
            fps = default_fps

        # Fallback start/end UTC from file mtime if container doesn't carry capture UTC
        mtime_utc = datetime.fromtimestamp(self.path.stat().st_mtime, tz=timezone.utc)
        from datetime import timedelta

        duration_sec = max(num_frames - 1, 0) / fps if fps > 0 else 0.0
        start_utc = mtime_utc - timedelta(seconds=duration_sec)

        # Probe first frame to see if container carries genuine RGB color channels
        is_color = False
        ok_probe, probe_frame = self._cap.read()
        if ok_probe and probe_frame is not None and probe_frame.ndim == 3 and probe_frame.shape[2] == 3:
            # Check that R, G, B aren't identical grayscale duplicates
            diff_rg = float(np.mean(np.abs(probe_frame[..., 2].astype(np.float32) - probe_frame[..., 1].astype(np.float32))))
            diff_bg = float(np.mean(np.abs(probe_frame[..., 0].astype(np.float32) - probe_frame[..., 1].astype(np.float32))))
            is_color = (diff_rg > 0.5) or (diff_bg > 0.5)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self.metadata = VideoMetadata(
            path=self.path,
            format=self.path.suffix.lstrip(".").lower() or "avi",
            width=width,
            height=height,
            num_frames=num_frames,
            fps=fps,
            pixel_depth=8,
            is_color=is_color,
            start_time_utc=start_utc,
            end_time_utc=mtime_utc,
        )

    def read_chunk(self, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        start = max(0, start)
        end = min(self.metadata.num_frames, end) if self.metadata.num_frames > 0 else end
        count = max(0, end - start)
        if count == 0:
            return (
                np.empty((0, self.metadata.height, self.metadata.width), dtype=np.float32),
                np.empty((0,), dtype=np.float64),
            )

        self._cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        buf: list[np.ndarray] = []
        for _ in range(count):
            ok, frame = self._cap.read()
            if not ok or frame is None:
                break
            if frame.ndim == 3:
                gray = (
                    0.114 * frame[..., 0].astype(np.float32)
                    + 0.587 * frame[..., 1].astype(np.float32)
                    + 0.299 * frame[..., 2].astype(np.float32)
                )
            else:
                gray = frame.astype(np.float32)
            buf.append(gray)

        # Fallback for containers (e.g. Ogg Theora .ogv) that don't support random CAP_PROP_POS_FRAMES seek
        if not buf and start < self.metadata.num_frames:
            self._cap.release()
            self._cap = cv2.VideoCapture(str(self.path))
            for idx in range(start + count):
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    break
                if idx >= start:
                    if frame.ndim == 3:
                        gray = (
                            0.114 * frame[..., 0].astype(np.float32)
                            + 0.587 * frame[..., 1].astype(np.float32)
                            + 0.299 * frame[..., 2].astype(np.float32)
                        )
                    else:
                        gray = frame.astype(np.float32)
                    buf.append(gray)

        if not buf:
            return (
                np.empty((0, self.metadata.height, self.metadata.width), dtype=np.float32),
                np.empty((0,), dtype=np.float64),
            )

        frames = np.stack(buf, axis=0)
        ts = (np.arange(len(buf), dtype=np.float64) + start) / self.metadata.fps
        return frames, ts

    def read_chunk_rgb(self, start: int, end: int) -> Optional[np.ndarray]:
        if not self.metadata.is_color:
            return None
        start = max(0, start)
        end = min(self.metadata.num_frames, end) if self.metadata.num_frames > 0 else end
        count = max(0, end - start)
        if count == 0:
            return np.empty((0, self.metadata.height, self.metadata.width, 3), dtype=np.float32)

        def _decode_seq(from_idx: int, n_read: int) -> list[np.ndarray]:
            out: list[np.ndarray] = []
            for _ in range(n_read):
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    break
                if frame.ndim == 3:
                    out.append(frame[..., ::-1].astype(np.float32))  # BGR -> RGB
                else:
                    g = frame.astype(np.float32)
                    out.append(np.repeat(g[..., None], 3, axis=-1))
            return out

        self._cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        buf = _decode_seq(start, count)
        if not buf and start < self.metadata.num_frames:
            self._cap.release()
            self._cap = cv2.VideoCapture(str(self.path))
            for idx in range(start + count):
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    break
                if idx >= start:
                    if frame.ndim == 3:
                        buf.append(frame[..., ::-1].astype(np.float32))
                    else:
                        g = frame.astype(np.float32)
                        buf.append(np.repeat(g[..., None], 3, axis=-1))
        if not buf:
            return np.empty((0, self.metadata.height, self.metadata.width, 3), dtype=np.float32)
        return np.stack(buf, axis=0)

    def close(self) -> None:
        self._cap.release()


def open_video(path: str | Path, *, default_fps: float = 30.0) -> VideoStream:
    """Open a .ser, .avi, .mp4, or .mov planetary recording for chunked streaming."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {p}")
    if p.suffix.lower() == ".ser":
        return SerStream(p, default_fps=default_fps)
    return CvVideoStream(p, default_fps=default_fps)


def write_avi(
    path: str | Path,
    frames: np.ndarray,
    *,
    fps: float = 30.0,
    scale_16bit_to_8bit: bool = True,
) -> Path:
    """Write a grayscale (N, H, W) array to a lossless/near-lossless 8-bit .avi file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if frames.ndim != 3:
        raise ValueError(f"Expected (N, H, W) frames, got shape {frames.shape}")

    _, h, w = frames.shape
    if scale_16bit_to_8bit and float(np.max(frames)) > 255.0:
        u8 = np.clip(np.round(frames / 257.0), 0, 255).astype(np.uint8)
    else:
        u8 = np.clip(np.round(frames), 0, 255).astype(np.uint8)

    writer = None
    for fourcc_str in ("FFV1", "HFYU", "RAW ", "MJPG"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        candidate = cv2.VideoWriter(str(path), fourcc, fps, (w, h), isColor=True)
        if candidate.isOpened():
            writer = candidate
            break
        candidate.release()

    if writer is None:
        raise RuntimeError(f"Failed to initialize OpenCV VideoWriter for {path}")

    try:
        for frame in u8:
            bgr = np.repeat(frame[:, :, None], 3, axis=2)
            writer.write(bgr)
    finally:
        writer.release()

    return path
