"""Reader and writer for standard SER v3 planetary video files.

Implements the Lucam-Recorder / FireCapture / SharpCap SER v3 binary format:
- Fixed 178-byte little-endian header
- Raw uncompressed 8-bit or 16-bit frames (Mono, Bayer, RGB, or BGR)
- Optional trailing table of 64-bit per-frame UTC timestamps (100-ns ticks since 0001-01-01)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import struct
from typing import Optional

import numpy as np

SER_HEADER_SIZE = 178
SER_FILE_ID = b"LUCAM-RECORDER"

# Ticks between 0001-01-01T00:00:00Z and 1970-01-01T00:00:00Z (100-ns units)
_UNIX_EPOCH_TICKS = 621_355_968_000_000_000
_TICKS_PER_SECOND = 10_000_000

COLOR_MONO = 0
COLOR_RGB = 100
COLOR_BGR = 101
BAYER_IDS = {8, 9, 10, 11, 16, 17, 18, 19}


@dataclass(frozen=True)
class SerHeader:
    file_id: str
    lu_id: int
    color_id: int
    little_endian: int
    width: int
    height: int
    pixel_depth: int
    frame_count: int
    observer: str
    instrument: str
    telescope: str
    date_time: int
    date_time_utc: int

    @property
    def num_planes(self) -> int:
        return 3 if self.color_id in (COLOR_RGB, COLOR_BGR) else 1

    @property
    def bytes_per_sample(self) -> int:
        return 1 if self.pixel_depth <= 8 else 2

    @property
    def frame_bytes(self) -> int:
        return self.width * self.height * self.num_planes * self.bytes_per_sample


@dataclass
class SerVideo:
    header: SerHeader
    frames: np.ndarray  # shape: (N, H, W) float32 luminance
    timestamps_sec: np.ndarray  # shape: (N,) float64 seconds from start
    fps: float


def datetime_to_ticks(dt: datetime) -> int:
    """Convert a timezone-aware UTC datetime to SER 100-ns ticks since 0001-01-01."""
    utc_dt = dt.astimezone(timezone.utc)
    unix_sec = utc_dt.timestamp()
    return _UNIX_EPOCH_TICKS + int(round(unix_sec * _TICKS_PER_SECOND))


def ticks_to_datetime(ticks: int) -> Optional[datetime]:
    """Convert SER 100-ns ticks to a UTC datetime, or None if invalid/zero."""
    if ticks <= 0:
        return None
    delta_us = (ticks - _UNIX_EPOCH_TICKS) / 10.0
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=delta_us)


def _decode_ascii(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()


def _encode_ascii(text: str, length: int) -> bytes:
    encoded = text.encode("ascii", errors="replace")[:length]
    return encoded.ljust(length, b"\x00")


def read_ser_header(path: str | Path) -> SerHeader:
    """Parse the 178-byte SER header."""
    path = Path(path)
    with path.open("rb") as f:
        raw = f.read(SER_HEADER_SIZE)
    if len(raw) < SER_HEADER_SIZE:
        raise ValueError(f"File too small to be a valid SER video: {path}")

    (
        file_id,
        lu_id,
        color_id,
        little_endian,
        width,
        height,
        pixel_depth,
        frame_count,
        observer,
        instrument,
        telescope,
        date_time,
        date_time_utc,
    ) = struct.unpack("<14s7i40s40s40s2q", raw)

    if file_id != SER_FILE_ID:
        raise ValueError(f"Invalid SER FileID {file_id!r}; expected {SER_FILE_ID!r}")

    return SerHeader(
        file_id=_decode_ascii(file_id),
        lu_id=lu_id,
        color_id=color_id,
        little_endian=little_endian,
        width=width,
        height=height,
        pixel_depth=pixel_depth,
        frame_count=frame_count,
        observer=_decode_ascii(observer),
        instrument=_decode_ascii(instrument),
        telescope=_decode_ascii(telescope),
        date_time=date_time,
        date_time_utc=date_time_utc,
    )


def read_ser(
    path: str | Path,
    *,
    default_fps: float = 30.0,
    max_frames: Optional[int] = None,
) -> SerVideo:
    """Read a SER v3 file into float32 grayscale luminance frames + relative timestamps."""
    path = Path(path)
    header = read_ser_header(path)
    file_size = path.stat().st_size

    n_frames = header.frame_count
    if max_frames is not None:
        n_frames = min(n_frames, max_frames)

    if header.bytes_per_sample == 1:
        dtype = np.dtype("u1")
    else:
        # SER v3 spec: LittleEndian==1 -> little-endian uint16, 0 -> big-endian uint16
        dtype = np.dtype("<u2" if header.little_endian != 0 else ">u2")

    data_bytes_total = header.frame_count * header.frame_bytes
    trailer_offset = SER_HEADER_SIZE + data_bytes_total
    has_trailer = file_size >= trailer_offset + header.frame_count * 8

    with path.open("rb") as f:
        f.seek(SER_HEADER_SIZE)
        samples_to_read = n_frames * header.height * header.width * header.num_planes
        raw_arr = np.fromfile(f, dtype=dtype, count=samples_to_read)

        if has_trailer:
            f.seek(trailer_offset)
            raw_ticks = np.fromfile(f, dtype="<i8", count=n_frames)
        else:
            raw_ticks = None

    if header.num_planes == 3:
        raw_arr = raw_arr.reshape((n_frames, header.height, header.width, 3)).astype(np.float32)
        if header.color_id == COLOR_BGR:
            # BGR -> luminance
            frames = 0.114 * raw_arr[..., 0] + 0.587 * raw_arr[..., 1] + 0.299 * raw_arr[..., 2]
        else:
            # RGB -> luminance
            frames = 0.299 * raw_arr[..., 0] + 0.587 * raw_arr[..., 1] + 0.114 * raw_arr[..., 2]
    else:
        frames = raw_arr.reshape((n_frames, header.height, header.width)).astype(np.float32)
        if header.color_id in BAYER_IDS:
            # Simple 2x2 box-filter luminance approximation for raw Bayer CFA frames
            from scipy.ndimage import uniform_filter

            frames = uniform_filter(frames, size=(1, 2, 2))

    # Normalize timestamps to seconds from frame 0
    if raw_ticks is not None and len(raw_ticks) == n_frames and raw_ticks[-1] > raw_ticks[0]:
        timestamps_sec = (raw_ticks - raw_ticks[0]).astype(np.float64) / _TICKS_PER_SECOND
        diffs = np.diff(timestamps_sec)
        positive_diffs = diffs[diffs > 0]
        fps = float(1.0 / np.median(positive_diffs)) if len(positive_diffs) > 0 else default_fps
    else:
        timestamps_sec = np.arange(n_frames, dtype=np.float64) / default_fps
        fps = default_fps

    return SerVideo(
        header=header,
        frames=frames,
        timestamps_sec=timestamps_sec,
        fps=fps,
    )


def write_ser(
    path: str | Path,
    frames: np.ndarray,
    *,
    fps: float = 30.0,
    pixel_depth: int = 16,
    observer: str = "Synthetic Observer",
    instrument: str = "Mac-M3-SimCam",
    telescope: str = "Synthetic-280mm-SCT",
    start_time_utc: Optional[datetime] = None,
) -> Path:
    """Write a grayscale (N, H, W) array to a compliant SER v3 file with UTC trailer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if frames.ndim != 3:
        raise ValueError(f"Expected 3D mono array (N, H, W), got shape {frames.shape}")

    n_frames, height, width = frames.shape
    start_utc = start_time_utc or datetime.now(timezone.utc)
    start_ticks = datetime_to_ticks(start_utc)

    header_bytes = struct.pack(
        "<14s7i40s40s40s2q",
        SER_FILE_ID,
        0,  # LuID
        COLOR_MONO,
        1,  # LittleEndian = True
        width,
        height,
        pixel_depth,
        n_frames,
        _encode_ascii(observer, 40),
        _encode_ascii(instrument, 40),
        _encode_ascii(telescope, 40),
        start_ticks,
        start_ticks,
    )
    assert len(header_bytes) == SER_HEADER_SIZE

    if pixel_depth <= 8:
        out_frames = np.clip(np.round(frames), 0, 255).astype(np.uint8)
    else:
        max_val = (1 << pixel_depth) - 1
        out_frames = np.clip(np.round(frames), 0, max_val).astype("<u2")

    frame_ticks = np.array(
        [start_ticks + int(round((i / fps) * _TICKS_PER_SECOND)) for i in range(n_frames)],
        dtype="<i8",
    )

    with path.open("wb") as f:
        f.write(header_bytes)
        out_frames.tofile(f)
        frame_ticks.tofile(f)

    return path
