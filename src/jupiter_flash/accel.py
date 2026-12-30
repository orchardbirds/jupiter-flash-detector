"""Compute backend abstraction with Apple Silicon MLX GPU acceleration + CPU fallback.

Provides batched 2D FFT sub-pixel registration, batched image shifting, and 3D separable
Gaussian matched filtering. Falls back cleanly to vectorized NumPy/SciPy when Metal/MLX
is unavailable (e.g. non-Apple-Silicon hosts, headless containers, or sandboxed CI).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter, shift as scipy_shift


@lru_cache(maxsize=1)
def mlx_available() -> bool:
    """Return True if Apple Silicon MLX with a live Metal GPU device is usable."""
    try:
        import mlx.core as mx

        probe = mx.zeros((4,), dtype=mx.float32)
        mx.eval(probe)
        return True
    except Exception:
        return False


def resolve_backend(requested: str = "auto") -> str:
    """Resolve 'auto' | 'mlx' | 'cpu' into an active backend name."""
    req = requested.lower().strip()
    if req == "cpu":
        return "cpu"
    if req == "mlx":
        if not mlx_available():
            raise RuntimeError(
                "Requested backend 'mlx', but Apple Silicon MLX / Metal GPU is not available "
                "in this environment."
            )
        return "mlx"
    if req == "auto":
        return "mlx" if mlx_available() else "cpu"
    raise ValueError(f"Unknown backend {requested!r}; expected 'auto', 'mlx', or 'cpu'.")


def _gaussian_kernel_1d(sigma: float, truncate: float = 3.5) -> np.ndarray:
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float32)
    radius = max(1, int(round(truncate * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= np.sum(k)
    return k.astype(np.float32)


def _fft_shifts_cpu(reference: np.ndarray, targets: np.ndarray, max_shift: int = 16) -> np.ndarray:
    """Vectorized batched 2D FFT sub-pixel shift estimation on CPU. Returns (N, 2) (dy, dx)."""
    n, h, w = targets.shape
    wy = np.hanning(h).astype(np.float32)[:, None]
    wx = np.hanning(w).astype(np.float32)[None, :]
    win = wy * wx

    ref_z = (reference.astype(np.float32) - float(np.mean(reference))) * win
    f_ref = np.fft.rfft2(ref_z)

    r = min(max_shift, h // 2 - 2, w // 2 - 2)
    out = np.zeros((n, 2), dtype=np.float64)
    batch = 64

    for b0 in range(0, n, batch):
        b1 = min(n, b0 + batch)
        chunk = targets[b0:b1].astype(np.float32)
        chunk = (chunk - np.mean(chunk, axis=(1, 2), keepdims=True)) * win[None, :, :]
        f_tgt = np.fft.rfft2(chunk, axes=(1, 2))
        corr = np.fft.irfft2(f_ref[None, :, :] * np.conj(f_tgt), s=(h, w), axes=(1, 2))
        # Roll zero-lag from (0, 0) to (r, r) so our search window is simply [0 : 2r+1, 0 : 2r+1]
        rolled = np.roll(np.roll(corr, r, axis=1), r, axis=2)[:, : 2 * r + 1, : 2 * r + 1]

        flat_idx = np.argmax(rolled.reshape(b1 - b0, -1), axis=1)
        py = flat_idx // (2 * r + 1)
        px = flat_idx % (2 * r + 1)

        for k in range(b1 - b0):
            gy, gx = int(py[k]), int(px[k])
            dy_sub = 0.0
            dx_sub = 0.0
            if 1 <= gy < 2 * r:
                vm, v0, vp = rolled[k, gy - 1, gx], rolled[k, gy, gx], rolled[k, gy + 1, gx]
                denom = 2.0 * (vm - 2.0 * v0 + vp)
                if abs(denom) > 1e-12:
                    dy_sub = float(np.clip((vm - vp) / denom, -0.5, 0.5))
            if 1 <= gx < 2 * r:
                vm, v0, vp = rolled[k, gy, gx - 1], rolled[k, gy, gx], rolled[k, gy, gx + 1]
                denom = 2.0 * (vm - 2.0 * v0 + vp)
                if abs(denom) > 1e-12:
                    dx_sub = float(np.clip((vm - vp) / denom, -0.5, 0.5))
            out[b0 + k, 0] = (gy - r) + dy_sub
            out[b0 + k, 1] = (gx - r) + dx_sub

    return out


def _fft_shifts_mlx(reference: np.ndarray, targets: np.ndarray, max_shift: int = 16) -> np.ndarray:
    """Batched 2D FFT sub-pixel shift estimation on Apple Silicon Metal GPU via MLX."""
    import mlx.core as mx

    n, h, w = targets.shape
    wy = np.hanning(h).astype(np.float32)[:, None]
    wx = np.hanning(w).astype(np.float32)[None, :]
    win = mx.array(wy * wx)

    ref_mx = mx.array(reference.astype(np.float32))
    ref_z = (ref_mx - mx.mean(ref_mx)) * win
    f_ref = mx.fft.rfft2(ref_z)

    r = min(max_shift, h // 2 - 2, w // 2 - 2)
    out = np.zeros((n, 2), dtype=np.float64)
    batch = 128

    for b0 in range(0, n, batch):
        b1 = min(n, b0 + batch)
        chunk = mx.array(targets[b0:b1].astype(np.float32))
        chunk = (chunk - mx.mean(chunk, axis=(1, 2), keepdims=True)) * win[None, :, :]
        f_tgt = mx.fft.rfft2(chunk, axes=(1, 2))
        corr = mx.fft.irfft2(f_ref[None, :, :] * mx.conj(f_tgt), s=(h, w), axes=(1, 2))
        rolled = mx.roll(mx.roll(corr, r, axis=1), r, axis=2)[:, : 2 * r + 1, : 2 * r + 1]
        mx.eval(rolled)
        rolled_np = np.asarray(rolled)

        flat_idx = np.argmax(rolled_np.reshape(b1 - b0, -1), axis=1)
        py = flat_idx // (2 * r + 1)
        px = flat_idx % (2 * r + 1)

        for k in range(b1 - b0):
            gy, gx = int(py[k]), int(px[k])
            dy_sub = 0.0
            dx_sub = 0.0
            if 1 <= gy < 2 * r:
                vm, v0, vp = rolled_np[k, gy - 1, gx], rolled_np[k, gy, gx], rolled_np[k, gy + 1, gx]
                denom = 2.0 * (vm - 2.0 * v0 + vp)
                if abs(denom) > 1e-12:
                    dy_sub = float(np.clip((vm - vp) / denom, -0.5, 0.5))
            if 1 <= gx < 2 * r:
                vm, v0, vp = rolled_np[k, gy, gx - 1], rolled_np[k, gy, gx], rolled_np[k, gy, gx + 1]
                denom = 2.0 * (vm - 2.0 * v0 + vp)
                if abs(denom) > 1e-12:
                    dx_sub = float(np.clip((vm - vp) / denom, -0.5, 0.5))
            out[b0 + k, 0] = (gy - r) + dy_sub
            out[b0 + k, 1] = (gx - r) + dx_sub

    return out


def fft_subpixel_shifts_batch(
    reference: np.ndarray, targets: np.ndarray, *, backend: str = "auto", max_shift: int = 16
) -> np.ndarray:
    """Compute (dy, dx) sub-pixel shifts to align `targets` (N, H, W) onto `reference` (H, W)."""
    active = resolve_backend(backend)
    if active == "mlx":
        return _fft_shifts_mlx(reference, targets, max_shift=max_shift)
    return _fft_shifts_cpu(reference, targets, max_shift=max_shift)


def _catmull_rom_weights(t):
    """4-tap Catmull-Rom cubic interpolation weights for fractional coordinate t in [0, 1)."""
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t + t2 - 0.5 * t3
    w1 = 1.0 - 2.5 * t2 + 1.5 * t3
    w2 = 0.5 * t + 2.0 * t2 - 1.5 * t3
    w3 = -0.5 * t2 + 0.5 * t3
    return (w0, w1, w2, w3)


def _shift_frames_mlx(
    frames: np.ndarray, shifts_dy_dx: np.ndarray, *, order: int = 3
) -> np.ndarray:
    """Batched sub-pixel image shifting on Apple Silicon GPU via MLX."""
    import mlx.core as mx

    n, h, w = frames.shape
    out = np.empty((n, h, w), dtype=np.float32)

    base_y = mx.arange(h, dtype=mx.float32)[None, :, None]  # (1, H, 1)
    base_x = mx.arange(w, dtype=mx.float32)[None, None, :]  # (1, 1, W)
    batch = 128

    for b0 in range(0, n, batch):
        b1 = min(n, b0 + batch)
        b_len = b1 - b0
        f_mx = mx.array(frames[b0:b1].astype(np.float32))
        dy = mx.array(shifts_dy_dx[b0:b1, 0].astype(np.float32))[:, None, None]
        dx = mx.array(shifts_dy_dx[b0:b1, 1].astype(np.float32))[:, None, None]

        # Output pixel (y, x) samples input at (y - dy, x - dx)
        sy = base_y - dy  # (B, H, 1)
        sx = base_x - dx  # (B, 1, W)
        y0 = mx.floor(sy).astype(mx.int32)
        x0 = mx.floor(sx).astype(mx.int32)
        fy = sy - y0.astype(mx.float32)
        fx = sx - x0.astype(mx.float32)

        batch_idx = mx.arange(b_len, dtype=mx.int32)[:, None, None]
        valid = (sy >= 0.0) & (sy <= h - 1.0) & (sx >= 0.0) & (sx <= w - 1.0)

        if order <= 1:
            # Fast bilinear interpolation
            ya = mx.clip(y0, 0, h - 1)
            yb = mx.clip(y0 + 1, 0, h - 1)
            xa = mx.clip(x0, 0, w - 1)
            xb = mx.clip(x0 + 1, 0, w - 1)

            v00 = f_mx[batch_idx, ya, xa]
            v01 = f_mx[batch_idx, ya, xb]
            v10 = f_mx[batch_idx, yb, xa]
            v11 = f_mx[batch_idx, yb, xb]

            res = (
                (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01)
                + fy * ((1.0 - fx) * v10 + fx * v11)
            )
        else:
            # 4x4 Catmull-Rom bicubic interpolation (sharp, zero ringing)
            wy_list = _catmull_rom_weights(fy)
            wx_list = _catmull_rom_weights(fx)
            y_idx = [mx.clip(y0 + o, 0, h - 1) for o in (-1, 0, 1, 2)]
            x_idx = [mx.clip(x0 + o, 0, w - 1) for o in (-1, 0, 1, 2)]

            res = mx.zeros((b_len, h, w), dtype=mx.float32)
            for iy in range(4):
                row_acc = mx.zeros((b_len, h, w), dtype=mx.float32)
                for ix in range(4):
                    row_acc = row_acc + wx_list[ix] * f_mx[batch_idx, y_idx[iy], x_idx[ix]]
                res = res + wy_list[iy] * row_acc

        res = mx.where(valid, res, 0.0)
        mx.eval(res)
        out[b0:b1] = np.asarray(res)

    return out


def shift_frames_batch(
    frames: np.ndarray,
    shifts_dy_dx: np.ndarray,
    *,
    order: int = 3,
    backend: str = "auto",
) -> np.ndarray:
    """Shift each frame i by (dy_i, dx_i) using MLX GPU or SciPy CPU."""
    active = resolve_backend(backend)
    if active == "mlx":
        return _shift_frames_mlx(frames, shifts_dy_dx, order=order)

    out = np.empty_like(frames, dtype=np.float32)
    for i in range(len(frames)):
        out[i] = scipy_shift(
            frames[i],
            shift=(float(shifts_dy_dx[i, 0]), float(shifts_dy_dx[i, 1])),
            order=order,
            mode="constant",
            cval=0.0,
        )
    return out


def _gaussian_filter_3d_mlx(
    cube: np.ndarray, sigma_t: float, sigma_xy: float
) -> np.ndarray:
    """Separable 3D Gaussian filter on Apple Silicon GPU via MLX conv1d / conv2d."""
    import mlx.core as mx

    n, h, w = cube.shape
    x = mx.array(cube.astype(np.float32))

    # 1. Spatial separable Gaussian via conv2d on (N, H, W, 1)
    if sigma_xy > 0.0:
        k_xy = _gaussian_kernel_1d(sigma_xy)
        rad = len(k_xy) // 2
        x4 = x[:, :, :, None]

        # Y pass
        if rad > 0:
            x4 = mx.pad(x4, [(0, 0), (rad, rad), (0, 0), (0, 0)], mode="edge")
        wy = mx.array(k_xy.reshape(1, len(k_xy), 1, 1))
        x4 = mx.conv2d(x4, wy, padding=0)

        # X pass
        if rad > 0:
            x4 = mx.pad(x4, [(0, 0), (0, 0), (rad, rad), (0, 0)], mode="edge")
        wx = mx.array(k_xy.reshape(1, 1, len(k_xy), 1))
        x4 = mx.conv2d(x4, wx, padding=0)
        x = x4[:, :, :, 0]

    # 2. Temporal 1D Gaussian along axis 0 via conv1d on (H*W, N, 1)
    if sigma_t > 0.0 and n > 1:
        k_t = _gaussian_kernel_1d(sigma_t)
        rad_t = len(k_t) // 2
        xt = mx.transpose(x, (1, 2, 0)).reshape(h * w, n, 1)
        if rad_t > 0:
            xt = mx.pad(xt, [(0, 0), (rad_t, rad_t), (0, 0)], mode="edge")
        wt = mx.array(k_t.reshape(1, len(k_t), 1))
        xt = mx.conv1d(xt, wt, padding=0)
        x = mx.transpose(xt.reshape(h, w, n), (2, 0, 1))

    mx.eval(x)
    return np.asarray(x)


def median_axis0(cube: np.ndarray, *, backend: str = "auto") -> np.ndarray:
    """Compute exact pixelwise median along axis 0 on MLX Metal GPU (mx.partition) or CPU."""
    active = resolve_backend(backend)
    n = cube.shape[0]
    if n == 0:
        return np.zeros(cube.shape[1:], dtype=np.float32)
    if active == "mlx":
        import mlx.core as mx

        x = mx.array(cube.astype(np.float32))
        mid = n // 2
        part = mx.partition(x, kth=mid, axis=0)
        med = part[mid]
        mx.eval(med)
        return np.asarray(med, dtype=np.float32)
    return np.median(cube, axis=0).astype(np.float32)


def vectorized_planet_centroids(
    sub_frames: np.ndarray, *, backend: str = "auto"
) -> np.ndarray:
    """Compute thresholded intensity-weighted planet centroids (cy, cx) for all frames in one pass."""
    n, h, w = sub_frames.shape
    active = resolve_backend(backend)
    if active == "mlx":
        import mlx.core as mx

        x = mx.array(sub_frames.astype(np.float32))
        peaks = mx.max(x, axis=(1, 2), keepdims=True)
        thresh = mx.maximum(peaks * 0.2, 50.0)
        weights = mx.where(x > thresh, mx.maximum(x, 0.0), 0.0)
        w_sum = mx.sum(weights, axis=(1, 2))
        yy = mx.arange(h, dtype=mx.float32)[None, :, None]
        xx = mx.arange(w, dtype=mx.float32)[None, None, :]
        cy = mx.sum(weights * yy, axis=(1, 2)) / mx.maximum(w_sum, 1e-6)
        cx = mx.sum(weights * xx, axis=(1, 2)) / mx.maximum(w_sum, 1e-6)
        cy = mx.where(w_sum > 0, cy, (h - 1) / 2.0)
        cx = mx.where(w_sum > 0, cx, (w - 1) / 2.0)
        res = mx.stack([cy, cx], axis=1)
        mx.eval(res)
        return np.asarray(res, dtype=np.float64)

    # Fast vectorized NumPy path (eliminates per-frame Python loop)
    peaks = np.max(sub_frames, axis=(1, 2), keepdims=True)
    thresh = np.maximum(peaks * 0.2, 50.0)
    weights = np.where(sub_frames > thresh, np.clip(sub_frames, 0.0, None), 0.0)
    w_sum = np.sum(weights, axis=(1, 2))
    yy = np.arange(h, dtype=np.float32)[None, :, None]
    xx = np.arange(w, dtype=np.float32)[None, None, :]
    safe_sum = np.maximum(w_sum, 1e-6)
    cy = np.where(w_sum > 0, np.sum(weights * yy, axis=(1, 2)) / safe_sum, (h - 1) / 2.0)
    cx = np.where(w_sum > 0, np.sum(weights * xx, axis=(1, 2)) / safe_sum, (w - 1) / 2.0)
    return np.stack([cy, cx], axis=1).astype(np.float64)


def gaussian_filter_3d(
    cube: np.ndarray,
    *,
    sigma_t: float,
    sigma_xy: float,
    backend: str = "auto",
) -> np.ndarray:
    """Apply a 3D separable Gaussian filter to a (N, H, W) cube."""
    active = resolve_backend(backend)
    if active == "mlx":
        return _gaussian_filter_3d_mlx(cube, sigma_t=sigma_t, sigma_xy=sigma_xy)
    return gaussian_filter(cube, sigma=(sigma_t, sigma_xy, sigma_xy)).astype(np.float32)
