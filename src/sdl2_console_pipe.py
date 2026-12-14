#!/usr/bin/env python3
"""Custom SDL2 / NumPy raw-RGBA frame generator for synapsMIX pipe backend."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
import random
import sys
import wave
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from console_visuals_modes import VISUAL_MODES, render_mode_rgb


@dataclass(frozen=True)
class ConsoleRenderCache:
    """Precomputed spatial arrays so per-frame work only evaluates time-varying terms."""

    width: int
    height: int
    fps: int
    bpm: float
    nx: np.ndarray
    ny: np.ndarray
    raster_grid: np.ndarray
    scanline: np.ndarray
    alpha: np.ndarray


@dataclass(frozen=True)
class AudioEnvelopes:
    """Per-frame normalized overall energy and separate low-end/kick envelope."""

    energy: np.ndarray
    kick: np.ndarray


def build_render_cache(width: int, height: int, fps: int, bpm: float = 130.0) -> ConsoleRenderCache:
    y_idx = np.arange(height, dtype=np.float32)[:, None]
    x_idx = np.arange(width, dtype=np.float32)[None, :]

    nx = x_idx / max(1.0, float(width))
    ny = y_idx / max(1.0, float(height))

    grid_x = ((x_idx % 80.0) < 1.5).astype(np.float32)
    grid_y = ((y_idx % 80.0) < 1.5).astype(np.float32)
    grid = np.maximum(grid_x, grid_y) * 0.22

    raster_grid = np.empty((height, width, 3), dtype=np.float32)
    raster_grid[:, :, 0] = 5.0 + grid * 28.0
    raster_grid[:, :, 1] = 8.0 + grid * 95.0
    raster_grid[:, :, 2] = 18.0 + grid * 155.0

    scanline = (0.86 + 0.14 * np.sin(y_idx * math.pi)).astype(np.float32)
    alpha = np.full((height, width, 1), 255, dtype=np.uint8)

    return ConsoleRenderCache(
        width=width,
        height=height,
        fps=fps,
        bpm=bpm,
        nx=nx,
        ny=ny,
        raster_grid=raster_grid,
        scanline=scanline,
        alpha=alpha,
    )


def _low_end_kick_signal(samples: np.ndarray, sr: int) -> np.ndarray:
    """Extract a ~20-160 Hz low-end/kick signal via FFT spectral masking."""
    n = samples.size
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    freqs = np.fft.rfftfreq(n, d=1.0 / max(1, sr))
    spectrum = np.fft.rfft(samples)
    low_mask = ((freqs >= 20.0) & (freqs <= 160.0)).astype(np.float32)
    low_samples = np.fft.irfft(spectrum * low_mask, n=n).astype(np.float32)
    return low_samples


def estimate_audio_envelopes(
    audio_path: Path | None,
    fps: int,
    total_frames: int,
    bpm: float = 130.0,
) -> AudioEnvelopes:
    """Compute normalized per-frame energy and low-end/kick envelopes from WAV if available."""
    if total_frames <= 0:
        z = np.zeros(1, dtype=np.float32)
        return AudioEnvelopes(energy=z, kick=z)

    if audio_path and audio_path.is_file() and audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sampwidth == 2 and raw:
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if n_ch > 1:
                    samples = samples.reshape(-1, n_ch).mean(axis=1)
                samples_per_frame = max(1, int(sr / max(1, fps)))
                needed = total_frames * samples_per_frame
                if samples.size < needed:
                    samples = np.pad(samples, (0, needed - samples.size))
                else:
                    samples = samples[:needed]

                frames_mat = samples.reshape(total_frames, samples_per_frame)
                rms = np.sqrt(np.mean(frames_mat * frames_mat, axis=1))
                peak_rms = float(np.max(rms)) if rms.size > 0 else 0.0
                energy = (
                    np.clip(rms / peak_rms, 0.0, 1.0).astype(np.float32)
                    if peak_rms > 1e-6
                    else np.zeros(total_frames, dtype=np.float32)
                )

                low_sig = _low_end_kick_signal(samples, sr=sr)
                low_mat = low_sig.reshape(total_frames, samples_per_frame)
                low_rms = np.sqrt(np.mean(low_mat * low_mat, axis=1))
                baseline = np.convolve(low_rms, np.ones(5, dtype=np.float32) / 5.0, mode="same")
                kick_transient = np.maximum(0.0, low_rms - 0.65 * baseline)
                peak_kick = float(np.max(kick_transient)) if kick_transient.size > 0 else 0.0
                if peak_kick > 1e-6:
                    kick = np.power(np.clip(kick_transient / peak_kick, 0.0, 1.0), 0.75).astype(
                        np.float32
                    )
                else:
                    kick = energy.copy()

                return AudioEnvelopes(energy=energy, kick=kick)
        except Exception:
            pass

    t = np.arange(total_frames, dtype=np.float32) / max(1, fps)
    energy_fb = (0.55 + 0.35 * np.sin(t * 2.1) + 0.1 * np.cos(t * 6.3)).clip(0.0, 1.0)
    beat_phase = (t * (max(60.0, bpm) / 60.0)) % 1.0
    kick_fb = np.exp(-beat_phase * 7.5).astype(np.float32)
    return AudioEnvelopes(energy=energy_fb, kick=kick_fb)


def resolve_active_mode(
    base_mode: str,
    t: float,
    mode_cycle_sec: float = 0.0,
) -> str:
    """Resolve start mode and cycle cleanly through modes without repeated clustering."""
    pool = list(VISUAL_MODES) if VISUAL_MODES else ["console"]
    filter_raw = os.environ.get("SYNAPSMIX_MODE_FILTER", "").strip()
    if filter_raw:
        requested = [m.strip() for m in filter_raw.split(",") if m.strip() in pool]
        if requested:
            pool = requested

    run_seed_raw = os.environ.get("SYNAPSMIX_RANDOM_SEED", "").strip()
    base_seed = int(run_seed_raw) if run_seed_raw.isdigit() else 1337

    if not mode_cycle_sec or mode_cycle_sec <= 0.0:
        if base_mode in VISUAL_MODES:
            return base_mode
        rng = random.Random(base_seed)
        return rng.choice(pool)

    step_idx = int(max(0.0, t) // float(mode_cycle_sec))
    order: list[str] = []
    block = 0
    while len(order) <= step_idx:
        block_rng = random.Random(base_seed * 100003 + block * 7919)
        chunk = list(pool)
        block_rng.shuffle(chunk)
        if order and chunk and chunk[0] == order[-1] and len(chunk) > 1:
            chunk[0], chunk[-1] = chunk[-1], chunk[0]
        order.extend(chunk)
        block += 1

    return order[step_idx]

def render_console_frame_rgba(
    width: int,
    height: int,
    frame_idx: int,
    fps: int,
    energy: float,
    kick: float = 0.0,
    bpm: float = 130.0,
    mode: str = "console",
    mode_cycle_sec: float = 0.0,
    cache: ConsoleRenderCache | None = None,
) -> np.ndarray:
    """Render a dark high-contrast frame in the selected or cycled mode."""
    if cache is None or cache.width != width or cache.height != height or cache.fps != fps:
        cache = build_render_cache(width=width, height=height, fps=fps, bpm=bpm)

    t = frame_idx / max(1, fps)
    beat_phase = (t * (bpm / 60.0)) % 1.0
    phase_pulse = math.exp(-beat_phase * 5.0)
    kick_clamped = max(0.0, min(1.5, float(kick)))
    kick_boost = min(1.4, kick_clamped)
    beat_pulse = max(phase_pulse * (0.35 + 0.65 * energy), kick_clamped * 1.15)

    active_mode = resolve_active_mode(mode, t=t, mode_cycle_sec=mode_cycle_sec)
    rgb = render_mode_rgb(
        mode=active_mode,
        cache=cache,
        t=t,
        energy=energy,
        kick_boost=kick_boost,
        beat_pulse=beat_pulse,
    )
    rgb = np.clip(rgb * cache.scanline[:, :, None], 0, 255).astype(np.uint8)
    rgba = np.concatenate((rgb, cache.alpha), axis=2)
    return rgba


def _safe_chunk_size(width: int, height: int, workers: int) -> int:
    """Keep chunk memory small on high-resolution renders to avoid OOM SIGKILL (-9)."""
    pixels = max(1, width * height)
    # Target roughly <= 32 MB per worker chunk in raw/float working buffers
    approx_frame_mb = (pixels * 16.0) / (1024.0 * 1024.0)
    max_by_mem = max(1, int(32.0 / max(0.5, approx_frame_mb)))
    return max(1, min(8, max_by_mem, max(1, workers * 2)))


def _render_chunk_bytes(
    start_idx: int,
    end_idx: int,
    width: int,
    height: int,
    fps: int,
    bpm: float,
    mode: str,
    mode_cycle_sec: float,
    energy_chunk: np.ndarray,
    kick_chunk: np.ndarray,
    cache: ConsoleRenderCache,
) -> bytes:
    parts: list[bytes] = []
    for local_i, idx in enumerate(range(start_idx, end_idx)):
        env_val = float(energy_chunk[local_i])
        kick_val = float(kick_chunk[local_i])
        frame = render_console_frame_rgba(
            width=width,
            height=height,
            frame_idx=idx,
            fps=fps,
            energy=env_val,
            kick=kick_val,
            bpm=bpm,
            mode=mode,
            mode_cycle_sec=mode_cycle_sec,
            cache=cache,
        )
        parts.append(frame.tobytes())
        del frame
    return b"".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream dark console RGBA frames to stdout for synapsMIX pipe backend"
    )
    parser.add_argument(
        "--width",
        type=int,
        default=int(os.environ.get("SYNAPSMIX_WIDTH", "1280")),
    )
    parser.add_argument(
        "--height",
        type=int,
        default=int(os.environ.get("SYNAPSMIX_HEIGHT", "720")),
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=int(os.environ.get("SYNAPSMIX_FPS", "30")),
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Total duration in seconds to stream",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        default=Path(os.environ["SYNAPSMIX_AUDIO"]) if os.environ.get("SYNAPSMIX_AUDIO") else None,
        help="Optional audio WAV path for envelope & low-end kick modulation",
    )
    parser.add_argument("--bpm", type=float, default=130.0)
    parser.add_argument(
        "--mode",
        choices=list(VISUAL_MODES),
        default=os.environ.get("SYNAPSMIX_VISUAL_MODE", "console"),
        help=f"Start/visual mode: {', '.join(VISUAL_MODES)}",
    )
    parser.add_argument(
        "--mode-cycle",
        type=float,
        default=float(os.environ.get("SYNAPSMIX_MODE_CYCLE", "0")),
        help="Auto-cycle through all visualiser modes every N seconds (0 = fixed --mode)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(2, max(1, os.cpu_count() or 1)),
        help="Worker threads for chunked frame rendering (1 = single-threaded)",
    )
    args = parser.parse_args()

    width = max(64, args.width)
    height = max(64, args.height)
    fps = max(1, args.fps)
    total_frames = max(1, int(round(max(0.1, args.duration) * fps)))
    workers = max(1, args.workers)
    mode_cycle_sec = max(0.0, float(args.mode_cycle))

    envelopes = estimate_audio_envelopes(
        args.audio,
        fps=fps,
        total_frames=total_frames,
        bpm=args.bpm,
    )
    cache = build_render_cache(width=width, height=height, fps=fps, bpm=args.bpm)
    out_buf = sys.stdout.buffer

    chunk_size = _safe_chunk_size(width=width, height=height, workers=workers)
    ranges = [
        (start, min(total_frames, start + chunk_size))
        for start in range(0, total_frames, chunk_size)
    ]

    try:
        if workers == 1 or len(ranges) == 1:
            for start, end in ranges:
                chunk_bytes = _render_chunk_bytes(
                    start_idx=start,
                    end_idx=end,
                    width=width,
                    height=height,
                    fps=fps,
                    bpm=args.bpm,
                    mode=args.mode,
                    mode_cycle_sec=mode_cycle_sec,
                    energy_chunk=envelopes.energy[start:end],
                    kick_chunk=envelopes.kick[start:end],
                    cache=cache,
                )
                out_buf.write(chunk_bytes)
                del chunk_bytes
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = [
                    pool.submit(
                        _render_chunk_bytes,
                        start,
                        end,
                        width,
                        height,
                        fps,
                        args.bpm,
                        args.mode,
                        mode_cycle_sec,
                        envelopes.energy[start:end],
                        envelopes.kick[start:end],
                        cache,
                    )
                    for start, end in ranges
                ]
                for fut in pending:
                    chunk_bytes = fut.result()
                    out_buf.write(chunk_bytes)
                    del chunk_bytes
    except BrokenPipeError:
        pass
    finally:
        try:
            out_buf.flush()
        except Exception:
            pass


if __name__ == "__main__":
    main()
