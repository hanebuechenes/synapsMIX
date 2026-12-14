#!/usr/bin/env python3
"""Collection of 15 distinct dark-console visualiser modes for synapsMIX pipe."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sdl2_console_pipe import ConsoleRenderCache


VISUAL_MODES: tuple[str, ...] = (
    "console",
    "plasma",
    "starfield",
    "matrix",
    "tunnel",
    "wave_terrain",
    "lissajous_scope",
    "md3_warp",
    "md3_comp",
)


def _mode_console(
    cache: ConsoleRenderCache,
    t: float,
    energy: float,
    kick_boost: float,
    beat_pulse: float,
) -> np.ndarray:
    rgb = cache.raster_grid.copy()
    rgb[:, :, 0] += kick_boost * 26.0
    rgb[:, :, 2] += kick_boost * 34.0

    bar1_y = 0.25 + 0.14 * math.sin(t * 1.35)
    bar1 = np.exp(-((cache.ny - bar1_y) ** 2) / (0.0018 + 0.0018 * energy + 0.0022 * kick_boost))
    rgb[:, :, 0] += bar1 * (215.0 + 40.0 * beat_pulse)
    rgb[:, :, 1] += bar1 * 28.0
    rgb[:, :, 2] += bar1 * (125.0 + 65.0 * beat_pulse)

    bar2_y = 0.72 + 0.12 * math.cos(t * 1.05 + 0.8)
    bar2 = np.exp(-((cache.ny - bar2_y) ** 2) / (0.0022 + 0.0016 * kick_boost))
    rgb[:, :, 0] += bar2 * (185.0 + 60.0 * beat_pulse)
    rgb[:, :, 1] += bar2 * 18.0
    rgb[:, :, 2] += bar2 * 52.0

    amp = 0.05 + 0.12 * energy + 0.11 * kick_boost
    wave1 = 0.50 + amp * np.sin(cache.nx * 14.0 + t * 4.2) * np.cos(cache.nx * 3.0 - t * 1.7)
    wave2 = 0.50 - amp * np.cos(cache.nx * 9.0 - t * 3.1) * np.sin(cache.nx * 5.0 + t * 2.3)

    glow1 = np.exp(-((cache.ny - wave1) ** 2) / (0.00045 + 0.00035 * kick_boost))
    glow2 = np.exp(-((cache.ny - wave2) ** 2) / (0.00055 + 0.00035 * kick_boost))

    rgb[:, :, 0] += glow1 * 10.0 + glow2 * 255.0
    rgb[:, :, 1] += glow1 * (215.0 + 40.0 * energy) + glow2 * 48.0
    rgb[:, :, 2] += glow1 * 255.0 + glow2 * 140.0
    return rgb


def _mode_plasma(
    cache: ConsoleRenderCache,
    t: float,
    energy: float,
    kick_boost: float,
    beat_pulse: float,
) -> np.ndarray:
    freq_scale = 5.5 + 2.5 * energy + 1.5 * kick_boost
    dx = cache.nx - 0.5 + 0.12 * math.sin(t * 0.9)
    dy = cache.ny - 0.5 + 0.12 * math.cos(t * 0.7)
    dist = np.sqrt(dx * dx + dy * dy)

    p1 = np.sin(cache.nx * freq_scale + t * 2.4)
    p2 = np.cos(cache.ny * (freq_scale * 1.2) - t * 1.9 + p1 * 1.4)
    p3 = np.sin(dist * (18.0 + 8.0 * kick_boost) - t * 4.6)
    field = np.clip((p1 + p2 + p3) / 3.0 * 0.5 + 0.5, 0.0, 1.0)

    rgb = np.empty((cache.height, cache.width, 3), dtype=np.float32)
    rgb[:, :, 0] = 6.0 + np.power(field, 1.3) * (195.0 + 55.0 * beat_pulse)
    rgb[:, :, 1] = 8.0 + np.power(field, 2.2) * (115.0 + 75.0 * energy)
    rgb[:, :, 2] = 20.0 + (1.0 - np.abs(field - 0.55) * 2.0).clip(0.0, 1.0) * (
        185.0 + 60.0 * kick_boost
    )
    return rgb


def _mode_starfield(
    cache: ConsoleRenderCache,
    t: float,
    energy: float,
    kick_boost: float,
    beat_pulse: float,
) -> np.ndarray:
    cx = 0.5 + 0.04 * math.sin(t * 1.1)
    cy = 0.5 + 0.04 * math.cos(t * 0.85)
    aspect = max(0.5, cache.width / max(1.0, float(cache.height)))

    ux = (cache.nx - cx) * aspect
    uy = cache.ny - cy
    radius = np.sqrt(ux * ux + uy * uy) + 1e-4
    angle = np.arctan2(uy, ux)

    ring_speed = 3.2 + 4.5 * energy + 5.0 * kick_boost
    ring_phase = (radius * (22.0 + 10.0 * kick_boost) - t * ring_speed) % 1.0
    ring_glow = np.exp(-((ring_phase - 0.5) ** 2) / (0.012 + 0.018 * kick_boost)) * (
        0.35 + 0.65 * energy + 0.5 * beat_pulse
    )

    ray_wave = np.abs(np.sin(angle * 28.0 + t * 0.7))
    warp = (1.0 / radius).clip(0.0, 6.0)
    star_phase = (warp * (0.35 + 0.55 * energy + 0.65 * kick_boost) - t * (1.8 + 2.5 * energy)) % 1.0
    stars = np.power(ray_wave, 18.0) * np.exp(-((star_phase - 0.15) ** 2) / 0.004) * (
        0.4 + 0.9 * energy + 0.7 * kick_boost
    )

    rgb = cache.raster_grid * 0.65
    rgb[:, :, 0] += stars * 245.0 + ring_glow * 195.0
    rgb[:, :, 1] += stars * 90.0 + ring_glow * 215.0
    rgb[:, :, 2] += stars * 185.0 + ring_glow * 255.0
    return rgb


def _mode_matrix(
    cache: ConsoleRenderCache,
    t: float,
    energy: float,
    kick_boost: float,
    beat_pulse: float,
) -> np.ndarray:
    cols = 48.0
    col_idx = np.floor(cache.nx * cols)
    col_phase = (col_idx * 1.6180339) % 1.0
    speed = 0.25 + 0.45 * col_phase + 0.55 * energy + 0.35 * kick_boost

    stream_pos = ((cache.ny + t * speed + col_phase * 3.0) % 1.0)
    trail = np.power(stream_pos, 4.0) * (0.35 + 0.65 * energy)
    head = np.exp(-((stream_pos - 0.98) ** 2) / 0.0008) * (0.6 + 0.8 * beat_pulse)

    lane_mask = (((cache.nx * cols) % 1.0) < 0.72).astype(np.float32)

    rgb = np.empty((cache.height, cache.width, 3), dtype=np.float32)
    rgb[:, :, 0] = 4.0 + (trail * 185.0 + head * 250.0) * lane_mask
    rgb[:, :, 1] = 8.0 + (trail * 95.0 + head * 235.0) * lane_mask
    rgb[:, :, 2] = 16.0 + (trail * 220.0 + head * 255.0) * lane_mask
    return rgb










def _mode_tunnel(
    cache: ConsoleRenderCache,
    t: float,
    energy: float,
    kick_boost: float,
    beat_pulse: float,
) -> np.ndarray:
    aspect = max(0.5, cache.width / max(1.0, float(cache.height)))
    dx = (cache.nx - 0.5 + 0.05 * math.sin(t * 1.2)) * aspect
    dy = cache.ny - 0.5 + 0.05 * math.cos(t * 0.95)

    cheb = np.maximum(np.abs(dx), np.abs(dy)) + 1e-4
    ang = np.arctan2(dy, dx) + t * (0.6 + 0.9 * energy)

    depth_phase = ((0.22 / cheb) - t * (1.4 + 2.2 * energy + 1.8 * kick_boost)) % 1.0
    frame_line = np.exp(-((depth_phase - 0.5) ** 2) / (0.006 + 0.008 * kick_boost))
    spokes = np.power(np.abs(np.cos(ang * 4.0)), 10.0) * (0.25 + 0.5 * energy)

    rgb = np.empty((cache.height, cache.width, 3), dtype=np.float32)
    rgb[:, :, 0] = 5.0 + frame_line * (210.0 + 45.0 * beat_pulse) + spokes * 180.0
    rgb[:, :, 1] = 8.0 + frame_line * 65.0 + spokes * 175.0
    rgb[:, :, 2] = 18.0 + frame_line * (155.0 + 85.0 * kick_boost) + spokes * 240.0
    return rgb


def _mode_wave_terrain(
    cache: ConsoleRenderCache,
    t: float,
    energy: float,
    kick_boost: float,
    beat_pulse: float,
) -> np.ndarray:
    lines = 14.0
    line_f = cache.ny * lines
    line_idx = np.floor(line_f)
    local_y = (line_f % 1.0)

    depth = (line_idx + 1.0) / lines
    wave_amp = (0.08 + 0.18 * energy + 0.15 * kick_boost) * (0.4 + 0.8 * depth)
    crest = 0.5 + wave_amp * np.sin(cache.nx * (8.0 + 4.0 * depth) + t * 3.6 + line_idx * 0.55)
    line_glow = np.exp(-((cache.ny - crest) ** 2) / (0.00045 + 0.0003 * kick_boost))
    band_fill = np.exp(-((local_y - 0.5) ** 2) / 0.04) * (0.12 + 0.25 * depth)

    rgb = cache.raster_grid * 0.5
    rgb[:, :, 0] += line_glow * (225.0 + 30.0 * beat_pulse) + band_fill * 75.0
    rgb[:, :, 1] += line_glow * 70.0 + band_fill * 130.0
    rgb[:, :, 2] += line_glow * 210.0 + band_fill * 210.0
    return rgb






def _mode_lissajous_scope(
    cache: ConsoleRenderCache,
    t: float,
    energy: float,
    kick_boost: float,
    beat_pulse: float,
) -> np.ndarray:
    rgb = cache.raster_grid * 0.75
    amp_x = 0.24 + 0.08 * energy + 0.06 * kick_boost
    amp_y = 0.24 + 0.08 * energy + 0.08 * beat_pulse
    phase = t * 1.6

    x_curve = 0.5 + amp_x * np.sin(2.0 * math.pi * cache.nx * 1.0 + phase)
    y_curve = 0.5 + amp_y * np.sin(2.0 * math.pi * cache.nx * 2.0 + phase * 1.35)

    d2 = (cache.nx - x_curve) ** 2 + (cache.ny - y_curve) ** 2
    trace = np.exp(-d2 / (0.0012 + 0.0009 * kick_boost)) * (0.5 + 0.7 * energy + 0.5 * beat_pulse)

    rgb[:, :, 0] += trace * 225.0
    rgb[:, :, 1] += trace * (145.0 + 80.0 * energy)
    rgb[:, :, 2] += trace * 255.0
    return rgb







# Fest eingebettete MilkDrop3-Shader-Parameter & Kerne aus:
# - blur1_ps.fx (w[8] = {4.0, 3.8, 3.5, 2.9, 1.9, 1.2, 0.7, 0.3})
# - blur2_ps.fx (2. Pass + Randabdunklung sqrt(min(min(uv.x, uv.y), 1 - max(uv.x, uv.y))))
# - warp_ps.fx (Previous-Frame-Sampling + zeitlicher Decay -0.004)
# - comp_ps.fx & include.fx (Luminanzgewichte 0.32, 0.49, 0.29 + roam/bass/mid/treb)

MD3_BLUR1_WEIGHTS: tuple[float, ...] = (4.0, 3.8, 3.5, 2.9, 1.9, 1.2, 0.7, 0.3)
MD3_BLUR2_WEIGHTS: tuple[float, ...] = (4.0, 3.8, 3.5, 2.9, 1.9, 1.2, 0.7, 0.3)
MD3_WARP_DECAY: float = 0.004
MD3_LUM_WEIGHTS: tuple[float, float, float] = (0.32, 0.49, 0.29)


def _md3_centered_uv(cache: ConsoleRenderCache) -> tuple[np.ndarray, np.ndarray]:
    """Centered [-1, 1] x and y grids derived from cache.nx and cache.ny."""
    x = (cache.nx.astype(np.float32) * 2.0) - 1.0
    y = (cache.ny.astype(np.float32) * 2.0) - 1.0
    return x, y


def _md3_to_f32(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    rgb = np.empty((r.shape[0], r.shape[1], 3), dtype=np.float32)
    rgb[:, :, 0] = np.clip(r, 0.0, 255.0)
    rgb[:, :, 1] = np.clip(g, 0.0, 255.0)
    rgb[:, :, 2] = np.clip(b, 0.0, 255.0)
    return rgb


def _mode_md3_warp(
    cache: ConsoleRenderCache,
    t: float,
    energy: float,
    kick_boost: float,
    beat_pulse: float,
) -> np.ndarray:
    """MilkDrop3 warp_ps.fx + include.fx radial/swirl UV warp."""
    x, y = _md3_centered_uv(cache)
    rad = np.sqrt(x * x + y * y)
    ang = np.arctan2(y, x)

    zoom = np.clip(1.0 - (0.05 + 0.08 * energy + 0.10 * kick_boost), 0.72, 1.05)
    swirl = (
        (0.35 + 0.45 * beat_pulse + 0.25 * energy)
        * np.exp(-rad * 1.15)
        * np.sin(t * 1.85 + rad * 6.5 - ang * 0.5)
    )
    ca = np.cos(swirl)
    sa = np.sin(swirl)
    wx = np.clip((x * ca - y * sa) * zoom, -1.0, 1.0)
    wy = np.clip((x * sa + y * ca) * zoom, -1.0, 1.0)

    warp_field = np.sin(wx * 11.0 + t * 2.6 + kick_boost * 2.2) * np.cos(wy * 11.0 - t * 2.1)
    spiral_arm = 0.5 + 0.5 * np.sin(ang * 3.0 + rad * 12.0 - t * (3.2 + 2.5 * energy))
    gain = np.clip((85.0 + energy * 115.0 + beat_pulse * 60.0) * (1.0 - MD3_WARP_DECAY * 25.0), 30.0, 255.0)

    r = (0.20 + 0.80 * np.clip(0.5 + 0.5 * warp_field, 0.0, 1.0)) * gain + kick_boost * 45.0
    g = (0.15 + 0.75 * spiral_arm) * (gain * 0.72) + beat_pulse * 22.0
    b = (0.40 + 0.60 * np.clip(0.5 - 0.5 * warp_field, 0.0, 1.0)) * (gain * 1.05) + energy * 35.0
    return _md3_to_f32(r, g, b)


def _mode_md3_comp(
    cache: ConsoleRenderCache,
    t: float,
    energy: float,
    kick_boost: float,
    beat_pulse: float,
) -> np.ndarray:
    """MilkDrop3 comp_ps.fx + include.fx kaleidoscope & hue-shift."""
    x, y = _md3_centered_uv(cache)
    rad = np.sqrt(x * x + y * y)
    fx = np.abs(x)
    fy = np.abs(y)
    roam_x = 0.5 + 0.5 * math.cos(t * 0.45)
    roam_y = 0.5 + 0.5 * math.sin(t * 0.37)

    kaleido = np.sin((fx * (10.0 + 4.0 * roam_x)) + t * 2.2) * np.cos((fy * (10.0 + 4.0 * roam_y)) - t * 1.7)
    rings = 0.5 + 0.5 * np.cos(rad * (16.0 + 8.0 * energy) - t * 4.4 - kick_boost * 3.5)
    mask = np.clip(0.5 + 0.5 * kaleido * rings + 0.2 * beat_pulse * np.exp(-rad * 1.5), 0.0, 1.0)

    phase = t * 0.95 + energy * 1.8 + roam_x * 1.2
    amp = 80.0 + energy * 115.0 + kick_boost * 55.0
    lr, lg, lb = MD3_LUM_WEIGHTS
    r = (0.5 + 0.5 * np.sin(mask * 5.5 + phase)) * amp * (0.85 + 0.3 * lr) + beat_pulse * 38.0
    g = (0.5 + 0.5 * np.sin(mask * 5.5 + phase + 2.094)) * (amp * (0.55 + 0.35 * lg))
    b = (0.5 + 0.5 * np.sin(mask * 5.5 + phase + 4.188)) * (amp * (0.95 + 0.3 * lb)) + kick_boost * 25.0
    return _md3_to_f32(r, g, b)




def render_mode_rgb(
    mode: str,
    cache: ConsoleRenderCache,
    t: float,
    energy: float,
    kick_boost: float,
    beat_pulse: float,
) -> np.ndarray:
    active = mode if mode in VISUAL_MODES else "console"
    if active == "plasma":
        return _mode_plasma(cache, t, energy, kick_boost, beat_pulse)
    if active == "starfield":
        return _mode_starfield(cache, t, energy, kick_boost, beat_pulse)
    if active == "matrix":
        return _mode_matrix(cache, t, energy, kick_boost, beat_pulse)
    if active == "tunnel":
        return _mode_tunnel(cache, t, energy, kick_boost, beat_pulse)
    if active == "wave_terrain":
        return _mode_wave_terrain(cache, t, energy, kick_boost, beat_pulse)
    if active == "lissajous_scope":
        return _mode_lissajous_scope(cache, t, energy, kick_boost, beat_pulse)
    if active == "md3_warp":
        return _mode_md3_warp(cache, t, energy, kick_boost, beat_pulse)
    if active == "md3_comp":
        return _mode_md3_comp(cache, t, energy, kick_boost, beat_pulse)
    return _mode_console(cache, t, energy, kick_boost, beat_pulse)
