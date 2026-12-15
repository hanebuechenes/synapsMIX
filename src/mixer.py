#!/usr/bin/env python3
"""Smart beat-synced mix builder and two-pass loudnorm processor for synapsMIX."""

from __future__ import annotations

import argparse
import json
import math
import numpy as np
import re
import subprocess
from pathlib import Path

def format_ts(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"

def clean_track_display_name(raw_name: str, strip_slice_prefix: bool = False) -> str:
    """Remove internal slice suffixes like `_mid30s` (and optional leading `01_`)."""
    cleaned = re.sub(r"_mid\d+s$", "", raw_name, flags=re.IGNORECASE)
    if strip_slice_prefix:
        cleaned = re.sub(r"^\d{2}_", "", cleaned)
    return cleaned.strip() or raw_name

def snap_time_to_candidates(
    target_sec: float,
    candidates: list[float],
    min_sec: float,
    max_sec: float,
    fallback_step: float = 0.5,
) -> float:
    """Snap `target_sec` to the nearest beat/bar candidate inside [min_sec, max_sec]."""
    clamped_min = max(0.0, min_sec)
    clamped_max = max(clamped_min, max_sec)
    clamped_target = max(clamped_min, min(clamped_max, target_sec))

    valid = [float(t) for t in candidates if clamped_min <= float(t) <= clamped_max]
    if valid:
        best = min(valid, key=lambda t: abs(t - clamped_target))
        return round(best, 3)

    if fallback_step > 0:
        snapped = round(round(clamped_target / fallback_step) * fallback_step, 3)
        return max(clamped_min, min(clamped_max, snapped))
    return round(clamped_target, 3)

def _pick_energy_aware_out_point(
    meta: dict,
    duration: float,
    crossfade_sec: float,
    max_track_sec: float | None = None,
) -> float:
    """Pick a musical exit point (end of active segment) snapped to a beat/bar."""
    bpm = float(meta.get("bpm") or 128.0)
    beat_sec = 60.0 / max(60.0, min(200.0, bpm))
    beats = [float(x) for x in (meta.get("beats_sec") or [])]
    bars = [float(x) for x in (meta.get("bars_sec") or [])]
    energy = [float(x) for x in (meta.get("energy_curve") or [])]

    min_exit = min(duration, max(crossfade_sec + 2.0, duration * 0.35))
    ideal_exit = duration
    if max_track_sec and max_track_sec > 0:
        ideal_exit = min(duration, max_track_sec)

    # If we have an energy curve, prefer a lower-energy window near the end of the target range
    if len(energy) >= 6:
        search_start = max(min_exit, ideal_exit - max(24.0, beat_sec * 32))
        search_end = max(search_start, ideal_exit)
        best_t = ideal_exit
        best_score = float("inf")
        grid_step = max(beat_sec * 4, 1.0)
        t = search_start
        while t <= search_end + 1e-6:
            idx = min(len(energy) - 1, int((t / max(0.1, duration)) * len(energy)))
            e_val = energy[idx]
            # Slight preference for staying closer to ideal_exit while avoiding high energy peaks
            dist_penalty = abs(t - ideal_exit) * 0.015
            score = e_val + dist_penalty
            if score < best_score:
                best_score = score
                best_t = t
            t += grid_step
        ideal_exit = best_t

    candidates = bars if len(bars) >= 2 else beats
    return snap_time_to_candidates(
        target_sec=ideal_exit,
        candidates=candidates,
        min_sec=min_exit,
        max_sec=duration,
        fallback_step=beat_sec,
    )

def _pick_energy_aware_in_point(
    meta: dict,
    duration: float,
    crossfade_sec: float,
) -> float:
    """Pick a clean entry point on the incoming track snapped to a beat/bar."""
    bpm = float(meta.get("bpm") or 128.0)
    beat_sec = 60.0 / max(60.0, min(200.0, bpm))
    beats = [float(x) for x in (meta.get("beats_sec") or [])]
    bars = [float(x) for x in (meta.get("bars_sec") or [])]
    energy = [float(x) for x in (meta.get("energy_curve") or [])]

    max_entry = max(0.0, duration - max(crossfade_sec + 2.0, duration * 0.25))
    ideal_entry = 0.0

    # If the very start has a sudden high-energy spike and later first 20% is calmer, step in cleanly
    if len(energy) >= 6 and max_entry > 4.0:
        early_slice = energy[: max(2, len(energy) // 5)]
        if early_slice[0] > 0.85:
            min_idx = int(np.argmin(early_slice)) if "np" in globals() else 0
            ideal_entry = (min_idx / max(1, len(energy))) * duration

    candidates = bars if len(bars) >= 2 else beats
    return snap_time_to_candidates(
        target_sec=ideal_entry,
        candidates=candidates,
        min_sec=0.0,
        max_sec=max_entry,
        fallback_step=beat_sec,
    )

TRANSITION_MODES: tuple[str, ...] = (
    "auto",
    "smooth_linear",
    "bass_swap",
    "lowpass_sweep",
    "highpass_wash",
    "filter_sweep_dual",
    "echo_out_freeze",
    "dub_filter_drop",
    "eq_mid_dip",
    "hard_cut_phrase",
    "tension_build",
)

def _select_transition_mode(
    requested_mode: str,
    bpm_a: float,
    bpm_b: float,
    e_a: float,
    e_b: float,
    pair_index: int,
) -> str:
    mode = (requested_mode or "auto").strip().lower()
    if mode in TRANSITION_MODES and mode != "auto":
        return mode

    bpm_diff = abs(bpm_a - bpm_b)
    if bpm_diff >= 8.0 and (e_b - e_a) > 0.18:
        return "hard_cut_phrase"
    if e_a > 0.68 and e_b < 0.45:
        return "dub_filter_drop"
    if e_b - e_a > 0.22:
        return "tension_build"
    if bpm_diff <= 3.0 and min(e_a, e_b) >= 0.45:
        return "bass_swap"

    cycle = [
        "bass_swap",
        "filter_sweep_dual",
        "lowpass_sweep",
        "echo_out_freeze",
        "highpass_wash",
        "eq_mid_dip",
        "dub_filter_drop",
        "tension_build",
        "smooth_linear",
    ]
    return cycle[pair_index % len(cycle)]

def _render_transition_filter(
    prev_label: str,
    cur_label: str,
    out_label: str,
    d: float,
    mode: str,
) -> str:
    """Build level-safe ffmpeg audio filtergraph snippet for a transition mode."""
    d_val = max(0.08, float(d))
    d_str = f"{d_val:.3f}"
    m = (mode or "smooth_linear").strip().lower()

    if m == "hard_cut_phrase":
        return (
            f"[{prev_label}][{cur_label}]acrossfade=d=0.060:c1=tri:c2=tri[{out_label}]"
        )
    if m == "bass_swap":
        half = max(0.05, round(d_val * 0.5, 3))
        return (
            f"[{prev_label}]asplit=2[p_full][p_sub];"
            f"[{cur_label}]asplit=2[c_full][c_sub];"
            f"[p_sub]lowpass=f=140:p=2,afade=t=out:st={max(0.0, round(d_val - half, 3)):.3f}:d={half:.3f}:curve=qsin[ps_low];"
            f"[c_sub]lowpass=f=140:p=2,afade=t=in:st=0.000:d={half:.3f}:curve=qsin[cs_low];"
            f"[p_full][c_full]acrossfade=d={d_str}:c1=qsin:c2=qsin[mix_full];"
            f"[ps_low][cs_low]amix=inputs=2:normalize=0:duration=first:weights='0.85 0.85'[mix_low];"
            f"[mix_full][mix_low]amix=inputs=2:normalize=0:duration=first:weights='1.0 0.65'[{out_label}]"
        )
    if m == "lowpass_sweep":
        return (
            f"[{prev_label}]lowpass=f=850:p=2,afade=t=out:d={d_str}:curve=esin[p_lp];"
            f"[{cur_label}]afade=t=in:d={d_str}:curve=qsin[c_in];"
            f"[p_lp][c_in]amix=inputs=2:normalize=0:duration=first:weights='0.75 0.75'[{out_label}]"
        )
    if m == "highpass_wash":
        return (
            f"[{prev_label}]highpass=f=240:p=2,afade=t=out:d={d_str}:curve=log[p_hp];"
            f"[{cur_label}]afade=t=in:d={d_str}:curve=qsin[c_in];"
            f"[p_hp][c_in]amix=inputs=2:normalize=0:duration=first:weights='0.75 0.75'[{out_label}]"
        )
    if m == "filter_sweep_dual":
        return (
            f"[{prev_label}]highpass=f=260:p=2,afade=t=out:d={d_str}:curve=qsin[p_f];"
            f"[{cur_label}]lowpass=f=1350:p=2,afade=t=in:d={d_str}:curve=qsin[c_f];"
            f"[p_f][c_f]amix=inputs=2:normalize=0:duration=first:weights='0.72 0.72'[{out_label}]"
        )
    if m == "echo_out_freeze":
        return (
            f"[{prev_label}]lowpass=f=1100:p=2,afade=t=out:d={d_str}:curve=esin[p_ec];"
            f"[{cur_label}]afade=t=in:d={d_str}:curve=qsin[c_in];"
            f"[p_ec][c_in]amix=inputs=2:normalize=0:duration=first:weights='0.72 0.75'[{out_label}]"
        )
    if m == "dub_filter_drop":
        return (
            f"[{prev_label}]lowpass=f=520:p=2,afade=t=out:d={d_str}:curve=log[p_dub];"
            f"[{cur_label}]afade=t=in:d={d_str}:curve=qsin[c_in];"
            f"[p_dub][c_in]amix=inputs=2:normalize=0:duration=first:weights='0.72 0.75'[{out_label}]"
        )
    if m == "eq_mid_dip":
        return (
            f"[{prev_label}]equalizer=f=1100:t=q:w=1.3:g=-4.5,afade=t=out:d={d_str}:curve=qsin[p_eq];"
            f"[{cur_label}]equalizer=f=1100:t=q:w=1.3:g=-3.0,afade=t=in:d={d_str}:curve=qsin[c_eq];"
            f"[p_eq][c_eq]amix=inputs=2:normalize=0:duration=first:weights='0.75 0.75'[{out_label}]"
        )
    if m == "tension_build":
        return (
            f"[{prev_label}]treble=g=2.5:f=4000,afade=t=out:d={d_str}:curve=exp[p_tb];"
            f"[{cur_label}]afade=t=in:d={d_str}:curve=qsin[c_in];"
            f"[p_tb][c_in]amix=inputs=2:normalize=0:duration=first:weights='0.72 0.75'[{out_label}]"
        )
    return f"[{prev_label}][{cur_label}]acrossfade=d={d_str}:c1=qsin:c2=qsin[{out_label}]"

def _beat_aligned_xfade_duration(
    bpm_a: float,
    bpm_b: float,
    requested_sec: float,
    seg_a_dur: float,
    seg_b_dur: float,
) -> float:
    """Compute a musical crossfade duration aligned to ~8 beats near `requested_sec`."""
    avg_bpm = (max(60.0, bpm_a) + max(60.0, bpm_b)) / 2.0
    beat_sec = 60.0 / avg_bpm
    # Snap requested crossfade to an even number of beats (4, 8, 12, 16, ...)
    beats_count = max(4, int(round(requested_sec / beat_sec / 4.0)) * 4)
    xfade = beats_count * beat_sec
    max_allowed = max(1.0, min(seg_a_dur * 0.45, seg_b_dur * 0.45))
    if xfade > max_allowed:
        xfade = max(1.0, round(max_allowed, 2))
    return round(xfade, 3)

TRANSITION_MODES: tuple[str, ...] = (
    "auto",
    "smooth_linear",
    "bass_swap",
    "lowpass_sweep",
    "highpass_wash",
    "filter_sweep_dual",
    "echo_out_freeze",
    "dub_filter_drop",
    "eq_mid_dip",
    "hard_cut_phrase",
    "tension_build",
)

def _extract_rms_profile(audio_path: Path, duration: float, hop_sec: float = 0.25) -> list[float]:
    """Extract normalized RMS energy curve in `hop_sec` steps using ffmpeg + numpy."""
    if duration <= 0.2 or not audio_path.exists():
        return []
    sr = 8000
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return []

    samples = np.frombuffer(res.stdout, dtype=np.float32)
    if samples.size < sr // 4:
        return []

    hop = max(1, int(round(sr * hop_sec)))
    n_frames = max(1, samples.size // hop)
    trimmed = samples[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    peak = float(np.percentile(rms, 95))
    if peak <= 1e-9:
        peak = float(np.max(rms)) if float(np.max(rms)) > 0 else 1.0
    norm = np.clip(rms / max(peak, 1e-9), 0.0, 1.2)
    return [round(float(x), 4) for x in norm]

def _energy_at(curve: list[float], duration: float, t_sec: float) -> float:
    if not curve or duration <= 0.0:
        return 0.5
    pos = max(0.0, min(1.0, t_sec / duration))
    idx = min(len(curve) - 1, int(pos * len(curve)))
    return float(curve[idx])

def _window_energy_stats(curve: list[float], duration: float, start_sec: float, end_sec: float) -> tuple[float, float]:
    """Return (mean_energy, slope_end_minus_start) on [start_sec, end_sec]."""
    if not curve or duration <= 0.0:
        return 0.5, 0.0
    a = max(0.0, min(duration, start_sec))
    b = max(a, min(duration, end_sec))
    i0 = min(len(curve) - 1, int((a / duration) * len(curve)))
    i1 = max(i0, min(len(curve) - 1, int((b / duration) * len(curve))))
    seg = curve[i0 : i1 + 1]
    if not seg:
        val = _energy_at(curve, duration, a)
        return val, 0.0
    mean_e = sum(seg) / len(seg)
    slope = float(seg[-1] - seg[0])
    return float(mean_e), slope

def _build_candidates(
    meta: dict,
    duration: float,
    min_sec: float,
    max_sec: float,
    fallback_step: float,
) -> list[float]:
    if max_sec <= min_sec:
        return [round(max(0.0, min_sec), 3)]
    raw_cands: list[float] = []
    for key in ("phrases_16_sec", "phrases_sec", "bars_sec", "beats_sec"):
        for val in meta.get(key) or []:
            try:
                fv = float(val)
                if min_sec - 0.15 <= fv <= max_sec + 0.15:
                    raw_cands.append(max(min_sec, min(max_sec, fv)))
            except (TypeError, ValueError):
                continue

    step = max(0.25, fallback_step)
    cur = math.ceil(min_sec / step) * step
    while cur <= max_sec + 1e-6:
        raw_cands.append(round(min(max_sec, cur), 3))
        cur += step

    raw_cands.extend([round(min_sec, 3), round(max_sec, 3)])
    unique_sorted = sorted({round(max(min_sec, min(max_sec, x)), 3) for x in raw_cands})
    return unique_sorted

def _extract_sub_bass_profile(audio_path: Path, duration: float, hop_sec: float = 0.25) -> list[float]:
    """Extract normalized sub-bass (<145 Hz) RMS energy curve in `hop_sec` steps."""
    if duration <= 0.2 or not audio_path.exists():
        return []
    sr = 4000
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-vn",
        "-af",
        "lowpass=f=145:p=2",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return []

    samples = np.frombuffer(res.stdout, dtype=np.float32)
    if samples.size < sr // 4:
        return []

    hop = max(1, int(round(sr * hop_sec)))
    n_frames = max(1, samples.size // hop)
    trimmed = samples[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    peak = float(np.percentile(rms, 95))
    if peak <= 1e-9:
        peak = float(np.max(rms)) if float(np.max(rms)) > 0 else 1.0
    norm = np.clip(rms / max(peak, 1e-9), 0.0, 1.2)
    return [round(float(x), 4) for x in norm]

def _phrase_alignment_bonus(
    t_sec: float,
    beat_sec: float,
    bars_sec: list[float],
    phrases_16_sec: list[float] | None = None,
) -> float:
    """Return negative bonus (better score) for 16-beat phrases and bar boundaries."""
    if beat_sec <= 0.05:
        return 0.0
    phrase_sec = 16.0 * beat_sec
    bar_sec = 4.0 * beat_sec

    phrase_idx = round(t_sec / phrase_sec)
    phrase_dist = abs(t_sec - phrase_idx * phrase_sec)
    if phrases_16_sec:
        nearest_phrase = min(abs(float(ph) - t_sec) for ph in phrases_16_sec)
        phrase_dist = min(phrase_dist, nearest_phrase)

    bar_idx = round(t_sec / bar_sec)
    bar_dist = abs(t_sec - bar_idx * bar_sec)
    if bars_sec:
        nearest_bar = min(abs(float(b) - t_sec) for b in bars_sec)
        bar_dist = min(bar_dist, nearest_bar)

    tol_phrase = max(0.18, beat_sec * 0.35)
    tol_bar = max(0.15, beat_sec * 0.28)

    if phrase_dist <= tol_phrase:
        return -0.32
    if bar_dist <= tol_bar:
        return -0.15
    return 0.0

def find_best_crossfade_pair(
    meta_a: dict,
    meta_b: dict,
    dur_a: float,
    dur_b: float,
    xfade_sec: float,
    curve_a: list[float],
    curve_b: list[float],
    max_track_sec: float | None = None,
    beat_sync: bool = True,
    sub_curve_a: list[float] | None = None,
    sub_curve_b: list[float] | None = None,
) -> tuple[float, float, float]:
    """Find optimal (out_a, in_b, score) pair using 16-beat phrases and sub-bass energy."""
    bpm_a = float(meta_a.get("bpm") or 128.0)
    bpm_b = float(meta_b.get("bpm") or 128.0)
    beat_a = 60.0 / max(60.0, min(200.0, bpm_a))
    beat_b = 60.0 / max(60.0, min(200.0, bpm_b))
    phrase_a = 16.0 * beat_a
    phrase_b = 16.0 * beat_b

    ideal_out = min(dur_a, float(max_track_sec)) if (max_track_sec and max_track_sec > 0) else dur_a
    min_out = min(ideal_out, max(xfade_sec + 2.0, ideal_out * 0.45))
    max_out = ideal_out

    max_in = max(0.0, dur_b - max(xfade_sec + 2.0, dur_b * 0.25))
    min_in = 0.0

    if not beat_sync:
        return round(ideal_out, 3), 0.0, 0.0

    out_cands = _build_candidates(meta_a, dur_a, min_out, max_out, fallback_step=min(phrase_a, beat_a * 4.0))
    in_cands = _build_candidates(meta_b, dur_b, min_in, max_in, fallback_step=min(phrase_b, beat_b * 4.0))

    # 16-Beat-Phrasenpunkte explizit als Kandidaten einstreuen
    cur_p = math.ceil(min_out / phrase_a) * phrase_a
    while cur_p <= max_out + 1e-6:
        out_cands.append(round(min(max_out, cur_p), 3))
        cur_p += phrase_a
    out_cands = sorted(set(out_cands))

    cur_pb = math.ceil(min_in / phrase_b) * phrase_b
    while cur_pb <= max_in + 1e-6:
        in_cands.append(round(min(max_in, cur_pb), 3))
        cur_pb += phrase_b
    in_cands = sorted(set(in_cands))

    if len(out_cands) > 32:
        step_idx = max(1, len(out_cands) // 32)
        out_cands = sorted(set(out_cands[::step_idx] + [out_cands[-1]]))
    if len(in_cands) > 28:
        step_idx = max(1, len(in_cands) // 28)
        in_cands = sorted(set(in_cands[::step_idx] + [in_cands[0]]))

    bars_a = [float(x) for x in (meta_a.get("bars_sec") or [])]
    bars_b = [float(x) for x in (meta_b.get("bars_sec") or [])]
    phrases_a = [float(x) for x in (meta_a.get("phrases_16_sec") or meta_a.get("phrases_sec") or [])]
    phrases_b = [float(x) for x in (meta_b.get("phrases_16_sec") or meta_b.get("phrases_sec") or [])]

    sub_a = sub_curve_a if sub_curve_a else curve_a
    sub_b = sub_curve_b if sub_curve_b else curve_b

    best_out = round(ideal_out, 3)
    best_in = 0.0
    best_score = float("inf")

    for out_t in out_cands:
        if out_t < xfade_sec + 1.0:
            continue
        e_out_mean, e_out_slope = _window_energy_stats(
            curve_a, dur_a, max(0.0, out_t - xfade_sec), out_t
        )
        sub_out_mean, sub_out_slope = _window_energy_stats(
            sub_a, dur_a, max(0.0, out_t - xfade_sec), out_t
        )

        # Sub-Bass sollte am Ausstieg deutlich abbauen/ruhig werden statt voll zu ballern
        out_sub_excess = max(0.0, sub_out_mean - 0.36)
        out_sub_cost = (
            out_sub_excess * 1.85
            + (out_sub_excess ** 2) * 2.60
            + max(0.0, sub_out_slope) * 1.35
        )
        out_energy_cost = max(0.0, e_out_mean - 0.58) * 0.50 + max(0.0, e_out_slope) * 0.35
        out_dist_cost = abs(out_t - ideal_out) * 0.020
        out_phrase_bonus = _phrase_alignment_bonus(out_t, beat_a, bars_a, phrases_a) * 2.5

        for in_t in in_cands:
            if dur_b - in_t < xfade_sec + 1.0:
                continue
            e_in_mean, _ = _window_energy_stats(
                curve_b, dur_b, in_t, min(dur_b, in_t + xfade_sec)
            )
            sub_in_mean, _ = _window_energy_stats(
                sub_b, dur_b, in_t, min(dur_b, in_t + xfade_sec)
            )

            # Strenger Sub-Bass-Clash-Schutz: gleichzeitiger Sub-Bass wird ab 0.82 progressiv bestraft
            sub_clash_over = max(0.0, (sub_out_mean + sub_in_mean) - 0.82)
            sub_clash_cost = sub_clash_over * 3.40 + (sub_clash_over ** 2) * 5.20
            sub_diff_cost = abs(sub_out_mean - sub_in_mean) * 1.10
            energy_diff_cost = abs(e_out_mean - e_in_mean) * 0.65
            in_dist_cost = abs(in_t - 0.0) * 0.004
            in_phrase_bonus = _phrase_alignment_bonus(in_t, beat_b, bars_b, phrases_b) * 2.8

            total_score = (
                out_sub_cost
                + out_energy_cost
                + out_dist_cost
                + out_phrase_bonus
                + sub_clash_cost
                + sub_diff_cost
                + energy_diff_cost
                + in_dist_cost
                + in_phrase_bonus
            )
            if total_score < best_score:
                best_score = total_score
                best_out = round(float(out_t), 3)
                best_in = round(float(in_t), 3)

    if best_out <= best_in + 2.0:
        best_in = 0.0
        best_out = round(max(2.0, ideal_out), 3)

    return best_out, best_in, round(best_score, 4)

def _sanitize_input_track(src_path: Path, cache_dir: Path) -> Path:
    import hashlib
    cache_dir.mkdir(parents=True, exist_ok=True)
    st = src_path.stat()
    key = hashlib.sha256(f"{src_path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:16]
    out_wav = cache_dir / f"{key}_{src_path.stem[:32]}.wav"
    if out_wav.exists() and out_wav.stat().st_size > 0:
        return out_wav

    tmp_wav = out_wav.with_suffix(".tmp.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-fflags",
        "+discardcorrupt",
        "-err_detect",
        "ignore_err",
        "-i",
        str(src_path),
        "-vn",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "pcm_s24le",
        str(tmp_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if not tmp_wav.exists() or tmp_wav.stat().st_size == 0:
        raise RuntimeError(f"Sanitizing fehlgeschlagen fuer {src_path} (rc={res.returncode}): {res.stderr[-400:]}")
    tmp_wav.replace(out_wav)
    return out_wav

def _probe_duration_sec(path: Path) -> float | None:
    import json, subprocess
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json",
                str(path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        val = json.loads(out).get("format", {}).get("duration")
        return float(val) if val is not None else None
    except Exception:
        return None

def _clamp_filter_parts_to_durations(filter_parts: list[str], input_durations: dict[int, float]) -> list[str]:
    clamped: list[str] = []
    atrim_re = re.compile(r"^\[(\d+):a\]atrim=start=([0-9.]+):end=([0-9.]+)(.*)$")
    for part in filter_parts:
        m = atrim_re.match(part)
        if m:
            idx = int(m.group(1))
            start_v = float(m.group(2))
            end_v = float(m.group(3))
            rest = m.group(4)
            dur = input_durations.get(idx)
            if dur is not None and dur > 0.05:
                safe_end = min(end_v, max(start_v + 0.05, dur - 0.02))
                if safe_end <= start_v + 0.02:
                    safe_end = min(dur, start_v + 0.05)
                part = f"[{idx}:a]atrim=start={start_v:.3f}:end={safe_end:.3f}{rest}"
        clamped.append(part)
    return clamped

def compute_slice_lengths(
    tracks: list[Path],
    durations: list[float],
    metas: list[dict] | None = None,
    crossfade_sec: float = 8.0,
    slice_sec: float = 60.0,
    mode: str = "auto_tensor",
    min_slice_sec: float = 24.0,
    max_slice_sec: float = 180.0,
    mid_slice: bool = True,
) -> list[dict[str, float | int | str]]:
    """Compute per-track slice start, duration, and phrase metadata.

    Supports:
    - mode="fixed": uses `slice_sec` (0 or negative = full track), snapped to 16-beat
      phrases when BPM is available and bounded by track duration and crossfade buffer.
    - mode="auto_tensor": derives segment length from 16-beat phrase duration, RMS energy
      dynamics, sub-bass stability/dynamics, crossfade duration, and track length.
    """
    metas = metas or [{} for _ in tracks]
    xf = max(0.0, float(crossfade_sec))
    base_target = float(slice_sec)
    min_bound = max(8.0, float(min_slice_sec), xf * 3.0 + 2.0)
    max_bound = max(min_bound, float(max_slice_sec))
    results: list[dict[str, float | int | str]] = []

    for idx, p in enumerate(tracks):
        dur = float(durations[idx]) if idx < len(durations) else 0.0
        meta = metas[idx] if idx < len(metas) else {}
        bpm = float(meta.get("bpm") or 128.0)
        bpm = max(60.0, min(200.0, bpm))
        beat_sec = 60.0 / bpm
        phrase_16_sec = max(2.0, beat_sec * 16.0)

        # Voller Track angefordert
        if base_target <= 0.0 and mode == "fixed":
            eff_dur = max(1.0, dur)
            results.append({
                "index": idx,
                "mode": "fixed_full",
                "start_sec": 0.0,
                "duration_sec": round(eff_dur, 3),
                "phrase_16_sec": round(phrase_16_sec, 3),
                "phrases": max(1, int(round(eff_dur / phrase_16_sec))),
                "energy_mean": 0.5,
                "sub_variability": 0.5,
            })
            continue

        ref_sec = base_target if base_target > 0.0 else 60.0
        rms_curve = meta.get("rms_curve") or []
        if not rms_curve and dur > 0.5 and Path(p).exists():
            try:
                rms_curve = _extract_rms_profile(Path(p), dur)
            except Exception:
                rms_curve = []

        sub_curve = meta.get("sub_bass_curve") or []
        if not sub_curve and dur > 0.5 and Path(p).exists():
            try:
                sub_curve = _extract_sub_bass_profile(Path(p), dur)
            except Exception:
                sub_curve = []

        if rms_curve:
            e_mean = float(sum(rms_curve) / len(rms_curve))
            e_std = float((sum((x - e_mean) ** 2 for x in rms_curve) / len(rms_curve)) ** 0.5)
        else:
            e_mean, e_std = 0.5, 0.1

        if len(sub_curve) > 1:
            s_mean = float(sum(sub_curve) / len(sub_curve))
            s_diffs = [abs(sub_curve[k] - sub_curve[k - 1]) for k in range(1, len(sub_curve))]
            sub_var = min(1.0, float(sum(s_diffs) / len(s_diffs)) * 4.0)
        else:
            s_mean, sub_var = 0.5, 0.25

        if mode == "auto_tensor":
            # Energie- und Sub-Bass-Tensoren steuern die Anzahl 16-Beat-Phrasen:
            # Hohe Energie/Variabilität -> straffere Phrasen; ruhige/stabile Tensoren -> längere Bögen.
            base_phrases = max(1.0, ref_sec / phrase_16_sec)
            energy_factor = 1.0 + 0.35 * (0.5 - min(1.0, max(0.0, e_mean))) - 0.20 * min(1.0, e_std * 3.0)
            sub_factor = 1.0 - 0.25 * (sub_var - 0.25) + 0.10 * (0.5 - min(1.0, max(0.0, s_mean)))
            xf_factor = 1.0 + max(0.0, (xf - 8.0) / 40.0)
            raw_phrases = base_phrases * energy_factor * sub_factor * xf_factor

            p_min = max(1, int(min_bound // phrase_16_sec))
            p_max = max(p_min, int(max_bound // phrase_16_sec))
            phrases = int(max(p_min, min(p_max, round(raw_phrases))))
            target_len = phrases * phrase_16_sec
        else:
            # Fester Modus: direkt auf ref_sec (16-Beat-Phrasen) rastern ohne min_bound-Aufblähung
            phrases = max(1, int(round(ref_sec / phrase_16_sec)))
            target_len = max(1.0, phrases * phrase_16_sec)

        if dur > 0.0:
            usable_dur = max(1.0, dur - 0.5)
            eff_dur = min(target_len, usable_dur)
            if mode == "auto_tensor" and eff_dur < min(min_bound, usable_dur):
                eff_dur = usable_dur
            if mid_slice and dur > eff_dur:
                # Startpunkt auf 16-Beat-Raster nahe Track-Mitte ausrichten
                ideal_start = (dur - eff_dur) * 0.5
                snapped_start = round(ideal_start / phrase_16_sec) * phrase_16_sec
                start_sec = max(0.0, min(dur - eff_dur, snapped_start))
            else:
                start_sec = 0.0
        else:
            start_sec = 0.0
            eff_dur = target_len

        results.append({
            "index": idx,
            "mode": mode,
            "start_sec": round(start_sec, 3),
            "duration_sec": round(eff_dur, 3),
            "phrase_16_sec": round(phrase_16_sec, 3),
            "phrases": phrases,
            "energy_mean": round(e_mean, 3),
            "sub_variability": round(sub_var, 3),
        })

    return results

def _resolve_tempo_stretch_factor(
    src_bpm: float,
    target_bpm: float,
    max_stretch_pct: float = 0.08,
) -> tuple[float, float]:
    """Return (tempo_factor, effective_bpm) with octave/half-double-time awareness."""
    s_bpm = float(src_bpm or 0.0)
    t_bpm = float(target_bpm or 0.0)
    if s_bpm <= 1.0 or t_bpm <= 1.0:
        return 1.0, (s_bpm if s_bpm > 1.0 else 128.0)

    candidates = [s_bpm]
    if s_bpm * 2.0 <= 210.0:
        candidates.append(s_bpm * 2.0)
    if s_bpm * 0.5 >= 55.0:
        candidates.append(s_bpm * 0.5)

    best_eff = s_bpm
    best_factor = 1.0
    best_err = abs(t_bpm - s_bpm) / max(1.0, t_bpm)

    for cand in candidates:
        factor = t_bpm / cand
        err = abs(1.0 - factor)
        if err < best_err:
            best_err = err
            best_eff = cand
            best_factor = factor

    if abs(1.0 - best_factor) <= max_stretch_pct:
        return round(best_factor, 6), round(best_eff, 3)
    return 1.0, round(best_eff, 3)

def _snap_to_downbeat_grid(
    t_sec: float,
    meta: dict | None,
    duration: float,
    min_t: float = 0.0,
    max_t: float | None = None,
    tolerance_sec: float = 0.45,
) -> tuple[float, str]:
    """Snap `t_sec` onto the nearest 16-beat phrase, bar ("1"), or beat boundary."""
    m = meta or {}
    upper = float(max_t) if (max_t is not None and max_t > 0) else float(duration)
    lo = max(0.0, float(min_t))
    tail_margin = 0.05 if upper > 0.2 else 0.0
    hi = max(lo + 0.05, upper - tail_margin)
    target = min(max(float(t_sec), lo), hi)

    candidates: list[tuple[float, str, float]] = []
    for key, kind, weight in (
        ("phrases_16_sec", "phrase16", 0.85),
        ("phrases_sec", "phrase", 0.92),
        ("bars_sec", "bar_1", 0.98),
        ("beats_sec", "beat", 1.45),
    ):
        raw_list = m.get(key)
        if isinstance(raw_list, (list, tuple)) and len(raw_list) > 0:
            for val in raw_list:
                try:
                    fv = float(val)
                except (TypeError, ValueError):
                    continue
                if lo <= fv <= hi:
                    candidates.append((abs(fv - target) * weight, kind, fv))

    if candidates:
        downbeat_cands = sorted(
            (c for c in candidates if c[1] in ("phrase16", "phrase", "bar_1")),
            key=lambda item: item[0],
        )
        if downbeat_cands and downbeat_cands[0][0] <= max(tolerance_sec * 3.0, 1.25):
            return round(downbeat_cands[0][2], 3), downbeat_cands[0][1]

        candidates.sort(key=lambda item: item[0])
        best_dist, best_kind, best_t = candidates[0]
        if best_dist <= tolerance_sec * 1.4:
            return round(best_t, 3), best_kind
        return round(target, 3), "raw"

    bpm = float(m.get("bpm") or 128.0)
    if bpm <= 1.0:
        bpm = 128.0
    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec
    bars = m.get("bars_sec") or m.get("beats_sec") or []
    phase = 0.0
    if isinstance(bars, (list, tuple)) and len(bars) > 0:
        try:
            phase = float(bars[0]) % bar_sec
        except (TypeError, ValueError):
            phase = 0.0

    k_bar = round((target - phase) / bar_sec)
    bar_snap = phase + k_bar * bar_sec
    if lo <= bar_snap <= hi and abs(bar_snap - target) <= max(tolerance_sec, bar_sec * 0.5):
        return round(bar_snap, 3), "bar_grid"

    k_beat = round((target - phase) / beat_sec)
    beat_snap = phase + k_beat * beat_sec
    if lo <= beat_snap <= hi:
        return round(beat_snap, 3), "beat_grid"

    return round(target, 3), "raw"

def _build_band_transition_branch(
    cur_stream: str,
    next_in: str,
    next_out: str,
    cur_dur: float,
    next_dur: float,
    d: float,
    mode: str,
    tag_prefix: str,
) -> list[str]:
    """Build a frequency-aware transition over the exact overlap window `d`."""
    d = max(0.05, min(float(d), max(0.05, cur_dur - 0.02), max(0.05, next_dur - 0.02)))
    t_ov = max(0.0, cur_dur - d)
    half_d = max(0.02, round(d * 0.5, 3))
    m = (mode or "auto").strip().lower()

    if m == "hard_cut_phrase" or d <= 0.12:
        cut_t = max(0.01, round(cur_dur - min(d, 0.08), 3))
        return [
            f"[{cur_stream}]atrim=start=0.000:end={cut_t:.3f},asetpts=PTS-STARTPTS[{tag_prefix}_a]",
            f"[{next_in}]asetpts=PTS-STARTPTS[{tag_prefix}_b]",
            f"[{tag_prefix}_a][{tag_prefix}_b]concat=n=2:v=0:a=1[{next_out}]",
        ]

    parts: list[str] = []
    # 1. Vorlauf von cur_stream und Nachlauf von next_in sauber abteilen
    if t_ov > 0.01:
        parts.append(
            f"[{cur_stream}]atrim=start=0.000:end={t_ov:.3f},asetpts=PTS-STARTPTS[{tag_prefix}_pre]"
        )
        safe_cur_end = max(t_ov + 0.05, round(cur_dur - 0.020, 3))
        parts.append(
            f"[{cur_stream}]atrim=start={t_ov:.3f}:end={safe_cur_end:.3f},asetpts=PTS-STARTPTS[{tag_prefix}_tail]"
        )
        tail_ref = f"[{tag_prefix}_tail]"
    else:
        parts.append(f"[{cur_stream}]asetpts=PTS-STARTPTS[{tag_prefix}_tail]")
        tail_ref = f"[{tag_prefix}_tail]"

    parts.append(
        f"[{next_in}]atrim=start=0.000:end={d:.3f},asetpts=PTS-STARTPTS[{tag_prefix}_head]"
    )
    safe_next_end = max(d + 0.05, round(next_dur - 0.020, 3))
    post_dur = max(0.0, safe_next_end - d)
    has_post = post_dur > 0.02
    if has_post:
        parts.append(
            f"[{next_in}]atrim=start={d:.3f}:end={safe_next_end:.3f},asetpts=PTS-STARTPTS[{tag_prefix}_post]"
        )

    # 2. Overlap-Fenster [0..d] per acrossover (135 Hz) in Low/High splitten
    parts.append(f"{tail_ref}acrossover=split=135[{tag_prefix}_alow][{tag_prefix}_ahigh]")
    parts.append(f"[{tag_prefix}_head]acrossover=split=135[{tag_prefix}_blow][{tag_prefix}_bhigh]")

    if m == "bass_swap":
        parts.append(
            f"[{tag_prefix}_alow]afade=t=out:st=0.000:d={half_d:.3f}:curve=hsin[{tag_prefix}_al_f]"
        )
        parts.append(
            f"[{tag_prefix}_blow]afade=t=in:st={half_d:.3f}:d={half_d:.3f}:curve=hsin[{tag_prefix}_bl_f]"
        )
        parts.append(
            f"[{tag_prefix}_ahigh][{tag_prefix}_bhigh]acrossfade=d={d:.3f}:c1=hsin:c2=hsin[{tag_prefix}_ov_hi]"
        )
    elif m == "lowpass_sweep":
        parts.append(
            f"[{tag_prefix}_alow]afade=t=out:st=0.000:d={half_d:.3f}:curve=hsin[{tag_prefix}_al_f]"
        )
        parts.append(
            f"[{tag_prefix}_blow]afade=t=in:st={half_d:.3f}:d={half_d:.3f}:curve=hsin[{tag_prefix}_bl_f]"
        )
        parts.append(
            f"[{tag_prefix}_ahigh]lowpass=f=1800,afade=t=out:st=0.000:d={d:.3f}:curve=tri[{tag_prefix}_ah_f]"
        )
        parts.append(
            f"[{tag_prefix}_bhigh]afade=t=in:st=0.000:d={d:.3f}:curve=tri[{tag_prefix}_bh_f]"
        )
        parts.append(
            f"[{tag_prefix}_ah_f][{tag_prefix}_bh_f]amix=inputs=2:normalize=0:weights=\x271 1\x27[{tag_prefix}_ov_hi]"
        )
    elif m == "highpass_wash":
        parts.append(
            f"[{tag_prefix}_alow]afade=t=out:st=0.000:d={half_d:.3f}:curve=qsin[{tag_prefix}_al_f]"
        )
        parts.append(
            f"[{tag_prefix}_blow]afade=t=in:st={half_d:.3f}:d={half_d:.3f}:curve=qsin[{tag_prefix}_bl_f]"
        )
        parts.append(
            f"[{tag_prefix}_ahigh]highpass=f=450,afade=t=out:st=0.000:d={d:.3f}:curve=qsin[{tag_prefix}_ah_f]"
        )
        parts.append(
            f"[{tag_prefix}_bhigh]afade=t=in:st=0.000:d={d:.3f}:curve=qsin[{tag_prefix}_bh_f]"
        )
        parts.append(
            f"[{tag_prefix}_ah_f][{tag_prefix}_bh_f]amix=inputs=2:normalize=0:weights=\x271 1\x27[{tag_prefix}_ov_hi]"
        )
    elif m == "eq_mid_dip":
        parts.append(
            f"[{tag_prefix}_alow]afade=t=out:st=0.000:d={half_d:.3f}:curve=hsin[{tag_prefix}_al_f]"
        )
        parts.append(
            f"[{tag_prefix}_blow]afade=t=in:st={half_d:.3f}:d={half_d:.3f}:curve=hsin[{tag_prefix}_bl_f]"
        )
        parts.append(
            f"[{tag_prefix}_ahigh]lowpass=f=3200,afade=t=out:st=0.000:d={d:.3f}:curve=hsin[{tag_prefix}_ah_f]"
        )
        parts.append(
            f"[{tag_prefix}_bhigh]highpass=f=240,afade=t=in:st=0.000:d={d:.3f}:curve=hsin[{tag_prefix}_bh_f]"
        )
        parts.append(
            f"[{tag_prefix}_ah_f][{tag_prefix}_bh_f]amix=inputs=2:normalize=0:weights=\x271 1\x27[{tag_prefix}_ov_hi]"
        )
    else:
        # filter_sweep_dual, dub_filter_drop, tension_build, smooth_linear, auto
        parts.append(
            f"[{tag_prefix}_alow]afade=t=out:st=0.000:d={half_d:.3f}:curve=hsin[{tag_prefix}_al_f]"
        )
        parts.append(
            f"[{tag_prefix}_blow]afade=t=in:st={half_d:.3f}:d={half_d:.3f}:curve=hsin[{tag_prefix}_bl_f]"
        )
        parts.append(
            f"[{tag_prefix}_ahigh][{tag_prefix}_bhigh]acrossfade=d={d:.3f}:c1=hsin:c2=hsin[{tag_prefix}_ov_hi]"
        )

    parts.append(
        f"[{tag_prefix}_al_f][{tag_prefix}_bl_f]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0:weights=\x271 1\x27[{tag_prefix}_ov_lo]"
    )
    parts.append(
        f"[{tag_prefix}_ov_lo][{tag_prefix}_ov_hi]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0:weights=\x271 1\x27[{tag_prefix}_ov]"
    )

    raw_concat_inputs = []
    if t_ov > 0.01:
        raw_concat_inputs.append(f"[{tag_prefix}_pre]")
    raw_concat_inputs.append(f"[{tag_prefix}_ov]")
    if has_post:
        raw_concat_inputs.append(f"[{tag_prefix}_post]")

    norm_fmt = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS"
    concat_inputs = []
    for i, pad in enumerate(raw_concat_inputs):
        norm_pad = f"[{tag_prefix}_ci{i}]"
        parts.append(f"{pad}{norm_fmt}{norm_pad}")
        concat_inputs.append(norm_pad)

    if len(concat_inputs) == 1:
        parts.append(f"{concat_inputs[0]}anull[{next_out}]")
    else:
        parts.append(
            f"{''.join(concat_inputs)}concat=n={len(concat_inputs)}:v=0:a=1[{next_out}]"
        )
    return parts

def _measure_window_rms_db(audio_path: Path, start_sec: float, end_sec: float) -> float | None:
    """Measure real RMS level in dBFS over [start_sec, end_sec] using ffmpeg + numpy."""
    if not audio_path.exists():
        return None
    s0 = max(0.0, float(start_sec))
    s1 = max(s0 + 0.05, float(end_sec))
    win_dur = s1 - s0
    if win_dur <= 0.05:
        return None

    sr = 16000
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{s0:.3f}",
        "-t",
        f"{win_dur:.3f}",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return None

    samples = np.frombuffer(res.stdout, dtype=np.float32)
    if samples.size < 16:
        return None

    rms = float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))
    if rms <= 1e-9:
        return -120.0
    return round(20.0 * math.log10(rms), 2)

def _compute_transition_gain_db(
    path_a: Path,
    out_a: float,
    path_b: Path,
    in_b: float,
    win_sec: float,
    max_abs_db: float = 6.0,
    deadband_db: float = 0.8,
) -> float:
    """Compute bounded RMS gain adjustment (dB) for incoming track B at transition."""
    d = max(0.25, float(win_sec))
    rms_a = _measure_window_rms_db(path_a, max(0.0, out_a - d), out_a)
    rms_b = _measure_window_rms_db(path_b, in_b, in_b + d)
    if rms_a is None or rms_b is None or rms_a <= -90.0 or rms_b <= -90.0:
        return 0.0
    diff = rms_a - rms_b
    if abs(diff) < deadband_db:
        return 0.0
    clamped = max(-abs(max_abs_db), min(abs(max_abs_db), diff))
    return round(clamped, 2)

def build_smart_mix(
    tracks: list[Path],
    durations: list[float],
    crossfade_sec: float,
    out_wav: Path,
    tracklist_txt: Path,
    track_labels: list[str] | None = None,
    analyzed_meta: list[dict] | None = None,
    beat_sync: bool = True,
    max_track_sec: float | None = None,
    transition_mode: str = "auto",
    smart_crossfade: bool = True,

    slice_mode: str = "auto_tensor",
    slice_sec: float = 0.0,
    min_slice_sec: float = 24.0,
    max_slice_sec: float = 180.0,
    mid_slice: bool = True,) -> None:
    """Build a smart beat/energy-aware mix with 10 transition modes and tracklist."""
    if not tracks:
        raise ValueError("No input tracks provided.")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tracklist_txt.parent.mkdir(parents=True, exist_ok=True)

    if track_labels is not None and len(track_labels) == len(tracks):
        labels = [clean_track_display_name(lbl, strip_slice_prefix=False) for lbl in track_labels]
    else:
        labels = [clean_track_display_name(p.stem, strip_slice_prefix=True) for p in tracks]

    metas: list[dict] = []
    curves: list[list[float]] = []
    for idx, p in enumerate(tracks):
        m = analyzed_meta[idx] if (analyzed_meta and idx < len(analyzed_meta)) else {}
        metas.append(m)
        raw_curve = m.get("energy_curve") or []
        if isinstance(raw_curve, list) and len(raw_curve) >= 6:
            curves.append([float(x) for x in raw_curve])
        elif smart_crossfade and beat_sync:
            curves.append(_extract_rms_profile(p, durations[idx]))
        else:
            curves.append([])

    sub_curves: list[list[float]] = []
    for idx, p in enumerate(tracks):
        n_phrases = len(metas[idx].get("phrases_16_sec") or metas[idx].get("phrases_sec") or [])
        raw_sub = metas[idx].get("sub_bass_curve") or []
        if isinstance(raw_sub, list) and len(raw_sub) >= 6:
            sub_curves.append([float(x) for x in raw_sub])
            print(f"[SmartXF][SubBass] {labels[idx]}: aus Cache ({len(raw_sub)} Buckets), 16-Beat-Phrasen={n_phrases}")
        elif smart_crossfade and beat_sync:
            dur_sub = durations[idx] if idx < len(durations) else float(_probe_duration_sec(p) or 30.0)
            computed_sub = _extract_sub_bass_profile(p, dur_sub)
            sub_curves.append(computed_sub)
            print(f"[SmartXF][SubBass] {labels[idx]}: frisch berechnet ({len(computed_sub)} Buckets), 16-Beat-Phrasen={n_phrases}")
        else:
            sub_curves.append([])
            print(f"[SmartXF][SubBass] {labels[idx]}: übersprungen, 16-Beat-Phrasen={n_phrases}")

    in_points: list[float] = [0.0 for _ in tracks]
    out_points: list[float] = [
        round(
            min(
                max(1.0, dur - (0.75 if dur > 5.0 else (0.15 if dur > 2.0 else 0.0))),
                float(max_track_sec) if (max_track_sec and max_track_sec > 0) else dur,
            ),
            3,
        )
        for dur in durations
    ]

    chosen_modes: list[str] = []
    for i in range(1, len(tracks)):
        bpm_a = float(metas[i - 1].get("bpm") or 128.0)
        bpm_b = float(metas[i].get("bpm") or 128.0)
        if smart_crossfade and beat_sync:
            best_out_a, best_in_b, score = find_best_crossfade_pair(
                meta_a=metas[i - 1],
                meta_b=metas[i],
                dur_a=durations[i - 1],
                dur_b=durations[i],
                xfade_sec=crossfade_sec,
                curve_a=curves[i - 1],
                curve_b=curves[i],
                sub_curve_a=sub_curves[i - 1],
                sub_curve_b=sub_curves[i],
                max_track_sec=max_track_sec,
                beat_sync=beat_sync,
            )
            snapped_in_b, in_anchor = _snap_to_downbeat_grid(
                t_sec=best_in_b,
                meta=metas[i],
                duration=durations[i],
                min_t=0.0,
                max_t=max(1.0, durations[i] - crossfade_sec - 1.0),
                tolerance_sec=0.45,
            )
            snapped_out_a, out_anchor = _snap_to_downbeat_grid(
                t_sec=best_out_a,
                meta=metas[i - 1],
                duration=durations[i - 1],
                min_t=max(1.0, in_points[i - 1] + crossfade_sec + 1.0),
                max_t=durations[i - 1],
                tolerance_sec=0.45,
            )
            out_points[i - 1] = snapped_out_a
            in_points[i] = snapped_in_b
            best_out_a = snapped_out_a
            best_in_b = snapped_in_b
            e_a = _energy_at(curves[i - 1], durations[i - 1], best_out_a)
            e_b = _energy_at(curves[i], durations[i], best_in_b)
            sub_out_mean, _ = _window_energy_stats(
                sub_curves[i - 1] if sub_curves[i - 1] else curves[i - 1],
                durations[i - 1],
                max(0.0, best_out_a - crossfade_sec),
                best_out_a,
            )
            sub_in_mean, _ = _window_energy_stats(
                sub_curves[i] if sub_curves[i] else curves[i],
                durations[i],
                best_in_b,
                min(durations[i], best_in_b + crossfade_sec),
            )
            sub_clash_over = max(0.0, (sub_out_mean + sub_in_mean) - 0.95)
            sub_clash_cost = round(sub_clash_over * 1.65 + (sub_clash_over ** 2) * 2.20, 4)
            t_mode = _select_transition_mode(transition_mode, bpm_a, bpm_b, e_a, e_b, i - 1)
            chosen_modes.append(t_mode)
            print(
                f"[SmartXF] {labels[i - 1]} -> {labels[i]}: "
                f"out_A={best_out_a:.2f}s[{out_anchor}], in_B={best_in_b:.2f}s[{in_anchor}], mode={t_mode} "
                f"(score={score:.3f}, sub_out_mean={sub_out_mean:.3f}, "
                f"sub_in_mean={sub_in_mean:.3f}, sub_clash_cost={sub_clash_cost:.4f})"
            )
        else:
            t_mode = _select_transition_mode(transition_mode, bpm_a, bpm_b, 0.5, 0.5, i - 1)
            chosen_modes.append(t_mode)

    segments: list[tuple[float, float]] = [
        (round(max(0.0, in_p), 3), round(max(in_p + 1.0, out_p), 3))
        for in_p, out_p in zip(in_points, out_points)
    ]
    raw_seg_durations = [round(max(1.0, out_s - in_s), 3) for in_s, out_s in segments]

    # Tempo-Match (pitch-erhaltend per rubberband) mit Halftime/Doubletime-Prüfung
    tempo_factors: list[float] = [1.0] * len(tracks)
    eff_bpms: list[float] = [
        float(metas[i].get("bpm") or 128.0) for i in range(len(tracks))
    ]
    if beat_sync and len(tracks) > 1:
        anchor_bpm = float(metas[0].get("bpm") or 128.0)
        if anchor_bpm <= 1.0:
            anchor_bpm = 128.0
        eff_bpms[0] = anchor_bpm
        for i in range(1, len(tracks)):
            raw_b = float(metas[i].get("bpm") or anchor_bpm)
            factor, eff_b = _resolve_tempo_stretch_factor(raw_b, anchor_bpm, max_stretch_pct=0.08)
            tempo_factors[i] = factor
            eff_bpms[i] = eff_b
            if abs(factor - 1.0) > 1e-4:
                print(
                    f"[TempoMatch] Track {i} ({labels[i]}): {raw_b:.2f} BPM -> eff {eff_b:.2f} BPM "
                    f"-> target {anchor_bpm:.2f} BPM (rubberband tempo={factor:.5f})"
                )

    seg_durations = [
        round(max(1.0, raw_dur / max(0.5, tf)), 3)
        for raw_dur, tf in zip(raw_seg_durations, tempo_factors)
    ]

    track_gain_db: list[float] = [0.0] * len(tracks)
    xfades: list[float] = []
    for i in range(1, len(tracks)):
        if chosen_modes[i - 1] == "hard_cut_phrase":
            xfades.append(0.08)
        elif beat_sync:
            d = _beat_aligned_xfade_duration(
                bpm_a=eff_bpms[i - 1],
                bpm_b=eff_bpms[i],
                requested_sec=crossfade_sec,
                seg_a_dur=seg_durations[i - 1],
                seg_b_dur=seg_durations[i],
            )
            xfades.append(round(d, 3))
        else:
            d = min(crossfade_sec, max(1.0, seg_durations[i - 1] * 0.45))
            xfades.append(round(d, 3))

    timestamps: list[float] = [0.0]
    for i in range(1, len(tracks)):
        prev_start = timestamps[-1]
        prev_dur = seg_durations[i - 1]
        d = xfades[i - 1]
        timestamps.append(max(0.0, prev_start + prev_dur - d))

    lines = []
    for i, (ts, lbl) in enumerate(zip(timestamps, labels)):
        orig_bpm = float(metas[i].get("bpm") or 0.0)
        tf = tempo_factors[i]
        if abs(tf - 1.0) > 1e-4 and orig_bpm > 0:
            bpm_tag = f" [{orig_bpm:.1f}->{eff_bpms[i] * tf:.1f} BPM]"
        elif orig_bpm > 0:
            bpm_tag = f" [{orig_bpm:.1f} BPM]"
        else:
            bpm_tag = ""
        lines.append(f"{format_ts(ts)} - {lbl}{bpm_tag}")
    tracklist_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for i in range(1, len(tracks)):
        gain_db = _compute_transition_gain_db(
            path_a=Path(tracks[i - 1]),
            out_a=out_points[i - 1],
            path_b=Path(tracks[i]),
            in_b=in_points[i],
            win_sec=max(1.0, xfades[i - 1]),
            max_abs_db=6.0,
            deadband_db=0.8,
        )
        track_gain_db[i] = gain_db
        if abs(gain_db) >= 0.1:
            print(
                f"[LevelMatch] Track {i} ({labels[i]}): transition RMS gain={gain_db:+.2f} dB"
            )

    # Jedes Segment schneiden, bei Bedarf per rubberband tempo-matchen und sauber normieren
    filter_parts: list[str] = []
    for idx, (in_s, out_s) in enumerate(segments):
        tf = tempo_factors[idx]
        gdb = track_gain_db[idx]
        stretch_part = f",rubberband=tempo={tf:.6f}:pitchq=quality,asetpts=PTS-STARTPTS" if abs(tf - 1.0) > 1e-4 else ""
        gain_part = f",volume={gdb:+.2f}dB" if abs(gdb) >= 0.1 else ""
        filter_parts.append(
            f"[{idx}:a]atrim=start={in_s:.3f}:end={out_s:.3f},asetpts=PTS-STARTPTS"
            f"{stretch_part}{gain_part},"
            f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[a{idx}]"
        )

    sanitize_cache = out_wav.parent / "sanitized_inputs"
    safe_tracks = [_sanitize_input_track(Path(tp), sanitize_cache) for tp in tracks]
    input_durations: dict[int, float] = {}
    for i, sp in enumerate(safe_tracks):
        d_probe = _probe_duration_sec(sp)
        if d_probe is not None:
            input_durations[i] = d_probe

    if len(tracks) == 1:
        filter_parts = _clamp_filter_parts_to_durations(filter_parts, input_durations)
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(safe_tracks[0]),
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[a0]",
            "-c:a",
            "pcm_s24le",
            str(out_wav),
        ]
        (out_wav.parent / "last_filter_complex.txt").write_text(";".join(filter_parts), encoding="utf-8")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            tail_err = "\n".join((res.stderr or "").splitlines()[-35:])
            raise RuntimeError(f"ffmpeg Einzeltrack fehlgeschlagen (rc={res.returncode}):\n{tail_err}")
        return

    cur_stream = "a0"
    cur_est_dur = max(0.5, seg_durations[0])
    for idx in range(1, len(tracks)):
        next_in = f"a{idx}"
        next_dur = max(0.5, seg_durations[idx])
        req_d = float(xfades[idx - 1])
        max_allowed_d = max(0.05, min(cur_est_dur, next_dur) - 0.25)
        eff_d = round(min(req_d, max_allowed_d), 3)
        next_out = "aout" if idx == len(tracks) - 1 else f"m{idx}"
        t_mode_i = chosen_modes[idx - 1] if (idx - 1) < len(chosen_modes) else "bass_swap"
        if smart_crossfade:
            filter_parts.extend(
                _build_band_transition_branch(
                    cur_stream=cur_stream,
                    next_in=next_in,
                    next_out=next_out,
                    cur_dur=cur_est_dur,
                    next_dur=next_dur,
                    d=eff_d,
                    mode=t_mode_i,
                    tag_prefix=f"xf{idx}",
                )
            )
        else:
            filter_parts.append(
                f"[{cur_stream}][{next_in}]acrossfade=d={eff_d:.3f}:c1=hsin:c2=hsin[{next_out}]"
            )
        cur_stream = next_out
        cur_est_dur = max(0.5, cur_est_dur + next_dur - eff_d)

    filter_parts.append(f"[{cur_stream}]alimiter=level_in=1:level_out=1:limit=0.89:attack=5:release=50:level=disabled[aout_lim]")
    cur_stream = "aout_lim"
    filter_parts = _clamp_filter_parts_to_durations(filter_parts, input_durations)
    cmd = ["ffmpeg", "-y"]
    for sp in safe_tracks:
        cmd.extend(["-i", str(sp)])

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[aout_lim]",
            "-c:a",
            "pcm_s24le",
            str(out_wav),
        ]
    )
    fc_str = ";".join(filter_parts)
    (out_wav.parent / "last_filter_complex.txt").write_text(fc_str, encoding="utf-8")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        tail_err = "\n".join((res.stderr or "").splitlines()[-35:])
        raise RuntimeError(
            f"ffmpeg filter_complex fehlgeschlagen (rc={res.returncode}). "
            f"Filtergraph siehe {out_wav.parent / 'last_filter_complex.txt'}.\nFFmpeg stderr:\n{tail_err}"
        )

def build_crossfade_mix(
    tracks: list[Path],
    durations: list[float],
    crossfade_sec: float,
    out_wav: Path,
    tracklist_txt: Path,
    track_labels: list[str] | None = None,
) -> None:
    """Backward-compatible entry point delegating to `build_smart_mix`."""
    build_smart_mix(
        tracks=tracks,
        durations=durations,
        crossfade_sec=crossfade_sec,
        out_wav=out_wav,
        tracklist_txt=tracklist_txt,
        track_labels=track_labels,
        analyzed_meta=None,
        beat_sync=True,
        max_track_sec=None,
        transition_mode="auto",
        smart_crossfade=True,
    )

def extract_loudnorm_json(stderr_text: str) -> dict:
    matches = re.findall(r"\{[\s\S]*?\}", stderr_text)
    for block in reversed(matches):
        try:
            parsed = json.loads(block)
            if "input_i" in parsed and "input_tp" in parsed:
                return parsed
        except json.JSONDecodeError:
            continue
    raise RuntimeError("Could not parse loudnorm measurement JSON from ffmpeg output.")

def two_pass_loudnorm(
    in_wav: Path,
    out_wav: Path,
    target_i: float = -14.0,
    target_tp: float = -1.0,
    target_lra: float = 11.0,
) -> dict:
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    pass1_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(in_wav),
        "-af",
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
        "-f",
        "null",
        "-",
    ]
    p1 = subprocess.run(pass1_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    stats = extract_loudnorm_json(p1.stderr)

    pass2_filter = (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
        f"measured_I={stats['input_i']}:"
        f"measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:"
        f"measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:"
        f"linear=true:print_format=summary"
    )

    pass2_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(in_wav),
        "-af",
        pass2_filter,
        "-ar",
        "48000",
        "-c:a",
        "pcm_s24le",
        str(out_wav),
    ]
    subprocess.run(pass2_cmd, check=True)
    return stats

def main() -> None:
    parser = argparse.ArgumentParser(description="Build audio mix and normalize loudness")
    parser.add_argument("tracks", nargs="+", type=Path, help="Ordered input audio files")
    parser.add_argument("--crossfade", type=float, default=12.0, help="Crossfade seconds")
    parser.add_argument("--lufs", type=float, default=-14.0, help="Target integrated LUFS")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/home/cyrano/work/synapsMIX"),
        help="Working directory",
    )
    args = parser.parse_args()

    from analyzer import get_duration_seconds

    durations = [get_duration_seconds(p) for p in args.tracks]
    raw_wav = args.work_dir / "mix_raw.wav"
    norm_wav = args.work_dir / "mix_norm.wav"
    tracklist_txt = args.work_dir / "tracklist.txt"

    build_crossfade_mix(args.tracks, durations, args.crossfade, raw_wav, tracklist_txt)
    stats = two_pass_loudnorm(raw_wav, norm_wav, target_i=args.lufs)
    print(f"Raw mix:   {raw_wav}")
    print(f"Norm mix:  {norm_wav}")
    print(f"Tracklist: {tracklist_txt}")
    print(f"Measured:  I={stats['input_i']} LUFS, TP={stats['input_tp']} dBTP")

if __name__ == "__main__":
    main()
