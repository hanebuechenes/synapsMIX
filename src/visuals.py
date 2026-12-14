#!/usr/bin/env python3
"""Visual generator, overlay layer, and custom shader/frame-pipe interface for synapsMIX."""

from __future__ import annotations

import os
import sys
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


OVERLAY_STYLES = ("minimal", "lower_third", "telemetry", "off")


@dataclass(frozen=True)
class TrackOverlaySlot:
    """Time window and metadata for a single track inside the exported mix."""

    start_sec: float
    end_sec: float
    title: str
    bpm: float | None = None


@dataclass(frozen=True)
class OverlayConfig:
    style: str = "telemetry"  # "minimal" | "lower_third" | "telemetry" | "off"
    crew_name: str = "synapsLABS"
    track_name: str = ""
    bpm: float | None = None
    custom_text: str = ""
    tracks: tuple[TrackOverlaySlot, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class VisualConfig:
    width: int = 1920
    height: int = 1080
    fps: int = 30
    mode: str = "spectrum"  # "spectrum" | "waves" | "custom"
    color_mode: str = "magma"  # "magma" | "fiery" | "cool" | "intensity"
    backend: str = "ffmpeg"  # "ffmpeg" | "pipe"
    pipe_cmd: str | None = None  # e.g. "/path/to/shader_player --w {width} --h {height} --fps {fps}"
    pipe_pix_fmt: str = "rgba"  # rawvideo pixel format emitted by custom generator ("rgba" or "yuv420p")
    overlay: OverlayConfig = field(default_factory=OverlayConfig)


def _find_monospace_font() -> str | None:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
    ]
    for c in candidates:
        if Path(c).is_file():
            return c
    return None


def _escape_drawtext(text: str) -> str:
    """Escape special characters for ffmpeg drawtext filter expressions."""
    out = text.replace("\\", "\\\\")
    out = out.replace(":", "\\:")
    out = out.replace("'", "\\'")
    out = out.replace("%", "\\%")
    out = out.replace("[", "\\[")
    out = out.replace("]", "\\]")
    out = out.replace("\r", " ").replace("\n", " ")
    return out


def _active_slots(overlay: OverlayConfig, audio_duration_sec: float | None = None) -> list[TrackOverlaySlot]:
    """Return time-bounded track slots for dynamic or static overlay rendering."""
    if overlay.tracks:
        return list(overlay.tracks)

    title = overlay.track_name.strip() or "LIVE MIX"
    end_t = audio_duration_sec if (audio_duration_sec and audio_duration_sec > 0) else 999999.0
    return [TrackOverlaySlot(start_sec=0.0, end_sec=end_t, title=title, bpm=overlay.bpm)]


def _esc_fg_expr(expr: str) -> str:
    """Escape commas inside ffmpeg filtergraph expressions so ',' does not split filters."""
    return expr.replace("\\,", ",").replace(",", "\\,")


def build_overlay_filters(
    cfg: VisualConfig,
    audio_duration_sec: float | None = None,
) -> list[str]:
    """Build a list of ffmpeg video filter strings (drawbox/drawtext) for the chosen style."""
    ov = cfg.overlay
    style = (ov.style or "off").lower()
    if style == "off":
        return []

    if style not in OVERLAY_STYLES:
        raise ValueError(f"Unbekannter Overlay-Stil: {ov.style} (erlaubt: {', '.join(OVERLAY_STYLES)})")

    w = cfg.width
    h = cfg.height
    font_file = _find_monospace_font()
    font_opt = f":fontfile='{_escape_drawtext(font_file)}'" if font_file else ""

    pad_x = max(16, int(round(w * 0.025)))
    pad_y = max(16, int(round(h * 0.03)))
    title_size = max(18, int(round(h * 0.028)))
    meta_size = max(14, int(round(h * 0.020)))

    crew_esc = _escape_drawtext(ov.crew_name.strip()) if ov.crew_name.strip() else ""
    custom_esc = _escape_drawtext(ov.custom_text.strip()) if ov.custom_text.strip() else ""
    slots = _active_slots(ov, audio_duration_sec=audio_duration_sec)

    filters: list[str] = []

    if style == "minimal":
        if crew_esc:
            filters.append(
                f"drawtext=text='{crew_esc}'{font_opt}:fontsize={meta_size}:"
                f"fontcolor=0xff2a85:x={pad_x}:y={pad_y}"
            )
        for slot in slots:
            enable_expr = _esc_fg_expr(f"between(t,{slot.start_sec:.3f},{slot.end_sec:.3f})")
            bpm_part = f"  [{slot.bpm:.1f} BPM]" if slot.bpm and slot.bpm > 0 else ""
            line_txt = _escape_drawtext(f"{slot.title}{bpm_part}")
            filters.append(
                f"drawtext=text='{line_txt}'{font_opt}:fontsize={meta_size}:"
                f"fontcolor=0x38bdf8:x={pad_x}:y={h - pad_y - meta_size}:enable='{enable_expr}'"
            )
        if custom_esc:
            filters.append(
                f"drawtext=text='{custom_esc}'{font_opt}:fontsize={max(13, meta_size - 2)}:"
                f"fontcolor=0x94a3b8:x=w-tw-{pad_x}:y={pad_y}"
            )
        return filters

    if style == "lower_third":
        box_h = max(68, int(round(h * 0.11)))
        box_w = min(w - 2 * pad_x, max(360, int(round(w * 0.52))))
        box_y = h - pad_y - box_h

        for idx, slot in enumerate(slots):
            # Show lower third prominently at track entry (first 10s of slot) or across whole slot if single
            show_end = slot.end_sec if len(slots) == 1 else min(slot.end_sec, slot.start_sec + 10.0)
            if show_end <= slot.start_sec:
                show_end = slot.end_sec
            enable_expr = f"between(t,{slot.start_sec:.3f},{show_end:.3f})"

            filters.append(
                f"drawbox=x={pad_x}:y={box_y}:w={box_w}:h={box_h}:"
                f"color=0x060913@0.86:t=fill:enable='{enable_expr}'"
            )
            filters.append(
                f"drawbox=x={pad_x}:y={box_y}:w=6:h={box_h}:"
                f"color=0xff2a85@0.98:t=fill:enable='{enable_expr}'"
            )

            top_meta = " // ".join(
                part for part in (
                    crew_esc,
                    f"{slot.bpm:.1f} BPM" if slot.bpm and slot.bpm > 0 else "",
                    f"TRK {idx + 1:02d}/{len(slots):02d}" if len(slots) > 1 else "",
                ) if part
            )
            if top_meta:
                filters.append(
                    f"drawtext=text='{top_meta}'{font_opt}:fontsize={max(13, meta_size - 2)}:"
                    f"fontcolor=0xff2a85:x={pad_x + 18}:y={box_y + 10}:enable='{enable_expr}'"
                )

            title_esc = _escape_drawtext(slot.title)
            filters.append(
                f"drawtext=text='{title_esc}'{font_opt}:fontsize={title_size}:"
                f"fontcolor=0xffffff:x={pad_x + 18}:y={box_y + 10 + meta_size + 4}:enable='{enable_expr}'"
            )

            if custom_esc:
                filters.append(
                    f"drawtext=text='{custom_esc}'{font_opt}:fontsize={max(13, meta_size - 2)}:"
                    f"fontcolor=0x38bdf8:x={pad_x + 18}:y={box_y + box_h - meta_size - 8}:enable='{enable_expr}'"
                )
        return filters

    # style == "telemetry" (rhythmic synapsLABS top-left box + full-width bottom ticker without WIN)
    hud_w = min(w - 2 * pad_x, max(480, int(round(w * 0.56))))
    hud_h = max(124, int(round(h * 0.195)))
    filters.append(
        f"drawbox=x={pad_x}:y={pad_y}:w={hud_w}:h={hud_h}:"
        f"color=0x060913@0.85:t=fill"
    )
    filters.append(
        f"drawbox=x={pad_x}:y={pad_y}:w={hud_w}:h=3:"
        f"color=0xff2a85@0.95:t=fill"
    )

    brand_title = crew_esc or _escape_drawtext("synapsLABS")
    filters.append(
        f"drawtext=text='{brand_title}'{font_opt}:fontsize={title_size}:"
        f"fontcolor=0xff2a85:x={pad_x + 14}:y={pad_y + 10}"
    )

    # Rhythmische Textbausteine oben links (wechseln im Beat-/Takt-Rhythmus)
    slot_bpm = 130.0
    for s in slots:
        if s.bpm and s.bpm > 0:
            slot_bpm = float(s.bpm)
            break
    # 1 Takt (4/4) in Sekunden, mindestens ~1.2s damit man es gut lesen kann
    bar_sec = max(1.2, (60.0 / max(60.0, slot_bpm)) * 4.0)

    rhythm_phrases = [
        "OPEN MODULAR SYNTHESIS // CUSTOM DSP // SCHWARZWALD FREQUENCIES",
        "RAW CLOCKS · ANALOG FILTER DRIVE · SUBBASS PRESSURE · ZERO FLUFF",
        "SOLDERED BY HAND · PATCHED LIVE · DEEP TECHNO & SPACE DRONE LAB",
        "PHASE LOCKED · HARMONIC GRIT · TELEMETRY STREAM ACTIVE",
    ]
    if ov.custom_text.strip():
        rhythm_phrases.append(f"SIGNAL NOTE // {ov.custom_text.strip()}")

    num_phrases = len(rhythm_phrases)
    cycle_period = bar_sec * num_phrases
    line1_y = pad_y + 14 + title_size
    line2_y = line1_y + max(18, meta_size + 4)
    line3_y = line2_y + max(16, meta_size + 2)

    for p_idx, phrase in enumerate(rhythm_phrases):
        t_start = p_idx * bar_sec
        t_end = (p_idx + 1) * bar_sec
        # Rhythmisches Gate innerhalb des jeweiligen Takts (pulsierender Takt-Cut)
        pulse_window = bar_sec * 0.92
        enable_rhythm = _esc_fg_expr(
            f"lt(mod(t,{cycle_period:.3f}),{t_end:.3f})*"
            f"gte(mod(t,{cycle_period:.3f}),{t_start:.3f})*"
            f"lt(mod(t,{bar_sec:.3f}),{pulse_window:.3f})"
        )
        phrase_esc = _escape_drawtext(phrase)
        color_hex = "0x38bdf8" if p_idx % 2 == 0 else "0xf472b6"
        filters.append(
            f"drawtext=text='{phrase_esc}'{font_opt}:fontsize={max(13, meta_size - 1)}:"
            f"fontcolor={color_hex}:x={pad_x + 14}:y={line1_y}:enable='{enable_rhythm}'"
        )

    # Zweite Zeile mit wechselndem Lab-Status im halben Takt
    half_bar = max(0.6, bar_sec * 0.5)
    sub_phrases = [
        "EURORACK · ESP32 / RP2350 / SDL2 PIPE · LINUX AUDIO ENGINE",
        "NO CLOSED BOXES · PURE SIGNAL · KICK TRANSIENTS & RASTERBARS",
    ]
    sub_period = half_bar * len(sub_phrases)
    for sp_idx, sp_txt in enumerate(sub_phrases):
        s0 = sp_idx * half_bar
        s1 = (sp_idx + 1) * half_bar
        sub_enable = _esc_fg_expr(
            f"lt(mod(t,{sub_period:.3f}),{s1:.3f})*"
            f"gte(mod(t,{sub_period:.3f}),{s0:.3f})"
        )
        filters.append(
            f"drawtext=text='{_escape_drawtext(sp_txt)}'{font_opt}:fontsize={max(12, meta_size - 2)}:"
            f"fontcolor=0x94a3b8:x={pad_x + 14}:y={line2_y}:enable='{sub_enable}'"
        )

    # Dritte Zeile als ruhiger Anker unten im Kasten
    filters.append(
        f"drawtext=text='{_escape_drawtext("SYNAPSLABS // LIVE MIX RENDER")}'{font_opt}:"
        f"fontsize={max(12, meta_size - 2)}:fontcolor=0x00e5ff:x={pad_x + 14}:y={line3_y}"
    )

    # Full-width scrolling ticker along the bottom edge (ohne WIN)
    ticker_h = max(36, int(round(h * 0.052)))
    ticker_y = h - ticker_h
    ticker_font_size = max(16, int(round(ticker_h * 0.56)))
    ticker_text_y = ticker_y + max(4, (ticker_h - ticker_font_size) // 2)
    scroll_speed = max(140, int(round(w * 0.14)))

    filters.append(
        f"drawbox=x=0:y={ticker_y}:w={w}:h={ticker_h}:color=0x060913@0.88:t=fill"
    )
    filters.append(
        f"drawbox=x=0:y={ticker_y}:w={w}:h=2:color=0x00e5ff@0.85:t=fill"
    )

    total_slots = len(slots)
    for idx, slot in enumerate(slots):
        enable_expr = _esc_fg_expr(f"between(t,{slot.start_sec:.3f},{slot.end_sec:.3f})")
        bpm_str = f"{slot.bpm:.1f} BPM" if slot.bpm and slot.bpm > 0 else "BPM N/A"
        trk_str = f"TRACK {idx + 1:02d}/{total_slots:02d}"
        extra_bits = [trk_str, bpm_str]
        if ov.custom_text.strip():
            extra_bits.append(ov.custom_text.strip())
        ticker_raw = f"NOW PLAYING: {slot.title}   ///   " + "   ·   ".join(extra_bits) + "   ///   synapsLABS"
        ticker_esc = _escape_drawtext(ticker_raw)
        scroll_x = _esc_fg_expr(f"w-mod(t*{scroll_speed},w+tw)")
        filters.append(
            f"drawtext=text='{ticker_esc}'{font_opt}:fontsize={ticker_font_size}:"
            f"fontcolor=0x00e5ff:x='{scroll_x}':y={ticker_text_y}:enable='{enable_expr}'"
        )

    return filters



def build_visual_filtergraph(
    audio_input_idx: int = 0,
    cfg: VisualConfig | None = None,
    audio_duration_sec: float | None = None,
) -> tuple[str, str]:
    """Build ffmpeg filtergraph and optional pad label for non-pipe visual modes."""
    w = int(cfg.width) if cfg else 1280
    h = int(cfg.height) if cfg else 720
    fps = int(cfg.fps) if cfg else 30
    mode = (cfg.mode if cfg else "spectrum").lower()
    ain = f"[{audio_input_idx}:a]"

    if mode == "waveform":
        fg = (
            f"{ain}aformat=channel_layouts=mono,"
            f"showwaves=s={w}x{h}:mode=line:rate={fps}:colors=0x00e5ff,format=rgba[vout]"
        )
        return fg, "vout"

    if mode == "console":
        bar_h = max(120, h // 3)
        fg = (
            f"color=c=0x060913:s={w}x{h}:r={fps}[bg];"
            f"{ain}showfreqs=s={w}x{bar_h}:mode=bar:fscale=log:colors=0xff2a85|0x00e5ff[fg];"
            f"[bg][fg]overlay=x=0:y={h - bar_h}:shortest=1,format=rgba[vout]"
        )
        return fg, "vout"

    fg = (
        f"{ain}showspectrum=s={w}x{h}:mode=combined:slide=scroll:"
        f"scale=sqrt:color=magma:fps={fps},format=rgba[vout]"
    )
    return fg, "vout"


def spawn_frame_producer(
    cfg: VisualConfig,
    audio_wav: Path,
    duration_sec: float,
):
    """Spawn a child process writing raw frames to stdout for pipe export."""
    import subprocess

    w = int(cfg.width)
    h = int(cfg.height)
    fps = int(cfg.fps)
    pix_fmt = cfg.pipe_pix_fmt or "rgba"

    if cfg.pipe_cmd:
        cmd_str = cfg.pipe_cmd.format(
            width=w,
            height=h,
            fps=fps,
            duration=f"{duration_sec:.3f}",
            audio=str(audio_wav),
        )
        return subprocess.Popen(
            cmd_str,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    ff_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x060913:s={w}x{h}:r={fps}",
        "-t",
        f"{duration_sec:.3f}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-",
    ]
    return subprocess.Popen(ff_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
