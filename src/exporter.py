#!/usr/bin/env python3
"""MP4 video exporter for synapsMIX v0.1 (ffmpeg filtergraph, overlay, and custom frame-pipe)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analyzer import get_duration_seconds
from visuals import (
    OVERLAY_STYLES,
    OverlayConfig,
    VisualConfig,
    build_overlay_filters,
    build_visual_filtergraph,
    spawn_frame_producer,
)


PROJECT_DIR = Path("/home/cyrano/data/cloud.local.lan/Code/apps/synapsMIX")
DEFAULT_EXPORT_DIR = PROJECT_DIR / "export"

PRESETS: dict[str, dict] = {
    "draft": {
        "width": 1280,
        "height": 720,
        "fps": 30,
        "crf": 22,
        "preset": "veryfast",
        "audio_bitrate": "192k",
    },
    "final": {
        "width": 1920,
        "height": 1080,
        "fps": 60,
        "crf": 17,
        "preset": "medium",
        "audio_bitrate": "256k",
    },
}


def _resolve_visual_config(
    preset_cfg: dict,
    visual_cfg: VisualConfig | None,
    visual_mode: str,
    width: int | None,
    height: int | None,
    fps: int | None,
    overlay_cfg: OverlayConfig | None = None,
) -> VisualConfig:
    w = width if width is not None else (visual_cfg.width if visual_cfg else preset_cfg["width"])
    h = height if height is not None else (visual_cfg.height if visual_cfg else preset_cfg["height"])
    f = fps if fps is not None else (visual_cfg.fps if visual_cfg else preset_cfg["fps"])
    ov = overlay_cfg if overlay_cfg is not None else (visual_cfg.overlay if visual_cfg else OverlayConfig())

    if visual_cfg is None:
        return VisualConfig(
            width=w,
            height=h,
            fps=f,
            mode=visual_mode,
            backend="ffmpeg",
            overlay=ov,
        )

    return VisualConfig(
        width=w,
        height=h,
        fps=f,
        mode=visual_mode if visual_mode else visual_cfg.mode,
        color_mode=visual_cfg.color_mode,
        backend=visual_cfg.backend,
        pipe_cmd=visual_cfg.pipe_cmd,
        pipe_pix_fmt=visual_cfg.pipe_pix_fmt,
        overlay=ov,
    )


def _export_with_pipe(
    resolved_audio: Path,
    out_resolved: Path,
    vcfg: VisualConfig,
    preset_cfg: dict,
    crf: int | None = None,
) -> Path:
    duration_sec = get_duration_seconds(resolved_audio)
    producer = spawn_frame_producer(
        cfg=vcfg,
        audio_wav=resolved_audio,
        duration_sec=duration_sec,
    )
    if producer.stdout is None:
        producer.kill()
        raise RuntimeError("Frame-Producer hat keinen stdout-Stream geöffnet.")

    overlay_filters = build_overlay_filters(vcfg, audio_duration_sec=duration_sec)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-threads",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        vcfg.pipe_pix_fmt,
        "-s",
        f"{vcfg.width}x{vcfg.height}",
        "-r",
        str(vcfg.fps),
        "-i",
        "pipe:0",
        "-i",
        str(resolved_audio),
    ]

    if overlay_filters:
        chain_str = ",".join(overlay_filters)
        ffmpeg_cmd.extend(
            [
                "-filter_complex",
                f"[0:v:0]{chain_str},format=yuv420p[vout]",
                "-map",
                "[vout]",
                "-map",
                "1:a:0",
            ]
        )
    else:
        ffmpeg_cmd.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                "format=yuv420p",
            ]
        )

    ffmpeg_cmd.extend(
        [
            "-c:v",
            "libx264",
            "-threads",
            "0",
            "-preset",
            preset_cfg["preset"],
            "-crf",
            str(crf if crf is not None else preset_cfg["crf"]),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            preset_cfg["audio_bitrate"],
            "-ar",
            "48000",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_resolved),
        ]
    )

    import threading

    ff_proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=producer.stdout,
        stderr=subprocess.PIPE,
    )
    producer.stdout.close()

    prod_err_chunks: list[bytes] = []

    def _drain_producer_stderr() -> None:
        if producer.stderr is None:
            return
        try:
            while True:
                chunk = producer.stderr.read(65536)
                if not chunk:
                    break
                prod_err_chunks.append(chunk)
        finally:
            try:
                producer.stderr.close()
            except OSError:
                pass

    err_thread = threading.Thread(target=_drain_producer_stderr, daemon=True)
    err_thread.start()

    _, ff_err = ff_proc.communicate()
    if producer.stdin is not None:
        try:
            producer.stdin.close()
        except OSError:
            pass
    producer.wait()
    err_thread.join(timeout=5.0)
    prod_err = b"".join(prod_err_chunks)

    if ff_proc.returncode != 0:
        err_txt = (ff_err or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg Pipe-Muxing fehlgeschlagen: {err_txt}")

    if producer.returncode not in (0, -13):
        err_txt = (prod_err or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Frame-Producer beendet mit Code {producer.returncode}: {err_txt}"
        )

    return out_resolved



def _parse_tracklist_slots(tracklist_path: Path | None, total_duration_sec: float | None = None) -> tuple:
    """Liest `MM:SS - Titel [BPM BPM]` aus tracklist.txt und baut TrackOverlaySlot-Einträge."""
    import re
    from visuals import TrackOverlaySlot

    if not tracklist_path:
        return ()
    p = Path(tracklist_path).expanduser().resolve()
    if not p.is_file():
        return ()

    entries: list[tuple[float, str, float | None]] = []
    line_re = re.compile(r"^\s*(\d+):(\d{2}(?:\.\d+)?)\s*-\s*(.+?)\s*(?:\[([0-9]+(?:\.[0-9]+)?)\s*BPM\])?\s*$")

    for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = line_re.match(raw_line)
        if not m:
            continue
        mins = float(m.group(1))
        secs = float(m.group(2))
        start_t = mins * 60.0 + secs
        title = m.group(3).strip()
        bpm_val = float(m.group(4)) if m.group(4) else None
        entries.append((start_t, title, bpm_val))

    if not entries:
        return ()

    slots: list[TrackOverlaySlot] = []
    for idx, (start_t, title, bpm_val) in enumerate(entries):
        if idx + 1 < len(entries):
            end_t = max(start_t + 0.1, entries[idx + 1][0])
        elif total_duration_sec and total_duration_sec > start_t:
            end_t = float(total_duration_sec)
        else:
            end_t = start_t + 60.0
        slots.append(TrackOverlaySlot(start_sec=start_t, end_sec=end_t, title=title, bpm=bpm_val))

    return tuple(slots)


def export_mix_video(
    audio_wav: Path,
    out_mp4: Path,
    preset_name: str = "draft",
    visual_mode: str = "spectrum",
    width: int | None = None,
    height: int | None = None,
    fps: int | None = None,
    visual_cfg: VisualConfig | None = None,
    overlay_cfg: OverlayConfig | None = None,
    backend: str = "ffmpeg",
    pipe_cmd: str | None = None,
    pipe_pix_fmt: str = "rgba",
    pipe_mode: str = "console",
    mode_cycle_sec: float = 0.0,
    overlay_style: str = "console",
    crew_name: str = "synapsLABS",
    custom_text: str = "",
    tracklist_txt: Path | None = None,
    crf: int | None = None,
) -> Path:
    resolved_audio = audio_wav.expanduser().resolve()
    if not resolved_audio.is_file():
        raise FileNotFoundError(f"Audio-Datei nicht gefunden: {resolved_audio}")

    if preset_name not in PRESETS:
        raise ValueError(f"Unbekanntes Preset: {preset_name} (erlaubt: {', '.join(PRESETS)})")

    p = PRESETS[preset_name]
    resolved_overlay = overlay_cfg
    if resolved_overlay is None:
        from visuals import OverlayConfig
        duration_hint = get_duration_seconds(resolved_audio)
        parsed_slots = _parse_tracklist_slots(tracklist_txt, total_duration_sec=duration_hint)
        first_title = parsed_slots[0].title if parsed_slots else ""
        first_bpm = parsed_slots[0].bpm if parsed_slots else None
        resolved_overlay = OverlayConfig(
            style=overlay_style,
            crew_name=crew_name,
            track_name=first_title,
            bpm=first_bpm,
            custom_text=custom_text,
            tracks=parsed_slots,
        )

    vcfg = _resolve_visual_config(
        preset_cfg=p,
        visual_cfg=visual_cfg,
        visual_mode=visual_mode,
        width=width,
        height=height,
        fps=fps,
        overlay_cfg=resolved_overlay,
    )

    if backend == "pipe":
        from dataclasses import replace

        pipe_vcfg = vcfg
        updates: dict[str, object] = {"backend": "pipe"}
        if pipe_cmd is not None:
            updates["pipe_cmd"] = pipe_cmd
        if pipe_pix_fmt is not None:
            updates["pipe_pix_fmt"] = pipe_pix_fmt
        if pipe_mode and hasattr(vcfg, "mode"):
            updates["mode"] = pipe_mode
        valid_updates = {k: v for k, v in updates.items() if hasattr(vcfg, k)}
        if valid_updates:
            pipe_vcfg = replace(vcfg, **valid_updates)

        return _export_with_pipe(
            resolved_audio=resolved_audio,
            out_resolved=out_mp4.expanduser().resolve(),
            vcfg=pipe_vcfg,
            preset_cfg=p,
            crf=crf,
        )

    out_resolved = out_mp4.expanduser().resolve()
    out_resolved.parent.mkdir(parents=True, exist_ok=True)

    if vcfg.backend == "pipe":
        return _export_with_pipe(
            resolved_audio=resolved_audio,
            out_resolved=out_resolved,
            vcfg=vcfg,
            preset_cfg=p,
            crf=crf,
        )

    if vcfg.backend != "ffmpeg":
        raise ValueError(f"Unbekanntes Visual-Backend: {vcfg.backend} (erlaubt: ffmpeg, pipe)")

    duration_sec = get_duration_seconds(resolved_audio)
    filter_str, vpad = build_visual_filtergraph(
        audio_input_idx=0,
        cfg=vcfg,
        audio_duration_sec=duration_sec,
    )

    cmd = [
        "ffmpeg",
        "-y",
        "-threads",
        "0",
        "-i",
        str(resolved_audio),
        "-filter_complex",
        filter_str,
        "-map",
        f"[{vpad.strip('[]')}]",
        "-map",
        "0:a",
        "-c:v",
        "libx264",
        "-threads",
        "0",
        "-preset",
        p["preset"],
        "-crf",
        str(crf if crf is not None else p["crf"]),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        p["audio_bitrate"],
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(out_resolved),
    ]
    subprocess.run(cmd, check=True)
    return out_resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Export synapsMIX audio + visual to MP4")
    parser.add_argument(
        "--audio",
        type=Path,
        default=Path("/home/cyrano/work/synapsMIX/mix_norm.wav"),
        help="Normalized input WAV",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_EXPORT_DIR / "synapsmix_v01_draft.mp4",
        help="Output MP4 file",
    )
    parser.add_argument(
        "--preset",
        choices=list(PRESETS.keys()),
        default="draft",
        help="Encoding preset",
    )
    parser.add_argument(
        "--visual",
        choices=["spectrum", "waves", "custom"],
        default="spectrum",
        help="Visual mode",
    )
    parser.add_argument(
        "--backend",
        choices=["ffmpeg", "pipe"],
        default="ffmpeg",
        help="Visual backend: built-in ffmpeg filtergraph or external raw-frame pipe",
    )
    parser.add_argument(
        "--pipe-cmd",
        type=str,
        default=None,
        help="Command for backend='pipe' (supports {width}, {height}, {fps}, {audio}, {duration}, {pix_fmt})",
    )
    parser.add_argument(
        "--pipe-pix-fmt",
        type=str,
        default="rgba",
        help="Rawvideo pixel format emitted by pipe_cmd (e.g. rgba, rgb24, yuv420p)",
    )
    parser.add_argument(
        "--overlay-style",
        choices=list(OVERLAY_STYLES),
        default="telemetry",
        help="Video overlay style",
    )
    parser.add_argument("--crew", type=str, default="synapsLABS", help="Crew / DJ name")
    parser.add_argument("--track", type=str, default="", help="Static track title fallback")
    parser.add_argument("--bpm", type=float, default=None, help="Static BPM fallback")
    parser.add_argument("--custom-text", type=str, default="", help="Custom text line in overlay")
    parser.add_argument("--width", type=int, default=None, help="Override width")
    parser.add_argument("--height", type=int, default=None, help="Override height")
    parser.add_argument("--fps", type=int, default=None, help="Override FPS")
    parser.add_argument("--crf", type=int, default=None, help="Override libx264 CRF (z. B. 17..24)")
    args = parser.parse_args()

    ov_cfg = OverlayConfig(
        style=args.overlay_style,
        crew_name=args.crew,
        track_name=args.track,
        bpm=args.bpm,
        custom_text=args.custom_text,
    )
    vcfg = VisualConfig(
        width=args.width if args.width is not None else PRESETS[args.preset]["width"],
        height=args.height if args.height is not None else PRESETS[args.preset]["height"],
        fps=args.fps if args.fps is not None else PRESETS[args.preset]["fps"],
        mode=args.visual,
        backend=args.backend,
        pipe_cmd=args.pipe_cmd,
        pipe_pix_fmt=args.pipe_pix_fmt,
        overlay=ov_cfg,
    )

    try:
        out_path = export_mix_video(
            audio_wav=args.audio,
            out_mp4=args.out,
            preset_name=args.preset,
            visual_mode=args.visual,
            width=args.width,
            height=args.height,
            fps=args.fps,
            crf=args.crf,
            visual_cfg=vcfg,
            overlay_cfg=ov_cfg,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    print(f"Exported MP4: {out_path}")


if __name__ == "__main__":
    main()


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PIPE_CMD = (
    f"{PROJECT_DIR / 'bin' / 'projectm_pipe'} "
    "--width {width} --height {height} --fps {fps} --duration {duration} --audio {audio} "
    f"--preset-dir {PROJECT_DIR / 'assets' / 'projectm' / 'presets-cream-of-the-crop'} "
    f"--texture-dir {PROJECT_DIR / 'assets' / 'projectm' / 'presets-milkdrop-texture-pack' / 'textures'}"
)
