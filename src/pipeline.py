#!/usr/bin/env python3
"""End-to-end audio analysis, beat-synced crossfade mixing, and video export pipeline."""

from __future__ import annotations

import argparse
import json
import os
import random
import shlex
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

PROJECT_DIR = SRC_DIR.parent
DEFAULT_AUDIO_DIR = PROJECT_DIR / "audio"
DEFAULT_WORK_DIR = PROJECT_DIR / "work"
DEFAULT_EXPORT_DIR = PROJECT_DIR / "export"

AUDIO_EXTS: set[str] = {
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".opus",
    ".m4a",
    ".aac",
    ".aiff",
    ".aif",
}


def discover_audio_files(audio_dir: Path = DEFAULT_AUDIO_DIR) -> list[Path]:
    """Find supported audio files directly inside `audio_dir`."""
    resolved = audio_dir.expanduser().resolve()
    if not resolved.is_dir():
        return []
    files = [
        p.resolve()
        for p in resolved.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]
    files.sort(key=lambda item: item.name.lower())
    return files


def discover_audio_files_recursive(root_dir: Path = DEFAULT_AUDIO_DIR) -> list[Path]:
    """Recursively find all supported audio files under `root_dir`."""
    resolved = root_dir.expanduser().resolve()
    if not resolved.is_dir():
        return []
    files = [
        p.resolve()
        for p in resolved.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]
    files.sort(key=lambda item: str(item).lower())
    return files


def _collect_pool_from_inputs(raw_inputs: list[str]) -> list[Path]:
    """Build a deduplicated audio pool recursively from CLI paths or `DEFAULT_AUDIO_DIR`."""
    pool: list[Path] = []
    seen: set[Path] = set()

    sources = [Path(s).expanduser() for s in raw_inputs] if raw_inputs else [DEFAULT_AUDIO_DIR]
    for src in sources:
        if not src.exists():
            continue
        resolved = src.resolve()
        if resolved.is_dir():
            found = discover_audio_files_recursive(resolved)
        elif resolved.is_file() and resolved.suffix.lower() in AUDIO_EXTS:
            found = [resolved]
        else:
            found = []

        for item in found:
            if item not in seen:
                seen.add(item)
                pool.append(item)

    return pool


def select_random_tracks(raw_inputs: list[str], count: int) -> list[Path]:
    """Pick up to `count` random unique audio files recursively from `raw_inputs`."""
    if count <= 0:
        return []
    pool = _collect_pool_from_inputs(raw_inputs)
    if not pool:
        return []
    pick_n = min(len(pool), int(count))
    return random.sample(pool, k=pick_n)


def run_pipeline_remote_ssh(
    remote_ssh: str,
    remote_project_dir: str,
    tracks: list[Path],
    crossfade_sec: float = 6.0,
    target_lufs: float = -14.0,
    preset: str = "1080p60",
    visual_mode: str = "spectrum",
    slice_sec: float = 0.0,
    mid_slice: bool = False,
    slice_mode: str = "auto_tensor",
    min_slice_sec: float = 24.0,
    max_slice_sec: float = 180.0,
    transition_preview_sec: float = 0.0,
    beat_sync: bool = True,
    backend: str = "ffmpeg",
    pipe_cmd: str | None = None,
    pipe_pix_fmt: str = "rgba",
    pipe_mode: str = "console",
    mode_cycle_sec: float = 0.0,
    overlay_style: str = "console",
    crew_name: str = "synapsLABS",
    custom_text: str = "",
    transition_mode: str = "auto",
    smart_crossfade: bool = True,
    nfs_dir: Path | str | None = Path("/mnt/nfs/musik/1MIXES"),
    crf: int | None = None,
) -> dict[str, Path]:
    """Execute the pipeline on a remote host (e.g. Proxmox CT) via SSH."""
    import subprocess
    import threading

    if not remote_ssh.strip():
        raise ValueError("Kein Remote-SSH-Ziel (z. B. user@ct-ip) angegeben.")
    if not tracks:
        raise ValueError("Keine Audio-Tracks für die Pipeline angegeben.")

    r_dir = remote_project_dir.strip() or "/home/cyrano/data/cloud.local.lan/Code/apps/synapsMIX"
    remote_work = f"{r_dir}/work"
    remote_export = f"{r_dir}/export"
    remote_venv_py = f"{r_dir}/.venv/bin/python3"
    remote_script = f"{r_dir}/src/pipeline.py"

    safe_preset = (
        str(preset)
        if str(preset) in ("draft", "final")
        else ("final" if any(k in str(preset).lower() for k in ("1080", "4k", "final", "hq")) else "draft")
    )
    safe_overlay = (
        str(overlay_style)
        if str(overlay_style) in ("minimal", "lower_third", "telemetry", "off")
        else "telemetry"
    )

    cli_parts: list[str] = [
        f"if [ -x {shlex.quote(remote_venv_py)} ]; then PY={shlex.quote(remote_venv_py)}; else PY=python3; fi;",
        f"cd {shlex.quote(r_dir)} &&",
        "PYTHONPATH=src",
        "PYTHONWARNINGS=ignore",
        "$PY",
        shlex.quote(remote_script),
        "--crossfade",
        shlex.quote(str(crossfade_sec)),
        "--lufs",
        shlex.quote(str(target_lufs)),
        "--preset",
        shlex.quote(safe_preset),
        *(["--crf", shlex.quote(str(crf))] if crf is not None else []),
        "--visual-mode",
        shlex.quote(str(visual_mode)),
        "--slice-sec",
        shlex.quote(str(slice_sec)),
        "--slice-mode",
        shlex.quote(str(slice_mode)),
        "--min-slice-sec",
        shlex.quote(str(min_slice_sec)),
        "--max-slice-sec",
        shlex.quote(str(max_slice_sec)),
        "--transition-preview-sec",
        shlex.quote(str(transition_preview_sec)),
        "--work-dir",
        shlex.quote(remote_work),
        "--export-dir",
        shlex.quote(remote_export),
        "--backend",
        shlex.quote(str(backend)),
        "--pipe-pix-fmt",
        shlex.quote(str(pipe_pix_fmt)),
        "--pipe-mode",
        shlex.quote(str(pipe_mode)),
        "--mode-cycle",
        shlex.quote(str(mode_cycle_sec)),
        "--overlay-style",
        shlex.quote(safe_overlay),
        "--crew-name",
        shlex.quote(str(crew_name)),
        "--custom-text",
        shlex.quote(str(custom_text)),
        "--transition-mode",
        shlex.quote(str(transition_mode)),
        "--smart-crossfade" if smart_crossfade else "--no-smart-crossfade",
    ]
    if not beat_sync:
        cli_parts.append("--no-beat-sync")
    if mid_slice:
        cli_parts.append("--mid-slice")
    if pipe_cmd:
        cli_parts.extend(["--pipe-cmd", shlex.quote(str(pipe_cmd))])
    if nfs_dir is not None:
        cli_parts.extend(["--nfs-dir", shlex.quote(str(nfs_dir))])
    cli_parts.extend(shlex.quote(str(t)) for t in tracks)

    remote_cmd = " ".join(cli_parts)
    ssh_cmd = [
        "ssh",
        "-n",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=4",
        remote_ssh.strip(),
        remote_cmd,
    ]

    proc = subprocess.Popen(
        ssh_cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=True,
    )

    mp4_found: Path | None = None
    mix_wav_found: Path | None = None
    tracklist_found: Path | None = None
    analysis_found: Path | None = None
    state_lock = threading.Lock()

    def _consume_stream(stream, is_stderr: bool) -> None:
        nonlocal mp4_found, mix_wav_found, tracklist_found, analysis_found
        if stream is None:
            return
        try:
            for raw_line in stream:
                line = raw_line.rstrip("\r\n")
                print(line, flush=True)
                if is_stderr:
                    continue
                with state_lock:
                    if "FERTIG -> MP4:" in line:
                        val = line.split("FERTIG -> MP4:", 1)[1].strip()
                        if val and val.lower() != "none":
                            mp4_found = Path(val)
                    elif "MP4:" in line and mp4_found is None:
                        val = line.split("MP4:", 1)[1].strip()
                        if val and val.lower() != "none":
                            mp4_found = Path(val)
                    elif "Mix-WAV:" in line:
                        val = line.split("Mix-WAV:", 1)[1].strip()
                        if val and val.lower() != "none":
                            mix_wav_found = Path(val)
                    elif "Tracklist:" in line:
                        val = line.split("Tracklist:", 1)[1].strip()
                        if val and val.lower() != "none":
                            tracklist_found = Path(val)
                    elif "Analyse:" in line:
                        val = line.split("Analyse:", 1)[1].strip()
                        if val and val.lower() != "none":
                            analysis_found = Path(val)
        finally:
            try:
                stream.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_consume_stream, args=(proc.stdout, False), daemon=True)
    t_err = threading.Thread(target=_consume_stream, args=(proc.stderr, True), daemon=True)
    t_out.start()
    t_err.start()

    rc = proc.wait()
    t_out.join(timeout=5.0)
    t_err.join(timeout=5.0)

    if rc != 0:
        raise RuntimeError(f"Remote-Pipeline auf {remote_ssh} fehlgeschlagen (Exit-Code {rc}).")

    if mp4_found is None:
        candidate = Path(remote_export) / f"synapsmix_{safe_preset}_{visual_mode}.mp4"
        if candidate.exists():
            mp4_found = candidate

    outputs: dict[str, Path] = {}
    if mp4_found is not None:
        outputs["mp4"] = mp4_found
    if mix_wav_found is not None:
        outputs["mix_wav"] = mix_wav_found
    if tracklist_found is not None:
        outputs["tracklist"] = tracklist_found
    if analysis_found is not None:
        outputs["analysis"] = analysis_found
    return outputs

def _extract_mid_slices(
    tracks: list[Path],
    slice_sec: float,
    work_dir: Path,
    crossfade_sec: float = 8.0,
    slice_mode: str = "fixed",
    min_slice_sec: float = 30.0,
    max_slice_sec: float = 150.0,
    mid_slice: bool = True,
    metas: list[dict] | None = None,
) -> tuple[list[Path], list[str], Path | None]:
    import subprocess
    import tempfile
    from mixer import compute_slice_lengths, _probe_duration_sec

    if not tracks:
        return [], [], None

    durations = [float(_probe_duration_sec(p) or 0.0) for p in tracks]
    plan = compute_slice_lengths(
        tracks=tracks,
        durations=durations,
        metas=metas,
        crossfade_sec=crossfade_sec,
        slice_sec=slice_sec,
        mode=slice_mode,
        min_slice_sec=min_slice_sec,
        max_slice_sec=max_slice_sec,
        mid_slice=mid_slice,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="synapsmix_slices_", dir=str(work_dir)))
    sliced_tracks: list[Path] = []
    sliced_labels: list[str] = []

    for idx, (src_p, item) in enumerate(zip(tracks, plan)):
        dur_total = durations[idx] if idx < len(durations) else 0.0
        start_sec = float(item.get("start_sec", 0.0))
        seg_dur = float(item.get("duration_sec", slice_sec or 60.0))
        if dur_total > 0.0:
            start_sec = max(0.0, min(start_sec, max(0.0, dur_total - 5.0)))
            if start_sec + seg_dur > dur_total:
                seg_dur = max(5.0, dur_total - start_sec)

        out_wav = tmp_dir / f"{idx:02d}_{src_p.stem}_slice{int(round(seg_dur))}s.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{seg_dur:.3f}",
            "-i",
            str(src_p),
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not out_wav.is_file() or out_wav.stat().st_size < 1024:
            print(f"[SliceSelector] Überspringe fehlerhaften Slice für '{src_p.stem}': {res.stderr.strip()}")
            continue

        sliced_tracks.append(out_wav)
        sliced_labels.append(src_p.stem)

    if not sliced_tracks:
        return tracks, [p.stem for p in tracks], tmp_dir

    return sliced_tracks, sliced_labels, tmp_dir


def run_pipeline(
    tracks: list[Path] | tuple[Path, ...],
    crossfade_sec: float = 8.0,
    target_lufs: float = -14.0,
    preset: str = "draft",
    visual_mode: str = "spectrum",
    slice_sec: float = 60.0,
    mid_slice: bool = False,
    slice_mode: str = "fixed",
    min_slice_sec: float = 30.0,
    max_slice_sec: float = 150.0,
    transition_preview_sec: float = 0.0,
    beat_sync: bool = True,
    work_dir: Path | None = None,
    export_dir: Path | None = None,
    backend: str = "ffmpeg",
    pipe_cmd: str | None = None,
    pipe_pix_fmt: str = "rgba",
    pipe_mode: str = "auto",
    mode_cycle_sec: float = 30.0,
    overlay_style: str = "default",
    crew_name: str | None = None,
    custom_text: str | None = None,
    transition_mode: str = "auto",
    smart_crossfade: bool = True,
    nfs_dir: Path | str | None = Path("/mnt/nfs/musik/1MIXES"),
    crf: int | None = None,
) -> dict[str, Path]:
    from analyzer import analyze_tracks, filter_valid_audio_files, get_duration_seconds, probe_track_bpm
    from exporter import PRESETS, export_mix_video
    from mixer import build_smart_mix, two_pass_loudnorm

    base_dir = Path(__file__).resolve().parent.parent
    work_dir = Path(work_dir) if work_dir is not None else (base_dir / "work")
    export_dir = Path(export_dir) if export_dir is not None else (base_dir / "export")
    work_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    resolved_tracks = filter_valid_audio_files(list(tracks))
    if not resolved_tracks:
        raise ValueError("Keine gültigen Audio-Dateien für die Pipeline übergeben.")

    track_labels: list[str] | None = [p.stem for p in resolved_tracks]
    mid_tmp_dir: Path | None = None

    try:
        pre_metas: list[dict] = []
        if mid_slice or slice_mode == "auto_tensor":
            cache_candidate = work_dir / "analysis.json"
            for src_p in resolved_tracks:
                p_bpm = probe_track_bpm(src_p, cache_file=cache_candidate, max_analyze_sec=90.0)
                print(f"[PreBPM] {src_p.stem}: bpm={p_bpm:.2f}")
                pre_metas.append({"bpm": p_bpm})

            resolved_tracks, track_labels, mid_tmp_dir = _extract_mid_slices(
                tracks=resolved_tracks,
                slice_sec=slice_sec,
                work_dir=work_dir,
                crossfade_sec=crossfade_sec,
                slice_mode=slice_mode,
                min_slice_sec=min_slice_sec,
                max_slice_sec=max_slice_sec,
                mid_slice=mid_slice,
                metas=pre_metas,
            )

        analysis_path = work_dir / "analysis.json"
        analyzed_meta = analyze_tracks(paths=resolved_tracks, cache_file=analysis_path)
        analysis_path.write_text(json.dumps(analyzed_meta, indent=2), encoding="utf-8")

        durations = [
            float(meta.get("duration") or get_duration_seconds(t))
            for t, meta in zip(resolved_tracks, analyzed_meta)
        ]
        raw_wav = work_dir / "mix_raw.wav"
        norm_wav = work_dir / "mix_norm.wav"
        tracklist_path = work_dir / "tracklist.txt"
        max_track_sec = None if mid_slice else (float(slice_sec) if (slice_sec and slice_sec > 0) else None)

        mix_kwargs: dict[str, object] = {
            "tracks": resolved_tracks,
            "durations": durations,
            "crossfade_sec": crossfade_sec,
            "out_wav": raw_wav,
            "tracklist_txt": tracklist_path,
            "analyzed_meta": analyzed_meta,
            "beat_sync": beat_sync,
            "max_track_sec": max_track_sec,
            "transition_mode": transition_mode,
            "smart_crossfade": smart_crossfade,
            "slice_mode": slice_mode,
            "slice_sec": slice_sec,
            "min_slice_sec": min_slice_sec,
            "max_slice_sec": max_slice_sec,
            "mid_slice": mid_slice,
        }
        if track_labels is not None:
            mix_kwargs["track_labels"] = track_labels

        build_smart_mix(**mix_kwargs)
        _norm_mode = os.environ.get("SYNAPSMIX_NORMALIZE_MODE", "").strip().lower()
        _no_loudnorm = os.environ.get("SYNAPSMIX_NO_LOUDNORM", "").strip().lower() in {"1", "true", "yes"}
        if _no_loudnorm or _norm_mode in {"peak", "peak_headroom", "none", "bypass"}:
            import subprocess
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-y", "-i", str(raw_wav),
                    "-c:a", "pcm_s24le",
                    "-af", "alimiter=limit=-1.5dB:level=disabled",
                    str(norm_wav),
                ],
                check=True,
            )
        else:
            two_pass_loudnorm(in_wav=raw_wav, out_wav=norm_wav, target_i=target_lufs)
    finally:
        if mid_tmp_dir is not None:
            import shutil
            shutil.rmtree(mid_tmp_dir, ignore_errors=True)
    safe_preset = preset if preset in PRESETS else ("1080p60" if "1080p60" in PRESETS else next(iter(PRESETS)))
    _sub = os.environ.get("SYNAPSMIX_EXPORT_SUBDIR", "").strip()
    _mode = os.environ.get("SYNAPSMIX_MODE", "").strip()
    _target_dir = (export_dir / _sub) if _sub else export_dir
    _target_dir.mkdir(parents=True, exist_ok=True)
    _stem = f"synapsmix_{_mode}_{safe_preset}_{visual_mode}" if _mode else f"synapsmix_{safe_preset}_{visual_mode}"
    out_mp4 = _target_dir / f"{_stem}.mp4"
    _res_w = int(os.environ["SYNAPSMIX_WIDTH"]) if os.environ.get("SYNAPSMIX_WIDTH", "").isdigit() else None
    _res_h = int(os.environ["SYNAPSMIX_HEIGHT"]) if os.environ.get("SYNAPSMIX_HEIGHT", "").isdigit() else None
    exported_mp4 = export_mix_video(
        audio_wav=norm_wav,
        out_mp4=out_mp4,
        preset_name=safe_preset,
        visual_mode=visual_mode,
        width=_res_w,
        height=_res_h,
        backend=backend,
        pipe_cmd=pipe_cmd,
        pipe_pix_fmt=pipe_pix_fmt,
        pipe_mode=pipe_mode,
        mode_cycle_sec=mode_cycle_sec,
        overlay_style=overlay_style,
        crew_name=crew_name,
        custom_text=custom_text,
        tracklist_txt=tracklist_path,
        crf=crf,
    )

    if nfs_dir:
        _push_to_nfs(Path(exported_mp4), Path(nfs_dir))
    return {
        "analysis": analysis_path,
        "mix_wav": norm_wav,
        "tracklist": tracklist_path,
        "mp4": Path(exported_mp4),
    }


def _build_parser() -> argparse.ArgumentParser:
    from exporter import PRESETS
    from visuals import OVERLAY_STYLES

    parser = argparse.ArgumentParser(
        description="synapsMIX CLI — Audio-Analyse, Beat-Sync-Mix & Video-Export"
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Audio-Dateien oder Ordner (bei --random-count N wird rekursiv gescannt)",
    )
    parser.add_argument(
        "--random-count",
        type=int,
        default=0,
        metavar="N",
        help="Zufällig N Audio-Dateien rekursiv aus den angegebenen Ordnern (oder audio/) wählen",
    )
    parser.add_argument("--crossfade", type=float, default=6.0, help="Crossfade in Sekunden")
    parser.add_argument("--lufs", type=float, default=-14.0, help="Ziel-Lautheit in LUFS")
    parser.add_argument("--fps", type=int, default=None, help="Ziel-Framerate (z. B. 60)")
    parser.add_argument("--crf", type=int, default=None, help="libx264 CRF-Wert (0 oder leer = Preset-Standard)")
    parser.add_argument(
        "--nfs-dir",
        type=Path,
        default=Path("/mnt/nfs/musik/1MIXES"),
        help="Zielverzeichnis für den NFS-Export (leer lassen zum Deaktivieren)",
    )
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="1080p60")
    parser.add_argument("--mode", choices=["track", "track_marketing", "pack_trailer", "dj_mix"], default=None)
    parser.add_argument("--resolved", default=None)
    parser.add_argument("--visual-mode", choices=["spectrum", "waves"], default="spectrum")
    parser.add_argument("--slice-mode", choices=["fixed", "auto_tensor"], default="auto_tensor", help="Ausschnitt-Längenselektor: fixed oder auto_tensor")
    parser.add_argument("--slice-sec", type=float, default=60.0, help="Basis-Ausschnittlänge in Sekunden (0 = ganz)")
    parser.add_argument("--min-slice-sec", type=float, default=24.0, help="Minimale Ausschnittlänge in Sekunden")
    parser.add_argument("--max-slice-sec", type=float, default=180.0, help="Maximale Ausschnittlänge in Sekunden")
    parser.add_argument("--mid-slice", action="store_true", help="Slice aus der Track-Mitte statt vom Anfang schneiden")
    parser.add_argument(
        "--transition-preview-sec",
        type=float,
        default=0.0,
        help="Übergangs-Vorschau in Sekunden (0 = aus)",
    )
    parser.add_argument(
        "--no-beat-sync",
        action="store_true",
        help="Beat-/Bar-Sync Crossfade deaktivieren",
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--backend", choices=["ffmpeg", "pipe"], default="ffmpeg")
    parser.add_argument("--pipe-cmd", type=str, default=None)
    parser.add_argument("--pipe-pix-fmt", choices=["rgba", "rgb24", "yuv420p"], default="rgba")
    parser.add_argument("--pipe-mode", type=str, default="console")
    parser.add_argument("--mode-cycle", type=float, default=0.0)
    parser.add_argument("--overlay-style", choices=list(OVERLAY_STYLES), default="telemetry")
    parser.add_argument("--crew-name", type=str, default="synapsLABS")
    parser.add_argument("--custom-text", type=str, default="")
    parser.add_argument(
        "--remote-ssh",
        type=str,
        default=os.environ.get("SYNAPSMIX_REMOTE_SSH", ""),
        help="Optionales SSH-Ziel (z. B. user@ct-ip) für Render-Ausführung auf dem Proxmox-CT",
    )
    parser.add_argument(
        "--remote-dir",
        type=str,
        default=os.environ.get("SYNAPSMIX_REMOTE_DIR", str(PROJECT_DIR)),
        help="Projektverzeichnis auf dem Remote-Host",
    )
    parser.add_argument("--transition-mode", type=str, default="auto", help="Übergangsmodus (z. B. auto, bass_swap, dub_filter_drop)")
    parser.add_argument("--smart-crossfade", dest="smart_crossfade", action="store_true", default=True, help="Smart-Crossfade aktivieren")
    parser.add_argument("--no-smart-crossfade", dest="smart_crossfade", action="store_false", help="Smart-Crossfade deaktivieren")
    return parser



# --- NFS_EXPORT_HELPER ---
def _push_to_nfs(mp4_path: Path, nfs_dir: Path = Path("/mnt/nfs/musik/1MIXES")) -> Path | None:
    if not mp4_path or not mp4_path.exists():
        return None
    try:
        nfs_dir.mkdir(parents=True, exist_ok=True)
        dest = nfs_dir / mp4_path.name
        tmp_dest = nfs_dir / f".tmp_{mp4_path.name}"
        import shutil
        shutil.copy2(mp4_path, tmp_dest)
        tmp_dest.replace(dest)
        print(f"[NFS] Exportiert nach: {dest}")
        return dest
    except Exception as exc:
        print(f"[NFS][Warnung] Konnte {mp4_path} nicht nach {nfs_dir} kopieren: {exc}")
        return None



def _extract_resolved_render(resolved_cfg: dict | None) -> tuple[int | None, int | None, str | None, str | None]:
    if not isinstance(resolved_cfg, dict):
        return None, None, None, None
    render = resolved_cfg.get("render") if isinstance(resolved_cfg.get("render"), dict) else {}
    res = render.get("resolution")
    w = int(res[0]) if isinstance(res, (list, tuple)) and len(res) >= 2 else None
    h = int(res[1]) if isinstance(res, (list, tuple)) and len(res) >= 2 else None
    subdir = render.get("output_subdir") if isinstance(render.get("output_subdir"), str) and render.get("output_subdir") else None
    mode = resolved_cfg.get("mode") if isinstance(resolved_cfg.get("mode"), str) and resolved_cfg.get("mode") else None
    return w, h, subdir, mode

def materialize_resolved_tracks(resolved_cfg: dict, out_dir: Path) -> list[Path]:
    import shutil
    import subprocess

    items = resolved_cfg.get("items") or []
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    tracks: list[Path] = []

    for idx, item in enumerate(items):
        raw_file = item.get("file") or ""
        if not raw_file:
            continue
        src_path = Path(raw_file)
        if not src_path.is_file():
            continue

        start_s = float(item.get("start_sec") or 0.0)
        end_val = item.get("end_sec")
        if end_val is None or not ffmpeg_bin:
            tracks.append(src_path.resolve())
            continue

        dur = max(0.25, float(end_val) - start_s)
        dst_path = out_dir / f"{idx:02d}_{src_path.stem}_slice.wav"
        fade_out_start = max(0.0, dur - 0.08)
        cmd = [
            ffmpeg_bin, "-y", "-v", "error",
            "-ss", f"{start_s:.3f}",
            "-t", f"{dur:.3f}",
            "-i", str(src_path),
            "-af", f"afade=t=in:st=0:d=0.01,afade=t=out:st={fade_out_start:.3f}:d=0.08",
            "-c:a", "pcm_s24le", "-ar", "48000",
            str(dst_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and dst_path.is_file():
            tracks.append(dst_path.resolve())
        else:
            tracks.append(src_path.resolve())

    return tracks

def main(argv: list[str] | None = None) -> None:
    _synapsmix_env_keys = (
        "SYNAPSMIX_WIDTH",
        "SYNAPSMIX_HEIGHT",
        "SYNAPSMIX_EXPORT_SUBDIR",
        "SYNAPSMIX_MODE",
    )
    _prev_synapsmix_env = {k: os.environ.get(k) for k in _synapsmix_env_keys}
    try:
        parser = _build_parser()
        args = parser.parse_args(argv)
        resolved_cfg = None
        effective_preset = args.preset
        if args.resolved:
            r_path = Path(args.resolved)
            if not r_path.is_file():
                raise SystemExit(f"Resolved-Datei nicht gefunden: {r_path}")
            resolved_cfg = json.loads(r_path.read_text(encoding="utf-8"))
            r_render = resolved_cfg.get("render") if isinstance(resolved_cfg.get("render"), dict) else {}
            r_fps = int(r_render.get("fps", 60) or 60)
            presets_map = globals().get("PRESETS")
            if not isinstance(presets_map, dict):
                try:
                    from exporter import PRESETS as presets_map  # type: ignore
                except Exception:
                    presets_map = {}
            if "1080p60" in presets_map:
                effective_preset = "1080p60" if r_fps >= 60 else args.preset
            elif "final" in presets_map:
                effective_preset = "final"


        if args.random_count > 0:
            tracks = select_random_tracks(args.inputs, args.random_count)
            if not tracks:
                scan_hint = ", ".join(args.inputs) if args.inputs else str(DEFAULT_AUDIO_DIR)
                raise SystemExit(
                    f"Keine Audio-Dateien für --random-count {args.random_count} in '{scan_hint}' gefunden."
                )
        elif resolved_cfg is not None:
            if args.mode is None and isinstance(resolved_cfg.get("mode"), str):
                args.mode = resolved_cfg["mode"]
            tracks = materialize_resolved_tracks(
                resolved_cfg,
                Path(__file__).resolve().parent.parent / "work" / "resolved_slices",
            )
            res_w, res_h, res_subdir, res_mode = _extract_resolved_render(resolved_cfg)
            if res_w and res_h:
                os.environ["SYNAPSMIX_WIDTH"] = str(res_w)
                os.environ["SYNAPSMIX_HEIGHT"] = str(res_h)
            if res_subdir:
                os.environ["SYNAPSMIX_EXPORT_SUBDIR"] = res_subdir
            if res_mode:
                os.environ["SYNAPSMIX_MODE"] = res_mode
        elif args.inputs:
            tracks = [Path(p).expanduser().resolve() for p in args.inputs]
        else:
            tracks = discover_audio_files(DEFAULT_AUDIO_DIR)

        pipe_cmd = args.pipe_cmd
        if args.backend == "pipe" and pipe_cmd:
            if "--mode" not in pipe_cmd:
                pipe_cmd = f"{pipe_cmd} --mode {shlex.quote(args.pipe_mode)}"
            if args.mode_cycle > 0.0 and "--mode-cycle" not in pipe_cmd:
                pipe_cmd = f"{pipe_cmd} --mode-cycle {shlex.quote(f'{args.mode_cycle:g}')}"

        if args.remote_ssh.strip():
            outputs = run_pipeline_remote_ssh(
                remote_ssh=args.remote_ssh.strip(),
                remote_project_dir=args.remote_dir.strip() or str(PROJECT_DIR),
                tracks=tracks,
                crossfade_sec=args.crossfade,
                target_lufs=args.lufs,
                preset=effective_preset,
                visual_mode=args.visual_mode,
                slice_sec=args.slice_sec,
                mid_slice=args.mid_slice,
                slice_mode=args.slice_mode,
                min_slice_sec=args.min_slice_sec,
                max_slice_sec=args.max_slice_sec,
                transition_preview_sec=args.transition_preview_sec,
                beat_sync=not args.no_beat_sync,
                backend=args.backend,
                pipe_cmd=pipe_cmd,
                pipe_pix_fmt=args.pipe_pix_fmt,
                pipe_mode=args.pipe_mode,
                mode_cycle_sec=float(args.mode_cycle),
                overlay_style=args.overlay_style,
                crew_name=args.crew_name,
                custom_text=args.custom_text,
            transition_mode=args.transition_mode,
            smart_crossfade=args.smart_crossfade,
            )
            print(json.dumps({k: str(v) for k, v in outputs.items()}, indent=2, ensure_ascii=False))
            return

        prev_mode = os.environ.get("SYNAPSMIX_VISUAL_MODE")
        prev_cycle = os.environ.get("SYNAPSMIX_MODE_CYCLE")
        os.environ["SYNAPSMIX_VISUAL_MODE"] = args.pipe_mode
        os.environ["SYNAPSMIX_MODE_CYCLE"] = f"{float(args.mode_cycle):g}"

        try:
            outputs = run_pipeline(
                tracks=tracks,
                crossfade_sec=args.crossfade,
                target_lufs=args.lufs,
                preset=effective_preset,
                visual_mode=args.visual_mode,
                nfs_dir=(args.nfs_dir if str(args.nfs_dir).strip() else None),
                slice_sec=args.slice_sec,
                mid_slice=args.mid_slice,
                slice_mode=args.slice_mode,
                min_slice_sec=args.min_slice_sec,
                max_slice_sec=args.max_slice_sec,
                transition_preview_sec=args.transition_preview_sec,
                beat_sync=not args.no_beat_sync,
                work_dir=args.work_dir,
                export_dir=args.export_dir,
                backend=args.backend,
                pipe_cmd=pipe_cmd,
                pipe_pix_fmt=args.pipe_pix_fmt,
                overlay_style=args.overlay_style,
                crew_name=args.crew_name,
                custom_text=args.custom_text,
                transition_mode=args.transition_mode,
                smart_crossfade=args.smart_crossfade,
                crf=(args.crf if (args.crf is not None and args.crf > 0) else None),
            )
            print(json.dumps({k: str(v) for k, v in outputs.items()}, indent=2, ensure_ascii=False))
        finally:
            if prev_mode is None:
                os.environ.pop("SYNAPSMIX_VISUAL_MODE", None)
            else:
                os.environ["SYNAPSMIX_VISUAL_MODE"] = prev_mode
            if prev_cycle is None:
                os.environ.pop("SYNAPSMIX_MODE_CYCLE", None)
            else:
                os.environ["SYNAPSMIX_MODE_CYCLE"] = prev_cycle
    finally:
        for _k, _v in _prev_synapsmix_env.items():
            if _v is None:
                os.environ.pop(_k, None)
            else:
                os.environ[_k] = _v


if __name__ == "__main__":
    main()
