#!/usr/bin/env python3
"""Audio analyzer for synapsMIX using ffprobe, librosa, and ffmpeg fallback."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
from pathlib import Path

import librosa
import numpy as np


def ensure_file_exists(audio_path: Path) -> Path:
    resolved = audio_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Audio-Datei nicht gefunden: {resolved}")
    return resolved


def get_duration_seconds(audio_path: Path) -> float:
    resolved = ensure_file_exists(audio_path)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(resolved),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"ffprobe konnte '{resolved.name}' nicht lesen: {res.stderr.strip()}"
        )
    return float(res.stdout.strip())


def load_mono_via_ffmpeg(
    audio_path: Path,
    sr: int = 22050,
    max_sec: float | None = 240.0,
) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(audio_path)]
    if max_sec is not None:
        cmd.extend(["-t", f"{max_sec:.2f}"])
    cmd.extend(["-f", "f32le", "-ac", "1", "-ar", str(sr), "-"])

    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg Audio-Decode fehlgeschlagen für '{audio_path.name}': {err}")
    return np.frombuffer(res.stdout, dtype=np.float32)


def _extrapolate_beats_to_duration(
    beat_times: list[float],
    bpm: float,
    duration_sec: float,
) -> list[float]:
    if duration_sec <= 0:
        return beat_times
    if beat_times:
        beats = [float(t) for t in beat_times if 0.0 <= t <= duration_sec]
        if len(beats) >= 2:
            step = float(np.median(np.diff(beats)))
        elif bpm > 0:
            step = 60.0 / bpm
        else:
            step = 0.5
        step = max(0.25, min(2.0, step))
        while beats and beats[-1] + step <= duration_sec:
            beats.append(round(beats[-1] + step, 3))
        return [round(t, 3) for t in beats]

    if bpm <= 0:
        bpm = 128.0
    step = 60.0 / bpm
    t = 0.0
    synth: list[float] = []
    while t <= duration_sec:
        synth.append(round(t, 3))
        t += step
    return synth


def _compute_sub_bass_curve(y: np.ndarray, sr: int, num_buckets: int = 64) -> list[float]:
    """Compute normalized sub-bass (<150 Hz) RMS envelope in buckets."""
    if y.size == 0 or sr <= 0:
        return []
    n_fft = 2048
    hop = 512
    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    sub_mask = freqs <= 150.0
    if not np.any(sub_mask):
        return []
    sub_energy = np.sqrt(np.mean(stft[sub_mask] ** 2, axis=0) + 1e-12)
    peak = float(np.max(sub_energy))
    if peak <= 1e-9:
        return [0.0 for _ in range(min(num_buckets, max(1, len(sub_energy))))]
    sub_norm = np.clip(sub_energy / peak, 0.0, 1.2)
    buckets = np.linspace(0, len(sub_norm), num=min(num_buckets + 1, max(2, len(sub_norm))), dtype=int)
    return [
        round(float(np.mean(sub_norm[buckets[i] : buckets[i + 1]])), 3)
        for i in range(len(buckets) - 1)
        if buckets[i + 1] > buckets[i]
    ]


def _file_signature(path: Path) -> tuple[int, int]:
    st = path.stat()
    return (int(st.st_mtime_ns), int(st.st_size))


def analyze_track(
    audio_path: Path,
    sr: int = 22050,
    max_analyze_sec: float = 240.0,
    beats_per_bar: int = 4,
    bars_per_phrase: int = 4,
) -> dict:
    resolved = ensure_file_exists(audio_path)
    duration = get_duration_seconds(resolved)

    try:
        y, actual_sr = librosa.load(str(resolved), sr=sr, mono=True, duration=max_analyze_sec)
    except Exception:
        y = load_mono_via_ffmpeg(resolved, sr=sr, max_sec=max_analyze_sec)
        actual_sr = sr

    if y.size == 0:
        raise RuntimeError(f"Leere Audio-Daten nach Decode für '{resolved.name}'.")

    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=actual_sr)
    raw_beats = librosa.frames_to_time(beat_frames, sr=actual_sr).tolist()
    bpm_val = float(np.asarray(tempo).reshape(-1)[0]) if np.size(tempo) > 0 else 128.0
    if bpm_val <= 1.0:
        bpm_val = 128.0

    beat_times = _extrapolate_beats_to_duration(raw_beats, bpm_val, duration)
    bar_times = beat_times[::beats_per_bar] if beat_times else []
    phrase_times = bar_times[::bars_per_phrase] if bar_times else []

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    rms_norm = rms / (float(np.max(rms)) + 1e-8) if rms.size > 0 else np.zeros(1)
    buckets = np.linspace(0, len(rms_norm), num=min(64, max(1, len(rms_norm))), dtype=int)
    energy_curve = [
        round(float(np.mean(rms_norm[buckets[i] : buckets[i + 1]])), 3)
        for i in range(len(buckets) - 1)
        if buckets[i + 1] > buckets[i]
    ]

    sub_bass_curve = _compute_sub_bass_curve(y, actual_sr, num_buckets=64)
    mtime_ns, file_size = _file_signature(resolved)

    return {
        "file": str(resolved),
        "name": resolved.stem,
        "mtime_ns": mtime_ns,
        "size_bytes": file_size,
        "duration_sec": round(duration, 3),
        "bpm": round(bpm_val, 2),
        "beats_sec": beat_times,
        "bars_sec": bar_times,
        "phrases_sec": phrase_times,
        "phrases_16_sec": phrase_times,
        "energy_curve": energy_curve,
        "sub_bass_curve": sub_bass_curve,
    }


def filter_valid_audio_files(paths: list[Path] | tuple[Path, ...]) -> list[Path]:
    """Filtert fehlende, leere oder für ffprobe unlesbare Audio-Dateien heraus."""
    valid: list[Path] = []
    for raw_path in paths:
        resolved = Path(raw_path).expanduser().resolve()
        if not resolved.is_file():
            print(f"[Analyzer] Überspringe fehlende Datei: {resolved}")
            continue
        try:
            size = resolved.stat().st_size
        except OSError as exc:
            print(f"[Analyzer] Überspringe nicht statbare Datei '{resolved.name}': {exc}")
            continue
        if size <= 0:
            print(f"[Analyzer] Überspringe leere Datei (0 Byte): {resolved}")
            continue
        try:
            duration = get_duration_seconds(resolved)
        except Exception as exc:
            print(f"[Analyzer] Überspringe fehlerhafte Datei '{resolved.name}': {exc}")
            continue
        if duration <= 0.0:
            print(f"[Analyzer] Überspringe Datei ohne Dauer (0s): {resolved}")
            continue
        valid.append(resolved)
    return valid


def _safe_analyze_track(audio_path: Path) -> dict | None:
    try:
        return analyze_track(audio_path)
    except Exception as exc:
        print(f"[Analyzer] Überspringe fehlerhafte Datei bei Analyse '{audio_path.name}': {exc}")
        return None


def _load_existing_cache(cache_file: Path) -> dict[str, dict]:
    if not cache_file.is_file():
        return {}
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, list):
        return {}
    indexed: dict[str, dict] = {}
    for entry in data:
        if isinstance(entry, dict) and entry.get("file"):
            indexed[str(Path(entry["file"]).expanduser().resolve())] = entry
    return indexed


def analyze_tracks(paths: list[Path], cache_file: Path, max_workers: int | None = None) -> list[dict]:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if not paths:
        cache_file.write_text("[]\n", encoding="utf-8")
        return []

    valid_paths = filter_valid_audio_files(paths)
    if not valid_paths:
        cache_file.write_text("[]\n", encoding="utf-8")
        raise RuntimeError("Keine gültigen Audio-Dateien nach Fehlerfilter übrig.")

    cached_by_file = _load_existing_cache(cache_file)
    to_analyze: list[Path] = []
    reused_by_file: dict[str, dict] = {}

    for vp in valid_paths:
        key = str(vp)
        cached = cached_by_file.get(key)
        try:
            cur_mtime, cur_size = _file_signature(vp)
        except OSError:
            to_analyze.append(vp)
            continue

        has_phrase_and_sub = bool(cached and "sub_bass_curve" in cached and "phrases_16_sec" in cached)
        same_sig = bool(
            cached
            and int(cached.get("mtime_ns", -1)) == cur_mtime
            and int(cached.get("size_bytes", -1)) == cur_size
        )
        if same_sig and has_phrase_and_sub:
            reused_by_file[key] = cached
            n_phrases = len(cached.get("phrases_16_sec") or cached.get("phrases_sec") or [])
            n_sub = len(cached.get("sub_bass_curve") or [])
            print(f"[Analyzer][Cache] {vp.name}: 16-Beat-Phrasen={n_phrases}, sub_bass_buckets={n_sub}")
        else:
            to_analyze.append(vp)

    analyzed_by_file: dict[str, dict] = {}
    if to_analyze:
        cpu_count = os.cpu_count() or 4
        workers = max_workers if max_workers is not None else min(len(to_analyze), max(1, min(8, cpu_count)))

        if workers <= 1 or len(to_analyze) == 1:
            raw_results = [_safe_analyze_track(p) for p in to_analyze]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                raw_results = list(pool.map(_safe_analyze_track, to_analyze))

        for item in raw_results:
            if item is not None and item.get("file"):
                res_path = Path(item["file"]).expanduser().resolve()
                analyzed_by_file[str(res_path)] = item
                n_phrases = len(item.get("phrases_16_sec") or item.get("phrases_sec") or [])
                n_sub = len(item.get("sub_bass_curve") or [])
                print(f"[Analyzer][Fresh] {res_path.name}: BPM={item.get('bpm')}, 16-Beat-Phrasen={n_phrases}, sub_bass_buckets={n_sub}")

    results: list[dict] = []
    for vp in valid_paths:
        key = str(vp)
        if key in analyzed_by_file:
            results.append(analyzed_by_file[key])
        elif key in reused_by_file:
            results.append(reused_by_file[key])

    if not results:
        cache_file.write_text("[]\n", encoding="utf-8")
        raise RuntimeError("Alle gültig erscheinenden Audio-Dateien sind bei der Analyse fehlgeschlagen.")

    merged_all: dict[str, dict] = dict(cached_by_file)
    for item in results:
        merged_all[str(Path(item["file"]).expanduser().resolve())] = item

    cache_file.write_text(json.dumps(list(merged_all.values()), indent=2, ensure_ascii=False), encoding="utf-8")
    return results




def probe_track_bpm(
    audio_path: Path,
    cache_file: Path | None = None,
    max_analyze_sec: float = 90.0,
) -> float:
    """Ermittelt das BPM eines Tracks aus dem Cache oder per schneller Original-Analyse."""
    try:
        resolved = ensure_file_exists(audio_path)
    except Exception:
        return 128.0

    key = str(resolved)
    if cache_file is not None:
        cached_map = _load_existing_cache(cache_file)
        cached = cached_map.get(key)
        if isinstance(cached, dict):
            cur_mtime, cur_size = _file_signature(resolved)
            same_sig = (
                int(cached.get("mtime_ns", -1)) == cur_mtime
                and int(cached.get("size_bytes", -1)) == cur_size
            )
            bpm_c = cached.get("bpm")
            if same_sig and isinstance(bpm_c, (int, float)) and 40.0 <= float(bpm_c) <= 240.0:
                return float(bpm_c)

    try:
        info = analyze_track(resolved, max_analyze_sec=max_analyze_sec)
        bpm_val = float(info.get("bpm") or 128.0)
        return max(40.0, min(240.0, bpm_val))
    except Exception:
        return 128.0

def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze audio tracks for synapsMIX")
    parser.add_argument("tracks", nargs="+", type=Path, help="Input audio files")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/home/cyrano/work/synapsMIX/analysis.json"),
        help="Output JSON path",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Max parallel worker threads (default: auto)",
    )
    args = parser.parse_args()

    try:
        data = analyze_tracks(args.tracks, args.out, max_workers=args.workers)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
