#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
MODES_DIR = REPO_ROOT / "modes"

REQUIRED_KEYS = {"mode", "aspect", "resolution", "fps", "master_lufs", "clip_policy", "output_subdir"}


def load_mode(name: str, modes_dir: Path = MODES_DIR) -> dict[str, Any]:
    path = modes_dir / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Mode nicht gefunden: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_mode(data)
    return data


def save_mode(name: str, payload: dict[str, Any], modes_dir: Path = MODES_DIR) -> Path:
    modes_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload["mode"] = name
    validate_mode(payload)
    path = modes_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def clone_mode(src_name: str, dst_name: str, modes_dir: Path = MODES_DIR) -> Path:
    base = load_mode(src_name, modes_dir)
    base["mode"] = dst_name
    return save_mode(dst_name, base, modes_dir)


def validate_mode(data: dict[str, Any]) -> None:
    missing = REQUIRED_KEYS - set(data.keys())
    if missing:
        raise ValueError(f"Fehlende Mode-Keys: {sorted(missing)}")
    res = data.get("resolution")
    if not (isinstance(res, list) and len(res) == 2 and all(isinstance(x, int) and x > 0 for x in res)):
        raise ValueError("resolution muss [width, height] mit positiven ints sein")
    if float(data.get("fps", 0)) <= 0:
        raise ValueError("fps muss > 0 sein")


def resolve_run(
    mode_name: str,
    manifest_path: Path,
    out_path: Path,
    vsp_sidecar_path: Path | None = None,
    modes_dir: Path = MODES_DIR,
) -> dict[str, Any]:
    mode = load_mode(mode_name, modes_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pack_root = manifest_path.parent

    samples = manifest.get("samples") or manifest.get("items") or []
    resolved_items: list[dict[str, Any]] = []

    max_items = int(mode.get("max_items", len(samples) or 0))
    per_item_sec = float(mode.get("per_item_sec", 4.0))

    for idx, s in enumerate(samples):
        if mode["clip_policy"] == "pack_montage" and idx >= max_items:
            break
        item_id = s.get("proc_sample_id") or s.get("id") or f"item_{idx:02d}"
        files = s.get("files") if isinstance(s.get("files"), dict) else {}
        rel_file = (
            files.get("ableton_live")
            or files.get("mpc_x")
            or s.get("file")
            or ""
        )
        abs_file = (pack_root / rel_file).resolve() if rel_file else None

        if mode["clip_policy"] == "hook_window":
            win = s.get("hook_window_sec") or mode.get("hook_default_sec", [0.0, 15.0])
            start_s, end_s = float(win[0]), float(win[1])
        elif mode["clip_policy"] == "pack_montage":
            start_s, end_s = 0.0, per_item_sec
        else:
            start_s, end_s = 0.0, None

        resolved_items.append({
            "id": item_id,
            "file": str(abs_file) if abs_file else "",
            "start_sec": start_s,
            "end_sec": end_s,
            "status": s.get("status", "keep"),
        })

    vsp_active = False
    if vsp_sidecar_path and vsp_sidecar_path.is_file():
        vsp_active = True

    resolved = {
        "schema_version": 1,
        "mode": mode_name,
        "pack_id": manifest.get("pack_id") or manifest.get("pack_slug") or pack_root.name,
        "manifest_path": str(manifest_path.resolve()),
        "render": mode,
        "visual_source": "vsp_sidecar" if vsp_active else "audio_reactive",
        "vsp_sidecar_path": str(vsp_sidecar_path.resolve()) if vsp_active and vsp_sidecar_path else None,
        "items": resolved_items,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(resolved, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="synapsMIX Mode-Manager")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_load = sub.add_parser("load")
    p_load.add_argument("name")

    p_val = sub.add_parser("validate")
    p_val.add_argument("name")

    p_clone = sub.add_parser("clone")
    p_clone.add_argument("src")
    p_clone.add_argument("dst")

    p_save = sub.add_parser("save")
    p_save.add_argument("name")
    p_save.add_argument("json_file")

    p_res = sub.add_parser("resolve")
    p_res.add_argument("mode")
    p_res.add_argument("manifest_json")
    p_res.add_argument("--out", default=str(REPO_ROOT / "work/run_resolved.json"))
    p_res.add_argument("--vsp-sidecar", default=None)

    args = parser.parse_args()
    if args.cmd == "load":
        print(json.dumps(load_mode(args.name), indent=2, ensure_ascii=False))
    elif args.cmd == "validate":
        load_mode(args.name)
        print(f"OK: mode '{args.name}' ist gültig")
    elif args.cmd == "clone":
        out = clone_mode(args.src, args.dst)
        print(f"OK: geklont nach {out}")
    elif args.cmd == "save":
        payload = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
        out = save_mode(args.name, payload)
        print(f"OK: gespeichert unter {out}")
    elif args.cmd == "resolve":
        sidecar = Path(args.vsp_sidecar) if args.vsp_sidecar else None
        res = resolve_run(args.mode, Path(args.manifest_json), Path(args.out), sidecar)
        print(f"OK: {args.out} ({len(res['items'])} Items, visual_source={res['visual_source']})")


if __name__ == "__main__":
    main()
