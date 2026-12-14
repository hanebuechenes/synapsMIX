#!/usr/bin/env python3
"""Compact PySide6 desktop GUI for synapsMIX v0.1."""

from __future__ import annotations

import io
import json
import os
import random
import shlex
import sys
from contextlib import redirect_stdout
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from analyzer import analyze_tracks
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from console_visuals_modes import VISUAL_MODES
from exporter import DEFAULT_EXPORT_DIR, PRESETS
from pipeline import (
    AUDIO_EXTS,
    DEFAULT_AUDIO_DIR,
    DEFAULT_WORK_DIR,
    PROJECT_DIR,
    discover_audio_files,
    discover_audio_files_recursive,
    run_pipeline,
    run_pipeline_remote_ssh,
)
from visuals import OVERLAY_STYLES
from exporter import DEFAULT_PIPE_CMD

DEFAULT_PRESETS_DIR = PROJECT_DIR / "presets"
CONSOLE_QSS = """
QMainWindow, QWidget, QDialog {
    background-color: #060913;
    color: #e6edf7;
    font-family: "DejaVu Sans Mono", "JetBrains Mono", "Liberation Mono", monospace;
    font-size: 10pt;
}

QGroupBox {
    background-color: #0b1120;
    border: 1px solid #1e2d4a;
    border-radius: 4px;
    margin-top: 12px;
    padding: 10px 8px 8px 8px;
    font-weight: bold;
    color: #38bdf8;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    color: #ff2a85;
}

QRadioButton, QCheckBox {
    color: #e6edf7;
    spacing: 6px;
}

QRadioButton::indicator, QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border-radius: 7px;
    border: 2px solid #38bdf8;
    background-color: #04070e;
}

QCheckBox::indicator {
    border-radius: 3px;
}

QRadioButton::indicator:checked, QCheckBox::indicator:checked {
    border: 2px solid #ff2a85;
    background-color: #ff2a85;
}

QListWidget {
    background-color: #04070e;
    color: #f1f5f9;
    border: 1px solid #243656;
    border-radius: 3px;
    padding: 4px;
    selection-background-color: #ff2a85;
    selection-color: #05070d;
}

QListWidget::item {
    padding: 5px 6px;
    border-bottom: 1px solid #101a2e;
}

QListWidget::item:hover {
    background-color: #111d36;
}

QPushButton {
    background-color: #0d162a;
    color: #38bdf8;
    border: 1px solid #2a436e;
    border-radius: 3px;
    padding: 6px 10px;
    font-weight: bold;
}

QPushButton:hover {
    background-color: #162544;
    border-color: #ff2a85;
    color: #ffffff;
}

QPushButton:pressed {
    background-color: #ff2a85;
    border-color: #ff2a85;
    color: #05070d;
}

QPushButton:disabled {
    background-color: #090e1a;
    color: #4b5d7a;
    border-color: #172238;
}

QPushButton#previewButton {
    background-color: #071b26;
    color: #00e5ff;
    border: 1px solid #00e5ff;
    font-weight: bold;
    padding: 7px 10px;
}

QPushButton#previewButton:hover {
    background-color: #00e5ff;
    color: #05070d;
}

QPushButton#runButton {
    background-color: #2b0718;
    color: #ff4d94;
    border: 2px solid #ff2a85;
    font-size: 11pt;
    padding: 8px 12px;
}

QPushButton#runButton:hover {
    background-color: #ff2a85;
    color: #05070d;
    border-color: #ff6aa8;
}

QPushButton#runButton:pressed {
    background-color: #c8102e;
    border-color: #ff2a4d;
    color: #ffffff;
}

QDoubleSpinBox, QSpinBox, QComboBox, QLineEdit {
    background-color: #04070e;
    color: #38bdf8;
    border: 1px solid #243656;
    border-radius: 3px;
    padding: 4px 6px;
    selection-background-color: #ff2a85;
    selection-color: #05070d;
}

QDoubleSpinBox:disabled, QSpinBox:disabled, QComboBox:disabled, QLineEdit:disabled {
    color: #4b5d7a;
    background-color: #060912;
    border-color: #152036;
}

QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus, QLineEdit:focus {
    border-color: #ff2a85;
}

QComboBox QAbstractItemView {
    background-color: #070c18;
    color: #e6edf7;
    border: 1px solid #ff2a85;
    selection-background-color: #ff2a85;
    selection-color: #05070d;
}

QProgressBar {
    background-color: #04070e;
    border: 1px solid #243656;
    border-radius: 3px;
    text-align: center;
    color: #ffffff;
    font-weight: bold;
    min-height: 20px;
}

QProgressBar::chunk {
    background-color: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 #c8102e,
        stop: 0.5 #ff2a85,
        stop: 1 #00e5ff
    );
}

QPlainTextEdit {
    background-color: #03050a;
    color: #00e5ff;
    border: 1px solid #1e2d4a;
    border-radius: 3px;
    padding: 6px;
    selection-background-color: #c8102e;
    selection-color: #ffffff;
}

QLabel#pathInfo {
    color: #94a3b8;
    background-color: #050811;
    border-left: 3px solid #c8102e;
    padding: 6px 8px;
}
"""


class RandomFolderPickDialog(QDialog):
    """Pick N random audio files recursively from a chosen folder."""

    def __init__(self, initial_dir: Path, default_count: int = 4, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Zufalls-Tracks aus Ordner (inkl. Unterordner)")
        self.resize(540, 230)
        self._found_files: list[Path] = []

        layout = QVBoxLayout(self)
        form = QFormLayout()

        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit(str(initial_dir))
        self.browse_btn = QPushButton("Ordner…")
        self.browse_btn.clicked.connect(self._on_browse)
        dir_row.addWidget(self.dir_edit)
        dir_row.addWidget(self.browse_btn)
        form.addRow("Basis-Ordner:", dir_row)

        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 200)
        self.count_spin.setValue(max(1, min(200, default_count)))
        self.count_spin.setSuffix(" Tracks")
        form.addRow("Zufalls-Anzahl:", self.count_spin)

        self.replace_chk = QCheckBox("Aktuelle Playlist vorher ersetzen")
        self.replace_chk.setChecked(True)
        form.addRow("Playlist:", self.replace_chk)

        layout.addLayout(form)

        self.found_label = QLabel("Treffer werden beim Bestätigen rekursiv gescannt.")
        self.found_label.setStyleSheet("color: #94a3b8;")
        layout.addWidget(self.found_label)

        self.dir_edit.textChanged.connect(self._update_preview_count)
        self._update_preview_count()

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("Zufällig laden")
        btns.accepted.connect(self._on_accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _on_browse(self) -> None:
        start = self.dir_edit.text().strip() or str(DEFAULT_AUDIO_DIR)
        selected = QFileDialog.getExistingDirectory(self, "Audio-Ordner wählen", start)
        if selected:
            self.dir_edit.setText(selected)

    def _update_preview_count(self) -> None:
        folder = Path(self.dir_edit.text().strip()).expanduser()
        if folder.is_dir():
            files = discover_audio_files_recursive(folder)
            self._found_files = files
            self.found_label.setText(
                f"Gefunden (inkl. Unterordner): {len(files)} Audio-Datei(en)"
            )
        else:
            self._found_files = []
            self.found_label.setText("Ordner existiert nicht oder ist nicht lesbar.")

    def _on_accept(self) -> None:
        self._update_preview_count()
        if not self._found_files:
            QMessageBox.warning(
                self,
                "Keine Audio-Dateien",
                "Im gewählten Ordner (und Unterordnern) wurden keine unterstützten Audio-Dateien gefunden.",
            )
            return
        self.accept()

    def picked_paths(self) -> tuple[list[Path], bool, Path]:
        n = min(len(self._found_files), int(self.count_spin.value()))
        chosen = random.sample(self._found_files, k=n)
        root_dir = Path(self.dir_edit.text().strip()).expanduser().resolve()
        return chosen, self.replace_chk.isChecked(), root_dir


class SliceWindowDialog(QDialog):
    """Small modal dialog to choose how many centered seconds per track are used for testing."""

    def __init__(self, current_sec: int, use_mid_slice: bool, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Test-Slice-Fenster konfigurieren")
        self.resize(400, 210)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.chk_enable = QCheckBox("Mittigen Test-Ausschnitt verwenden")
        self.chk_enable.setChecked(use_mid_slice)
        form.addRow("Modus:", self.chk_enable)

        self.spin_sec = QSpinBox()
        self.spin_sec.setRange(5, 600)
        self.spin_sec.setSingleStep(5)
        self.spin_sec.setValue(max(5, current_sec))
        self.spin_sec.setSuffix(" Sekunden")
        self.spin_sec.setEnabled(use_mid_slice)
        self.chk_enable.toggled.connect(self.spin_sec.setEnabled)
        form.addRow("Dauer pro Track:", self.spin_sec)

        layout.addLayout(form)

        quick_row = QHBoxLayout()
        for sec in (15, 30, 45, 60):
            btn = QPushButton(f"{sec}s")
            btn.clicked.connect(lambda _checked=False, v=sec: self._apply_preset_sec(v))
            quick_row.addWidget(btn)
        layout.addLayout(quick_row)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _apply_preset_sec(self, sec: int) -> None:
        self.chk_enable.setChecked(True)
        self.spin_sec.setValue(sec)

    def values(self) -> tuple[bool, int]:
        return self.chk_enable.isChecked(), int(self.spin_sec.value())


class _StreamTee(io.TextIOBase):
    """Forward stdout lines both to a Qt signal and an underlying stream."""

    def __init__(self, emit_fn, fallback_stream) -> None:
        super().__init__()
        self._emit_fn = emit_fn
        self._fallback = fallback_stream
        self._buf = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._emit_fn(line)
        if self._fallback is not None:
            try:
                self._fallback.write(s)
            except Exception:
                pass
        return len(s)

    def flush(self) -> None:
        if self._buf:
            self._emit_fn(self._buf)
            self._buf = ""
        if self._fallback is not None:
            try:
                self._fallback.flush()
            except Exception:
                pass


class PipelineWorker(QThread):
    log_line = Signal(str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        params: dict,
        pipe_mode: str = "console",
        mode_cycle_sec: float = 0.0,
        remote_target: str = "",
        remote_dir: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.params = params
        self.pipe_mode = pipe_mode
        self.mode_cycle_sec = float(mode_cycle_sec)
        self.remote_target = remote_target.strip()
        self.remote_dir = remote_dir.strip()

    def run(self) -> None:
        tee = _StreamTee(self.log_line.emit, sys.__stdout__)
        prev_mode = os.environ.get("SYNAPSMIX_VISUAL_MODE")
        prev_cycle = os.environ.get("SYNAPSMIX_MODE_CYCLE")
        os.environ["SYNAPSMIX_VISUAL_MODE"] = self.pipe_mode
        os.environ["SYNAPSMIX_MODE_CYCLE"] = f"{self.mode_cycle_sec:g}"
        try:
            with redirect_stdout(tee):
                if self.remote_target:
                    outputs = run_pipeline_remote_ssh(
                        remote_ssh=self.remote_target,
                        remote_project_dir=self.remote_dir or str(PROJECT_DIR),
                        tracks=self.params["tracks"],
                        crossfade_sec=self.params["crossfade_sec"],
                        target_lufs=self.params["target_lufs"],
                        preset=self.params["preset"],
                        visual_mode=self.params["visual_mode"],
                        slice_sec=self.params["slice_sec"],
                        slice_mode=self.params.get("slice_mode", "auto_tensor"),
                        min_slice_sec=float(self.params.get("min_slice_sec", 30.0)),
                        max_slice_sec=float(self.params.get("max_slice_sec", 150.0)),
                        mid_slice=bool(self.params.get("mid_slice", False)),
                        transition_preview_sec=self.params["transition_preview_sec"],
                        beat_sync=self.params["beat_sync"],
                        backend=self.params["backend"],
                        pipe_cmd=self.params["pipe_cmd"],
                        pipe_pix_fmt=self.params["pipe_pix_fmt"],
                        pipe_mode=self.pipe_mode,
                        mode_cycle_sec=self.mode_cycle_sec,
                        transition_mode=self.params.get("transition_mode", "auto"),
            smart_crossfade=bool(self.params.get("smart_crossfade", True)),
            overlay_style=self.params["overlay_style"],
                        crew_name=self.params["crew_name"],
                        custom_text=self.params["custom_text"],
                    )
                else:
                    outputs = run_pipeline(**self.params)
            tee.flush()
            self.finished_ok.emit(outputs)
        except Exception as exc:
            tee.flush()
            self.failed.emit(str(exc))
        finally:
            if prev_mode is None:
                os.environ.pop("SYNAPSMIX_VISUAL_MODE", None)
            else:
                os.environ["SYNAPSMIX_VISUAL_MODE"] = prev_mode
            if prev_cycle is None:
                os.environ.pop("SYNAPSMIX_MODE_CYCLE", None)
            else:
                os.environ["SYNAPSMIX_MODE_CYCLE"] = prev_cycle


def _inject_pipe_options_into_cmd(
    pipe_cmd: str | None,
    mode: str,
    mode_cycle_sec: float = 0.0,
) -> str | None:
    if not pipe_cmd:
        return pipe_cmd
    cmd = pipe_cmd
    is_projectm = "projectm_pipe" in cmd
    if not is_projectm and "--mode" not in cmd:
        cmd = f"{cmd} --mode {shlex.quote(mode)}"
    if mode_cycle_sec > 0.0:
        if is_projectm and "--preset-cycle" not in cmd:
            cmd = f"{cmd} --preset-cycle {shlex.quote(f'{mode_cycle_sec:g}')}"
        elif not is_projectm and "--mode-cycle" not in cmd:
            cmd = f"{cmd} --mode-cycle {shlex.quote(f'{mode_cycle_sec:g}')}"
    return cmd


class SynapsMixWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("synapsMIX v0.1 — Mix & Visual Studio")
        self.resize(1160, 860)
        self.worker: PipelineWorker | None = None
        self._last_random_dir: Path = DEFAULT_AUDIO_DIR
        self._last_random_count: int = 4
        self._build_ui()
        self._load_default_audio_dir()

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)

        preset_bar = QHBoxLayout()
        preset_lbl = QLabel("SET-PRESET (JSON):")
        preset_lbl.setStyleSheet("color: #ff2a85; font-weight: bold;")
        self.btn_load_preset = QPushButton("Preset laden…")
        self.btn_save_preset = QPushButton("Preset speichern…")
        self.btn_load_preset.clicked.connect(self._on_load_preset)
        self.btn_save_preset.clicked.connect(self._on_save_preset)
        preset_bar.addWidget(preset_lbl)
        preset_bar.addWidget(self.btn_load_preset)
        preset_bar.addWidget(self.btn_save_preset)
        preset_bar.addStretch(1)
        main_layout.addLayout(preset_bar)

        top_split = QHBoxLayout()
        main_layout.addLayout(top_split, stretch=3)

        # Left: Playlist + Track/BPM Slot Preview
        left_col = QVBoxLayout()
        playlist_box = QGroupBox("Playlist (Reihenfolge = Mix-Ablauf)")
        pl_layout = QVBoxLayout(playlist_box)
        self.playlist_widget = QListWidget()
        pl_layout.addWidget(self.playlist_widget)

        xf_row = QHBoxLayout()
        self.chk_smart_xfade = QCheckBox("Smart-Crossfade (Stellensuche)")
        self.chk_smart_xfade.setChecked(True)
        xf_row.addWidget(self.chk_smart_xfade)

        xf_row.addWidget(QLabel("Übergangstyp:"))
        self.transition_mode_combo = QComboBox()
        self.transition_mode_combo.addItems([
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
        ])
        xf_row.addWidget(self.transition_mode_combo)
        pl_layout.addLayout(xf_row)

        pl_btns_1 = QHBoxLayout()
        btn_add = QPushButton("Tracks hinzufügen…")
        btn_random_dir = QPushButton("Zufall aus Ordner…")
        btn_scan = QPushButton("Aus audio/ laden")
        btn_remove = QPushButton("Entfernen")
        btn_clear = QPushButton("Leeren")
        btn_add.clicked.connect(self._on_add_tracks)
        btn_random_dir.clicked.connect(self._on_pick_random_from_folder)
        btn_scan.clicked.connect(self._load_default_audio_dir)
        btn_remove.clicked.connect(self._on_remove_selected)
        btn_clear.clicked.connect(self.playlist_widget.clear)
        for b in (btn_add, btn_random_dir, btn_scan, btn_remove, btn_clear):
            pl_btns_1.addWidget(b)
        pl_layout.addLayout(pl_btns_1)

        pl_btns_2 = QHBoxLayout()
        btn_up = QPushButton("Nach oben")
        btn_down = QPushButton("Nach unten")
        btn_up.clicked.connect(lambda: self._move_item(-1))
        btn_down.clicked.connect(lambda: self._move_item(1))
        pl_btns_2.addWidget(btn_up)
        pl_btns_2.addWidget(btn_down)
        pl_layout.addLayout(pl_btns_2)

        self.btn_analyze_playlist = QPushButton("Playlist analysieren")
        self.btn_analyze_playlist.clicked.connect(self._start_playlist_analysis)
        pl_layout.addWidget(self.btn_analyze_playlist)

        pl_btns_3 = QHBoxLayout()
        self.btn_sort_bpm_asc = QPushButton("BPM ↑ (aufsteigend)")
        self.btn_sort_bpm_desc = QPushButton("BPM ↓ (absteigend)")
        self.btn_sort_bpm_asc.clicked.connect(lambda: self._start_bpm_sort(descending=False))
        self.btn_sort_bpm_desc.clicked.connect(lambda: self._start_bpm_sort(descending=True))
        pl_btns_3.addWidget(self.btn_sort_bpm_asc)
        pl_btns_3.addWidget(self.btn_sort_bpm_desc)
        pl_layout.addLayout(pl_btns_3)

        left_col.addWidget(playlist_box, stretch=3)

        slots_box = QGroupBox("Erkannte Track-Slots & BPM (aus letzter Analyse)")
        slots_layout = QVBoxLayout(slots_box)
        self.bpm_summary_label = QLabel("BPM-Übersicht: noch nicht analysiert")
        self.bpm_summary_label.setStyleSheet("color: #ff2a85; font-weight: bold;")
        slots_layout.addWidget(self.bpm_summary_label)

        self.slots_list = QListWidget()
        self.slots_list.setMaximumHeight(130)
        slots_layout.addWidget(self.slots_list)
        left_col.addWidget(slots_box, stretch=1)

        top_split.addLayout(left_col, stretch=3)

        # Right: Mix, Overlay, Visual, Execution & Export
        cfg_box = QGroupBox("Mix, Overlay, Visual, Server & Export")
        cfg_layout = QVBoxLayout(cfg_box)
        form = QFormLayout()

        self.crossfade_spin = QDoubleSpinBox()
        self.crossfade_spin.setRange(0.5, 60.0)
        self.crossfade_spin.setSingleStep(1.0)
        self.crossfade_spin.setValue(6.0)
        self.crossfade_spin.setSuffix(" s")
        form.addRow("Crossfade:", self.crossfade_spin)

        self.beat_sync_chk = QCheckBox("Beat-/Bar-Sync Crossfade aktiv")
        self.beat_sync_chk.setChecked(True)
        form.addRow("Mixing-Engine:", self.beat_sync_chk)

        length_row = QHBoxLayout()
        self.radio_mid30 = QRadioButton("Slice-Test")
        self.radio_full = QRadioButton("Ganze Tracks")
        self.radio_xfade_prev = QRadioButton("Übergang-Vorschau")
        self.radio_mid30.setChecked(True)
        self._length_group = QButtonGroup(self)
        self._length_group.addButton(self.radio_mid30)
        self._length_group.addButton(self.radio_full)
        self._length_group.addButton(self.radio_xfade_prev)
        length_row.addWidget(self.radio_mid30)
        length_row.addWidget(self.radio_full)
        length_row.addWidget(self.radio_xfade_prev)
        form.addRow("Mix-Modus:", length_row)

        slice_row = QHBoxLayout()
        self.slice_spin = QSpinBox()
        self.slice_spin.setRange(5, 600)
        self.slice_spin.setSingleStep(5)
        self.slice_spin.setValue(30)
        self.slice_spin.setSuffix(" s Mitte")
        self.slice_dlg_btn = QPushButton("Fenster…")
        self.slice_dlg_btn.clicked.connect(self._on_open_slice_dialog)
        slice_row.addWidget(self.slice_spin)
        slice_row.addWidget(self.slice_dlg_btn)
        form.addRow("Slice-Sekunden:", slice_row)

        self.slice_mode_combo = QComboBox()
        self.slice_mode_combo.addItems(["fixed", "auto_tensor"])
        self.slice_mode_combo.setCurrentText("auto_tensor")
        form.addRow("Slice-Modus:", self.slice_mode_combo)
        self.slice_mode_combo.currentTextChanged.connect(self._on_slice_mode_changed)

        slice_bounds_row = QHBoxLayout()
        self.min_slice_spin = QSpinBox()
        self.min_slice_spin.setRange(10, 600)
        self.min_slice_spin.setSingleStep(5)
        self.min_slice_spin.setValue(30)
        self.min_slice_spin.setSuffix(" s min")
        self.max_slice_spin = QSpinBox()
        self.max_slice_spin.setRange(15, 900)
        self.max_slice_spin.setSingleStep(5)
        self.max_slice_spin.setValue(150)
        self.max_slice_spin.setSuffix(" s max")
        slice_bounds_row.addWidget(self.min_slice_spin)
        slice_bounds_row.addWidget(self.max_slice_spin)
        form.addRow("Slice-Grenzen:", slice_bounds_row)
        self._on_slice_mode_changed(self.slice_mode_combo.currentText())

        self.xfade_win_spin = QSpinBox()
        self.xfade_win_spin.setRange(6, 120)
        self.xfade_win_spin.setSingleStep(5)
        self.xfade_win_spin.setValue(20)
        self.xfade_win_spin.setSuffix(" s / Übergang")
        form.addRow("Übergangs-Fenster:", self.xfade_win_spin)

        self.radio_mid30.toggled.connect(self._on_length_mode_toggled)
        self.radio_xfade_prev.toggled.connect(self._on_length_mode_toggled)
        self._on_length_mode_toggled()

        self.lufs_spin = QDoubleSpinBox()
        self.lufs_spin.setRange(-24.0, -8.0)
        self.lufs_spin.setSingleStep(0.5)
        self.lufs_spin.setValue(-14.0)
        self.lufs_spin.setSuffix(" LUFS")
        form.addRow("Ziel-Lautheit:", self.lufs_spin)

        # Overlay controls
        self.overlay_style_combo = QComboBox()
        self.overlay_style_combo.addItems(list(OVERLAY_STYLES))
        if "telemetry" in OVERLAY_STYLES:
            self.overlay_style_combo.setCurrentText("telemetry")
        form.addRow("Overlay-Stil:", self.overlay_style_combo)

        self.crew_edit = QLineEdit()
        self.crew_edit.setText("synapsLABS")
        self.crew_edit.setPlaceholderText("Crew / DJ Name")
        form.addRow("Crew / DJ:", self.crew_edit)

        self.custom_text_edit = QLineEdit()
        self.custom_text_edit.setPlaceholderText("Individueller Zusatztext im Video…")
        form.addRow("Eigener Text:", self.custom_text_edit)

        # Visual backend & pipe controls
        self.backend_combo = QComboBox()
        self.backend_combo.addItems(["ffmpeg", "pipe"])
        form.addRow("Visual-Backend:", self.backend_combo)

        self.visual_combo = QComboBox()
        self.visual_combo.addItems(["spectrum", "waves"])
        form.addRow("FFmpeg-Visual:", self.visual_combo)

        self.pipe_mode_combo = QComboBox()
        self.pipe_mode_combo.addItems(list(VISUAL_MODES))
        form.addRow("Pipe-Visualiser:", self.pipe_mode_combo)

        self.pipe_cycle_spin = QDoubleSpinBox()
        self.pipe_cycle_spin.setRange(0.0, 600.0)
        self.pipe_cycle_spin.setDecimals(1)
        self.pipe_cycle_spin.setSingleStep(5.0)
        self.pipe_cycle_spin.setValue(0.0)
        self.pipe_cycle_spin.setSuffix(" s (0=aus)")
        form.addRow("Mode-Cycle:", self.pipe_cycle_spin)

        pipe_row = QHBoxLayout()
        self.pipe_cmd_edit = QLineEdit()
        self.pipe_cmd_edit.setText(DEFAULT_PIPE_CMD)
        self.pipe_cmd_edit.setPlaceholderText(DEFAULT_PIPE_CMD)
        self.pipe_browse_btn = QPushButton("…")
        self.pipe_browse_btn.setFixedWidth(34)
        self.pipe_browse_btn.clicked.connect(self._on_browse_pipe_cmd)
        pipe_row.addWidget(self.pipe_cmd_edit)
        pipe_row.addWidget(self.pipe_browse_btn)
        form.addRow("Pipe-Kommando:", pipe_row)

        self.pipe_pix_fmt_combo = QComboBox()
        self.pipe_pix_fmt_combo.addItems(["rgba", "rgb24", "yuv420p"])
        form.addRow("Pipe-Pixelformat:", self.pipe_pix_fmt_combo)

        self.preset_combo = QComboBox()
        self.preset_combo.addItems(list(PRESETS.keys()))
        form.addRow("Export-Preset:", self.preset_combo)

        self.crf_spin = QSpinBox()
        self.crf_spin.setRange(0, 35)
        self.crf_spin.setValue(0)
        self.crf_spin.setSpecialValueText("Preset-Standard")
        self.crf_spin.setToolTip("0 = Standardwert des Export-Presets, 10..35 = eigener libx264 CRF (höher = kleinere Datei)")
        form.addRow("x264 CRF:", self.crf_spin)


        # Local vs. Proxmox CT SSH execution
        self.exec_target_combo = QComboBox()
        self.exec_target_combo.addItems(["local", "ssh"])
        form.addRow("Ausführungsort:", self.exec_target_combo)

        self.ssh_host_edit = QLineEdit()
        self.ssh_host_edit.setText(os.environ.get("SYNAPSMIX_REMOTE_SSH", ""))
        self.ssh_host_edit.setPlaceholderText("z. B. user@192.168.1.50 (Proxmox CT)")
        form.addRow("SSH-Ziel (CT):", self.ssh_host_edit)

        self.ssh_dir_edit = QLineEdit()
        self.ssh_dir_edit.setText(os.environ.get("SYNAPSMIX_REMOTE_DIR", str(PROJECT_DIR)))
        self.ssh_dir_edit.setPlaceholderText(str(PROJECT_DIR))
        form.addRow("CT-Projektpfad:", self.ssh_dir_edit)

        self.backend_combo.currentTextChanged.connect(self._on_backend_changed)
        self._on_backend_changed(self.backend_combo.currentText())

        self.exec_target_combo.currentTextChanged.connect(self._on_exec_target_changed)
        self._on_exec_target_changed(self.exec_target_combo.currentText())

        cfg_layout.addLayout(form)

        path_info = QLabel(
            f"Work:   {DEFAULT_WORK_DIR}\nExport: {DEFAULT_EXPORT_DIR}"
        )
        path_info.setObjectName("pathInfo")
        path_info.setWordWrap(True)
        cfg_layout.addWidget(path_info)

        action_row = QHBoxLayout()
        self.preview_btn = QPushButton("Übergangs-Vorschau")
        self.preview_btn.setObjectName("previewButton")
        self.preview_btn.setMinimumHeight(40)
        self.preview_btn.clicked.connect(self._on_start_transition_preview)

        self.run_btn = QPushButton("Mix & Video exportieren")
        self.run_btn.setObjectName("runButton")
        self.run_btn.setMinimumHeight(40)
        self.run_btn.clicked.connect(self._on_start_pipeline)

        action_row.addWidget(self.preview_btn)
        action_row.addWidget(self.run_btn, stretch=1)
        cfg_layout.addLayout(action_row)

        top_split.addWidget(cfg_box, stretch=2)

        # Bottom: Progress + Live Log
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        main_layout.addWidget(self.progress_bar)

        log_box = QGroupBox("Live-Log")
        log_layout = QVBoxLayout(log_box)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        log_layout.addWidget(self.log_view)
        main_layout.addWidget(log_box, stretch=2)

    def _resolve_bpm_cache_file(self) -> Path:
        for attr in ("work_dir", "DEFAULT_WORK_DIR"):
            val = getattr(self, attr, None)
            if val:
                return Path(val) / "analysis_cache.json"
        if "DEFAULT_WORK_DIR" in globals():
            return Path(globals()["DEFAULT_WORK_DIR"]) / "analysis_cache.json"
        return Path(__file__).resolve().parent.parent / "work" / "analysis_cache.json"

    def _start_playlist_analysis(self) -> None:
        paths = self._current_tracks()
        if not paths:
            self._append_log("Playlist analysieren: Keine Tracks in der Playlist.")
            return

        self.btn_analyze_playlist.setEnabled(False)
        self.btn_sort_bpm_asc.setEnabled(False)
        self.btn_sort_bpm_desc.setEnabled(False)
        self._append_log(f"Analysiere Playlist ({len(paths)} Track(s))...")

        cache_file = self._resolve_bpm_cache_file()
        cache_file.parent.mkdir(parents=True, exist_ok=True)

        class _PlaylistAnalyzeWorker(QThread):
            finished_rows = Signal(list)
            failed = Signal(str)

            def __init__(self, track_paths: list[Path], cache_path: Path) -> None:
                super().__init__()
                self._track_paths = track_paths
                self._cache_path = cache_path

            def run(self) -> None:
                try:
                    rows = analyze_tracks(self._track_paths, cache_file=self._cache_path)
                    self.finished_rows.emit(rows)
                except Exception as exc:
                    self.failed.emit(str(exc))

        def _on_done(rows: list[dict]) -> None:
            self.btn_analyze_playlist.setEnabled(True)
            self.btn_sort_bpm_asc.setEnabled(True)
            self.btn_sort_bpm_desc.setEnabled(True)
            count = len(rows or [])
            self._append_log(f"Playlist-Analyse abgeschlossen: {count} Track(s) im Cache.")
            if hasattr(self, "bpm_summary_label"):
                self.bpm_summary_label.setText(f"BPM-Übersicht: {count} Track(s) analysiert")

        def _on_err(err_msg: str) -> None:
            self.btn_analyze_playlist.setEnabled(True)
            self.btn_sort_bpm_asc.setEnabled(True)
            self.btn_sort_bpm_desc.setEnabled(True)
            self._append_log(f"Fehler bei Playlist-Analyse: {err_msg}")

        self._playlist_analyze_worker = _PlaylistAnalyzeWorker(paths, cache_file)
        self._playlist_analyze_worker.finished_rows.connect(_on_done)
        self._playlist_analyze_worker.failed.connect(_on_err)
        self._playlist_analyze_worker.start()

    def _start_bpm_sort(self, descending: bool) -> None:
        paths = self._current_tracks()
        if len(paths) < 2:
            self._append_log("BPM-Sortierung: Mindestens 2 Tracks in der Playlist nötig.")
            return

        self.btn_sort_bpm_asc.setEnabled(False)
        self.btn_sort_bpm_desc.setEnabled(False)
        direction_label = "absteigend" if descending else "aufsteigend"
        self._append_log(f"Analysiere BPM für {len(paths)} Track(s) und sortiere {direction_label}...")

        cache_file = self._resolve_bpm_cache_file()
        cache_file.parent.mkdir(parents=True, exist_ok=True)

        class _BpmSortWorker(QThread):
            finished_rows = Signal(list, bool)
            failed = Signal(str, bool)

            def __init__(self, track_paths: list[Path], cache_path: Path, desc: bool) -> None:
                super().__init__()
                self._track_paths = track_paths
                self._cache_path = cache_path
                self._desc = desc

            def run(self) -> None:
                try:
                    rows = analyze_tracks(self._track_paths, cache_file=self._cache_path)
                    self.finished_rows.emit(rows, self._desc)
                except Exception as exc:
                    self.failed.emit(str(exc), self._desc)

        self._bpm_sort_worker = _BpmSortWorker(paths, cache_file, descending)
        self._bpm_sort_worker.finished_rows.connect(self._apply_bpm_sort)
        self._bpm_sort_worker.failed.connect(self._on_bpm_sort_failed)
        self._bpm_sort_worker.start()

    def _on_bpm_sort_failed(self, err_msg: str, _descending: bool) -> None:
        self.btn_sort_bpm_asc.setEnabled(True)
        self.btn_sort_bpm_desc.setEnabled(True)
        self._append_log(f"Fehler bei BPM-Sortierung: {err_msg}")

    def _apply_bpm_sort(self, rows: list[dict], descending: bool) -> None:
        self.btn_sort_bpm_asc.setEnabled(True)
        self.btn_sort_bpm_desc.setEnabled(True)

        bpm_by_resolved: dict[str, float] = {}
        iterable_rows = list(rows.items()) if isinstance(rows, dict) else [(None, r) for r in (rows or [])]
        for fallback_key, row in iterable_rows:
            if not isinstance(row, dict):
                continue
            raw_path = row.get("path") or row.get("file") or row.get("audio_path") or fallback_key
            bpm_val = row.get("bpm")
            if raw_path and bpm_val is not None:
                try:
                    f_bpm = float(bpm_val)
                    if f_bpm > 0:
                        bpm_by_resolved[str(Path(raw_path).resolve())] = f_bpm
                except (TypeError, ValueError):
                    pass

        current_paths = self._current_tracks()
        scored: list[tuple[int, float, int, Path]] = []
        missing_count = 0
        for idx, pth in enumerate(current_paths):
            res_key = str(pth.resolve())
            bpm = bpm_by_resolved.get(res_key)
            if bpm is None:
                missing_count += 1
                # Tracks ohne BPM ans Ende sortieren (rank=1)
                scored.append((1, 0.0, idx, pth))
            else:
                key_bpm = -bpm if descending else bpm
                scored.append((0, key_bpm, idx, pth))

        scored.sort(key=lambda item: (item[0], item[1], item[2]))

        self.playlist_widget.clear()
        for _, _, _, pth in scored:
            self.playlist_widget.addItem(str(pth))

        direction_label = "absteigend" if descending else "aufsteigend"
        extra = f" ({missing_count} ohne BPM ans Ende)" if missing_count else ""
        self._append_log(f"Playlist nach BPM {direction_label} sortiert{extra}.")

    def _on_exec_target_changed(self, target_mode: str) -> None:
        is_remote = target_mode == "ssh"
        self.ssh_host_edit.setEnabled(is_remote)
        self.ssh_dir_edit.setEnabled(is_remote)

    def _on_pick_random_from_folder(self) -> None:
        dlg = RandomFolderPickDialog(
            initial_dir=self._last_random_dir,
            default_count=self._last_random_count,
            parent=self,
        )
        if dlg.exec() != QDialog.Accepted:
            return
        chosen, replace_existing, root_dir = dlg.picked_paths()
        self._last_random_dir = root_dir
        self._last_random_count = len(chosen)

        if replace_existing:
            self.playlist_widget.clear()

        existing = {
            self.playlist_widget.item(i).text()
            for i in range(self.playlist_widget.count())
        }
        added = 0
        for p in chosen:
            s = str(p)
            if s not in existing:
                self.playlist_widget.addItem(s)
                existing.add(s)
                added += 1

        self._append_log(
            f"Zufallsauswahl aus '{root_dir}' (rekursiv): {added} Track(s) geladen (Playlist gesamt: {self.playlist_widget.count()})"
        )

    def _collect_preset_data(self) -> dict:
        return {
            "version": 1,
            "playlist": [str(p) for p in self._current_tracks()],
            "mix": {
                "crossfade_sec": float(self.crossfade_spin.value()),
                "beat_sync": bool(self.beat_sync_chk.isChecked()),
                "use_mid_slice": bool(self.radio_mid30.isChecked()),
                "use_transition_preview": bool(self.radio_xfade_prev.isChecked()),
                "slice_sec": int(self.slice_spin.value()),
                "slice_mode": self.slice_mode_combo.currentText(),
                "min_slice_sec": int(self.min_slice_spin.value()),
                "max_slice_sec": int(self.max_slice_spin.value()),
                "transition_preview_sec": int(self.xfade_win_spin.value()),
                "target_lufs": float(self.lufs_spin.value()),
            },
            "overlay": {
                "style": self.overlay_style_combo.currentText(),
                "crew_name": self.crew_edit.text().strip(),
                "custom_text": self.custom_text_edit.text().strip(),
            },
            "visual": {
                "backend": self.backend_combo.currentText(),
                "visual_mode": self.visual_combo.currentText(),
                "pipe_mode": self.pipe_mode_combo.currentText(),
                "pipe_cycle_sec": float(self.pipe_cycle_spin.value()),
                "pipe_cmd": self.pipe_cmd_edit.text().strip() or DEFAULT_PIPE_CMD,
                "pipe_pix_fmt": self.pipe_pix_fmt_combo.currentText(),
                "preset": self.preset_combo.currentText(),
                "crf": int(self.crf_spin.value()),
            },
            "execution": {
                "target": self.exec_target_combo.currentText(),
                "ssh_host": self.ssh_host_edit.text().strip(),
                "ssh_dir": self.ssh_dir_edit.text().strip() or str(PROJECT_DIR),
            },
        }

    def _apply_preset_data(self, data: dict) -> None:
        playlist = data.get("playlist")
        if isinstance(playlist, list):
            self.playlist_widget.clear()
            for item_path in playlist:
                if item_path:
                    self.playlist_widget.addItem(str(item_path))

        mix = data.get("mix") or {}
        if "crossfade_sec" in mix:
            self.crossfade_spin.setValue(float(mix["crossfade_sec"]))
        if "beat_sync" in mix:
            self.beat_sync_chk.setChecked(bool(mix["beat_sync"]))
        if "slice_sec" in mix:
            self.slice_spin.setValue(max(5, int(mix["slice_sec"])))
        if "slice_mode" in mix and str(mix["slice_mode"]) in ("fixed", "auto_tensor"):
            self.slice_mode_combo.setCurrentText(str(mix["slice_mode"]))
        if "min_slice_sec" in mix:
            self.min_slice_spin.setValue(max(10, int(mix["min_slice_sec"])))
        if "max_slice_sec" in mix:
            self.max_slice_spin.setValue(max(15, int(mix["max_slice_sec"])))
        if "transition_preview_sec" in mix:
            self.xfade_win_spin.setValue(max(6, int(mix["transition_preview_sec"])))
        if bool(mix.get("use_transition_preview")):
            self.radio_xfade_prev.setChecked(True)
        elif "use_mid_slice" in mix:
            if bool(mix["use_mid_slice"]):
                self.radio_mid30.setChecked(True)
            else:
                self.radio_full.setChecked(True)
        if "target_lufs" in mix:
            self.lufs_spin.setValue(float(mix["target_lufs"]))

        ov = data.get("overlay") or {}
        if "style" in ov and str(ov["style"]) in OVERLAY_STYLES:
            self.overlay_style_combo.setCurrentText(str(ov["style"]))
        if "crew_name" in ov:
            self.crew_edit.setText(str(ov["crew_name"]))
        if "custom_text" in ov:
            self.custom_text_edit.setText(str(ov["custom_text"]))

        vis = data.get("visual") or {}
        if "backend" in vis:
            idx = self.backend_combo.findText(str(vis["backend"]))
            if idx >= 0:
                self.backend_combo.setCurrentIndex(idx)
        if "visual_mode" in vis:
            idx = self.visual_combo.findText(str(vis["visual_mode"]))
            if idx >= 0:
                self.visual_combo.setCurrentIndex(idx)
        if "pipe_mode" in vis:
            idx = self.pipe_mode_combo.findText(str(vis["pipe_mode"]))
            if idx >= 0:
                self.pipe_mode_combo.setCurrentIndex(idx)
        if "pipe_cycle_sec" in vis:
            self.pipe_cycle_spin.setValue(max(0.0, float(vis["pipe_cycle_sec"])))
        if "pipe_cmd" in vis:
            cmd_val = str(vis["pipe_cmd"]).strip()
            self.pipe_cmd_edit.setText(cmd_val if cmd_val else DEFAULT_PIPE_CMD)
        if "pipe_pix_fmt" in vis:
            idx = self.pipe_pix_fmt_combo.findText(str(vis["pipe_pix_fmt"]))
            if idx >= 0:
                self.pipe_pix_fmt_combo.setCurrentIndex(idx)
        if "preset" in vis:
            idx = self.preset_combo.findText(str(vis["preset"]))
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)
        if "crf" in vis:
            self.crf_spin.setValue(max(0, min(35, int(vis["crf"]))))

        exe = data.get("execution") or {}
        if "target" in exe:
            idx = self.exec_target_combo.findText(str(exe["target"]))
            if idx >= 0:
                self.exec_target_combo.setCurrentIndex(idx)
        if "ssh_host" in exe:
            self.ssh_host_edit.setText(str(exe["ssh_host"]))
        if "ssh_dir" in exe and str(exe["ssh_dir"]).strip():
            self.ssh_dir_edit.setText(str(exe["ssh_dir"]).strip())
            if hasattr(self, "_on_slice_mode_changed") and hasattr(self, "slice_mode_combo"):
                self._on_slice_mode_changed(self.slice_mode_combo.currentText())

    def _on_save_preset(self) -> None:
        DEFAULT_PRESETS_DIR.mkdir(parents=True, exist_ok=True)
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Set-Preset als JSON speichern",
            str(DEFAULT_PRESETS_DIR / "synapsmix_set.json"),
            "JSON-Presets (*.json);;Alle Dateien (*)",
        )
        if not selected:
            return
        out_path = Path(selected)
        if out_path.suffix.lower() != ".json":
            out_path = out_path.with_suffix(".json")
        try:
            payload = self._collect_preset_data()
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            self._append_log(f"Preset gespeichert -> {out_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Fehler beim Speichern", str(exc))

    def _on_load_preset(self) -> None:
        start_dir = DEFAULT_PRESETS_DIR if DEFAULT_PRESETS_DIR.is_dir() else PROJECT_DIR
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Set-Preset (JSON) laden",
            str(start_dir),
            "JSON-Presets (*.json);;Alle Dateien (*)",
        )
        if not selected:
            return
        try:
            raw = Path(selected).read_text(encoding="utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Preset-Datei muss ein JSON-Objekt enthalten.")
            self._apply_preset_data(data)
            self._append_log(f"Preset geladen -> {selected}")
        except Exception as exc:
            QMessageBox.critical(self, "Fehler beim Laden", str(exc))

    def _on_open_slice_dialog(self) -> None:
        dlg = SliceWindowDialog(
            current_sec=int(self.slice_spin.value()),
            use_mid_slice=self.radio_mid30.isChecked(),
            parent=self,
        )
        if dlg.exec() == QDialog.Accepted:
            use_slice, sec_val = dlg.values()
            self.slice_spin.setValue(sec_val)
            if use_slice:
                self.radio_mid30.setChecked(True)
            else:
                self.radio_full.setChecked(True)

    def _on_backend_changed(self, backend_name: str) -> None:
        is_pipe = backend_name == "pipe"
        self.visual_combo.setEnabled(not is_pipe)
        self.pipe_mode_combo.setEnabled(is_pipe)
        self.pipe_cycle_spin.setEnabled(is_pipe)
        self.pipe_cmd_edit.setEnabled(is_pipe)
        self.pipe_browse_btn.setEnabled(is_pipe)
        self.pipe_pix_fmt_combo.setEnabled(is_pipe)
        if is_pipe and not self.pipe_cmd_edit.text().strip():
            self.pipe_cmd_edit.setText(DEFAULT_PIPE_CMD)

    def _on_browse_pipe_cmd(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Frame-/Shader-Generator auswählen",
            str(Path("/home/cyrano/data/cloud.local.lan/Code")),
            "Alle Dateien (*)",
        )
        if selected:
            self.pipe_cmd_edit.setText(shlex.quote(str(Path(selected).resolve())))

    def _on_slice_mode_changed(self, mode_text: str) -> None:
        is_auto = (str(mode_text).strip() == "auto_tensor")
        if hasattr(self, "min_slice_spin"):
            self.min_slice_spin.setEnabled(is_auto)
        if hasattr(self, "max_slice_spin"):
            self.max_slice_spin.setEnabled(is_auto)

    def _on_length_mode_toggled(self, _checked: bool = False) -> None:
        is_slice = self.radio_mid30.isChecked()
        is_xfade_prev = self.radio_xfade_prev.isChecked()
        self.slice_spin.setEnabled(is_slice)
        self.slice_dlg_btn.setEnabled(is_slice)
        self.xfade_win_spin.setEnabled(is_xfade_prev)
        if is_slice and self.slice_spin.value() <= 0:
            self.slice_spin.setValue(30)

    def _effective_slice_sec(self) -> float:
        if self.radio_mid30.isChecked():
            return float(self.slice_spin.value())
        return 0.0

    def _effective_transition_preview_sec(self, force_preview: bool = False) -> float:
        if force_preview or self.radio_xfade_prev.isChecked():
            return float(self.xfade_win_spin.value())
        return 0.0

    def _append_log(self, text: str) -> None:
        self.log_view.appendPlainText(text)

    def _refresh_slots_from_analysis(self, analysis_path: Path | None) -> None:
        self.slots_list.clear()
        if not analysis_path or not analysis_path.is_file():
            self.bpm_summary_label.setText("BPM-Übersicht: keine analysis.json vorhanden")
            return
        try:
            items = json.loads(analysis_path.read_text(encoding="utf-8"))
        except Exception:
            self.bpm_summary_label.setText("BPM-Übersicht: konnte analysis.json nicht lesen")
            return

        if not isinstance(items, list) or not items:
            self.bpm_summary_label.setText("BPM-Übersicht: leer")
            return

        bpms: list[float] = []
        for idx, it in enumerate(items, start=1):
            bpm_val = float(it.get("bpm") or 0.0)
            dur_val = float(it.get("duration_sec") or 0.0)
            name_val = str(it.get("name") or f"Track {idx}")
            if bpm_val > 0:
                bpms.append(bpm_val)
            self.slots_list.addItem(f"{idx:02d}. {name_val}  |  {bpm_val:.1f} BPM  |  {dur_val:.1f}s")

        if bpms:
            self.bpm_summary_label.setText(
                f"BPM: min {min(bpms):.1f} / avg {sum(bpms)/len(bpms):.1f} / max {max(bpms):.1f}"
            )
        else:
            self.bpm_summary_label.setText("BPM-Übersicht: --.- BPM")

    def _load_default_audio_dir(self) -> None:
        files = discover_audio_files(DEFAULT_AUDIO_DIR)
        self.playlist_widget.clear()
        for f in files:
            self.playlist_widget.addItem(str(f))
        self._append_log(f"audio/ geladen: {len(files)} Track(s)")
        self._refresh_slots_from_analysis(DEFAULT_WORK_DIR / "analysis.json")

    def _on_add_tracks(self) -> None:
        ext_filter = "Audio-Dateien (" + " ".join(f"*{ext}" for ext in sorted(AUDIO_EXTS)) + ");;Alle Dateien (*)"
        selected, _ = QFileDialog.getOpenFileNames(
            self,
            "Audio-Dateien auswählen",
            str(DEFAULT_AUDIO_DIR if DEFAULT_AUDIO_DIR.is_dir() else Path.home()),
            ext_filter,
        )
        for path_str in selected:
            p = str(Path(path_str).resolve())
            existing = [
                self.playlist_widget.item(i).text()
                for i in range(self.playlist_widget.count())
            ]
            if p not in existing:
                self.playlist_widget.addItem(p)

    def _on_remove_selected(self) -> None:
        for item in self.playlist_widget.selectedItems():
            row = self.playlist_widget.row(item)
            self.playlist_widget.takeItem(row)

    def _move_item(self, delta: int) -> None:
        row = self.playlist_widget.currentRow()
        if row < 0:
            return
        target = row + delta
        if 0 <= target < self.playlist_widget.count():
            item = self.playlist_widget.takeItem(row)
            self.playlist_widget.insertItem(target, item)
            self.playlist_widget.setCurrentRow(target)

    def _current_tracks(self) -> list[Path]:
        return [
            Path(self.playlist_widget.item(i).text())
            for i in range(self.playlist_widget.count())
        ]

    def _on_start_transition_preview(self) -> None:
        if len(self._current_tracks()) < 2:
            QMessageBox.information(
                self,
                "Übergangs-Vorschau",
                "Für eine Übergangs-Vorschau werden mindestens 2 Tracks in der Playlist benötigt.",
            )
            return
        self.radio_xfade_prev.setChecked(True)
        self._start_pipeline_with_options(force_transition_preview=True)

    def _on_start_pipeline(self) -> None:
        self._start_pipeline_with_options(force_transition_preview=False)

    def _start_pipeline_with_options(self, force_transition_preview: bool = False) -> None:
        tracks = self._current_tracks()
        if not tracks:
            QMessageBox.warning(self, "Keine Tracks", "Bitte zuerst mindestens einen Track in die Playlist laden.")
            return

        is_remote_ssh = self.exec_target_combo.currentText() == "ssh"
        ssh_host = self.ssh_host_edit.text().strip()
        ssh_dir = self.ssh_dir_edit.text().strip() or str(PROJECT_DIR)
        if is_remote_ssh and not ssh_host:
            QMessageBox.warning(
                self,
                "SSH-Ziel fehlt",
                "Für Ausführungsort='ssh' bitte ein SSH-Ziel (z. B. user@ct-ip) angeben.",
            )
            return

        backend_name = self.backend_combo.currentText()
        pipe_mode = self.pipe_mode_combo.currentText()
        mode_cycle_sec = float(self.pipe_cycle_spin.value()) if backend_name == "pipe" else 0.0
        raw_pipe_cmd = self.pipe_cmd_edit.text().strip() or DEFAULT_PIPE_CMD
        if backend_name == "pipe" and not raw_pipe_cmd:
            QMessageBox.warning(
                self,
                "Pipe-Kommando fehlt",
                "Für backend='pipe' bitte ein Pipe-Kommando angeben.",
            )
            return

        pipe_cmd = (
            _inject_pipe_options_into_cmd(raw_pipe_cmd, pipe_mode, mode_cycle_sec=mode_cycle_sec)
            if backend_name == "pipe"
            else None
        )

        xfade_prev_sec = self._effective_transition_preview_sec(force_preview=force_transition_preview)
        effective_slice = 0.0 if xfade_prev_sec > 0 else self._effective_slice_sec()

        if xfade_prev_sec > 0:
            mode_label = f"Übergang-Vorschau ({int(xfade_prev_sec)}s)"
        elif effective_slice > 0:
            mode_label = f"{int(effective_slice)}s Slice"
        else:
            mode_label = "Ganze Tracks"

        ov_style = self.overlay_style_combo.currentText()
        exec_label = f"ssh:{ssh_host}" if is_remote_ssh else "local"

        self.run_btn.setEnabled(False)
        self.preview_btn.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self._append_log(
            f"\n--- Starte synapsMIX Pipeline ({mode_label}, exec={exec_label}, backend={backend_name}, "
            f"pipe_mode={pipe_mode}, cycle={mode_cycle_sec:g}s, overlay={ov_style}) ---"
        )

        params = {
            "tracks": tracks,
            "crossfade_sec": float(self.crossfade_spin.value()),
            "target_lufs": float(self.lufs_spin.value()),
            "preset": self.preset_combo.currentText(),
            "visual_mode": self.visual_combo.currentText(),
            "slice_sec": effective_slice,
            "slice_mode": self.slice_mode_combo.currentText(),
            "min_slice_sec": float(self.min_slice_spin.value()),
            "max_slice_sec": float(self.max_slice_spin.value()),
            "mid_slice": bool(self.radio_mid30.isChecked()),
            "transition_preview_sec": xfade_prev_sec,
            "beat_sync": bool(self.beat_sync_chk.isChecked()),
            "work_dir": DEFAULT_WORK_DIR,
            "export_dir": DEFAULT_EXPORT_DIR,
            "backend": backend_name,
            "pipe_cmd": pipe_cmd,
            "pipe_pix_fmt": self.pipe_pix_fmt_combo.currentText(),
            "transition_mode": self.transition_mode_combo.currentText(),
            "smart_crossfade": self.chk_smart_xfade.isChecked(),
            "overlay_style": ov_style,
            "crew_name": self.crew_edit.text().strip(),
            "custom_text": self.custom_text_edit.text().strip(),
            "crf": (int(self.crf_spin.value()) if int(self.crf_spin.value()) > 0 else None),
        }

        self.worker = PipelineWorker(
            params,
            pipe_mode=pipe_mode,
            mode_cycle_sec=mode_cycle_sec,
            remote_target=ssh_host if is_remote_ssh else "",
            remote_dir=ssh_dir,
            parent=self,
        )
        self.worker.log_line.connect(self._append_log)
        self.worker.finished_ok.connect(self._on_pipeline_done)
        self.worker.failed.connect(self._on_pipeline_error)
        self.worker.start()

    def _on_pipeline_done(self, outputs: dict) -> None:
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(1)
        self.run_btn.setEnabled(True)
        self.preview_btn.setEnabled(True)
        mp4_path = outputs.get("mp4")
        tl_path = outputs.get("export_tracklist")
        analysis_path = outputs.get("analysis")
        self._refresh_slots_from_analysis(analysis_path)
        self._append_log(f"FERTIG -> MP4: {mp4_path}")
        if tl_path:
            self._append_log(f"Tracklist  -> {tl_path}")
        QMessageBox.information(
            self,
            "Export fertig",
            f"Video erstellt:\n{mp4_path}",
        )

    def _on_pipeline_error(self, err_msg: str) -> None:
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.run_btn.setEnabled(True)
        self.preview_btn.setEnabled(True)
        self._append_log(f"FEHLER: {err_msg}")
        QMessageBox.critical(self, "Pipeline-Fehler", err_msg)


def main() -> None:
    if not os.environ.get("QT_QPA_PLATFORM") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        raise RuntimeError("Kein X11/Wayland-Display gefunden (QT_QPA_PLATFORM/DISPLAY prüfen).")

    app = QApplication(sys.argv)
    app.setApplicationName("synapsMIX")
    app.setStyleSheet(CONSOLE_QSS)
    win = SynapsMixWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()