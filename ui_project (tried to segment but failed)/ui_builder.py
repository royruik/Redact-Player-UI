"""
ui_builder.py — All UI construction: topbar, timeline, tabs, feed chips,
                viewport grid, right panel. Feed add/remove management.
Mixed into RedactPlayerQt via inheritance.
"""
from PyQt6.QtWidgets import (
    QWidget, QLabel, QPushButton, QComboBox, QLineEdit, QTextEdit,
    QSpinBox, QDoubleSpinBox, QSlider, QHBoxLayout, QVBoxLayout,
    QFrame, QSizePolicy, QFileDialog, QSplitter, QStackedWidget,
    QScrollArea, QProgressBar,
)
from PyQt6.QtCore import Qt, QTimer
from feed_canvas  import FeedCanvas, ClickSlider
from feed_state import QGridLayout, _HAS_QT_MULTIMEDIA

class UIBuilderMixin:
        def _build_ui(self):
            central = QWidget()
            self.setCentralWidget(central)
            root = QVBoxLayout(central)
            root.setContentsMargins(0, 0, 0, 0)
            root.setSpacing(0)
            root.addWidget(self._build_topbar())

            splitter = QSplitter(Qt.Orientation.Horizontal)
            splitter.setHandleWidth(1)
            splitter.setStyleSheet("QSplitter::handle { background: #252530; }")

            left = QWidget(); left.setObjectName("viewport")
            ll   = QVBoxLayout(left)
            ll.setContentsMargins(0, 0, 0, 0); ll.setSpacing(0)

            self.viewport_grid_widget = QWidget()
            self.viewport_grid_widget.setObjectName("viewport")
            self.viewport_layout = QGridLayout(self.viewport_grid_widget)
            self.viewport_layout.setContentsMargins(3, 3, 3, 3)
            self.viewport_layout.setSpacing(3)
            ll.addWidget(self.viewport_grid_widget, stretch=1)
            ll.addWidget(self._build_timeline_bar())

            splitter.addWidget(left)
            splitter.addWidget(self._build_right_panel())
            splitter.setSizes([1300, 265])
            root.addWidget(splitter, stretch=1)

        def _build_topbar(self):
            bar = QWidget(); bar.setObjectName("topbar"); bar.setFixedHeight(44)
            lay = QHBoxLayout(bar)
            lay.setContentsMargins(16, 0, 16, 0); lay.setSpacing(10)

            title = QLabel("● REDACT PLAYER"); title.setObjectName("appTitle")
            lay.addWidget(title)
            lay.addSpacing(16)

            self.feed_chips_layout = QHBoxLayout()
            self.feed_chips_layout.setSpacing(6)
            self.feed_chips_layout.setContentsMargins(0, 0, 0, 0)
            lay.addLayout(self.feed_chips_layout)

            btn_add = QPushButton("＋ Add Feed")
            btn_add.setObjectName("btnAddFeed")
            btn_add.clicked.connect(self.add_feed)
            lay.addWidget(btn_add)

            btn_chunks = QPushButton("⊞ Load Chunks")
            btn_chunks.setObjectName("btnLoadChunks")
            btn_chunks.clicked.connect(self.load_chunks_folder)
            lay.addWidget(btn_chunks)

            lay.addStretch()

            # ── audio track selector ────────────────────────────────────────
            audio_lbl = QLabel("🔊")
            audio_lbl.setStyleSheet("color:#888; font-size:14px; padding-right:2px;")
            lay.addWidget(audio_lbl)

            self.audio_track_combo = QComboBox()
            self.audio_track_combo.setObjectName("audioTrackCombo")
            self.audio_track_combo.setMinimumWidth(220)
            self.audio_track_combo.addItem("None", -1)
            if _HAS_QT_MULTIMEDIA:
                self.audio_track_combo.currentIndexChanged.connect(
                    self._on_audio_track_changed)
            else:
                self.audio_track_combo.setEnabled(False)
                self.audio_track_combo.setToolTip(
                    "PyQt6.QtMultimedia not available — audio playback disabled")
            lay.addWidget(self.audio_track_combo)

            btn_load_audio = QPushButton("…")
            btn_load_audio.setObjectName("btnLoadAudio")
            btn_load_audio.setFixedWidth(28)
            btn_load_audio.setToolTip("Load a .wav file for the selected audio feed")
            btn_load_audio.clicked.connect(self._load_audio_for_selected_feed)
            lay.addWidget(btn_load_audio)

            btn_export = QPushButton("↑ EXPORT")
            btn_export.setObjectName("btnExport")
            btn_export.clicked.connect(self.export_fn)
            lay.addWidget(btn_export)
            return bar

        def _load_audio_for_selected_feed(self):
            """Let the user pick a .wav for whichever feed is currently selected
            in the audio-track combo (falls back to primary if 'None' is selected)."""
            fid = self._audio_current_feed_id if self._audio_current_feed_id >= 0 else 0
            if not any(f.feed_id == fid for f in self.feeds):
                self.log("No feed available to assign audio to.")
                return
            self._on_feed_audio_load(fid)

        def _build_timeline_bar(self):
            # Two-row bar: (1) master scrubber + time label spanning all feeds,
            # (2) transport buttons + speed. The master scrubber is the single
            # authoritative control over the shared clock for every loaded feed.
            bar = QWidget(); bar.setObjectName("timelineBar"); bar.setFixedHeight(82)
            outer = QVBoxLayout(bar)
            outer.setContentsMargins(12, 4, 12, 4); outer.setSpacing(2)

            # ── row 1: master scrubber (general control over all 4 feeds) ──
            row1 = QWidget(); row1.setObjectName("timelineBar")
            r1l  = QHBoxLayout(row1)
            r1l.setContentsMargins(0, 0, 0, 0); r1l.setSpacing(8)

            self.lbl_master_time = QLabel("00:00:00 / 00:00:00")
            self.lbl_master_time.setStyleSheet(
                "color:#aaa;font-size:10pt;font-family:'Courier New';")
            r1l.addWidget(self.lbl_master_time)

            self.scrubber = QSlider(Qt.Orientation.Horizontal)
            self.scrubber.setRange(0, 1)
            self.scrubber.setValue(0)
            self.scrubber.setStyleSheet(
                "QSlider::groove:horizontal{background:#2a2a38;height:8px;border-radius:4px;}"
                "QSlider::sub-page:horizontal{background:#e8ff47;height:8px;border-radius:4px;}"
                "QSlider::handle:horizontal{background:#ffffff;width:16px;height:16px;"
                "margin:-4px 0;border-radius:8px;}"
                "QSlider::handle:horizontal:hover{background:#e8ff47;}")
            self.scrubber.sliderPressed.connect(lambda: setattr(self, '_scrubbing', True))
            self.scrubber.sliderReleased.connect(self._on_scrubber_released)
            self.scrubber.valueChanged.connect(self._on_scrubber_moved)
            r1l.addWidget(self.scrubber, stretch=1)

            # Hidden legacy label kept so pre-existing code setting self.lbl_time
            # (e.g. _on_scrubber_moved, _set_sync_point) doesn't error out.
            self.lbl_time = QLabel("00:00:00 / 00:00:00")
            self.lbl_time.setObjectName("timelineTime")
            self.lbl_time.hide()

            outer.addWidget(row1)

            # ── row 2: transport controls ──
            row2 = QWidget(); row2.setObjectName("timelineBar")
            lay  = QHBoxLayout(row2)
            lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
            lay.addStretch(1)

            ctrl = QWidget(); ctrl.setObjectName("timelineBar")
            cl   = QHBoxLayout(ctrl)
            cl.setContentsMargins(12, 0, 12, 0); cl.setSpacing(4)

            def _btn(text, cb, main=False, tip=""):
                b = QPushButton(text)
                b.setObjectName("ctrlBtnMain" if main else "ctrlBtn")
                if tip: b.setToolTip(tip)
                b.clicked.connect(cb)
                cl.addWidget(b)
                return b

            _btn("◀◀", self.skip_backward_fn, tip="Skip back 10 s (all feeds)")
            _btn("◀",  self.prev_frame_fn,    tip="Previous frame (all feeds)")
            self.btn_play = _btn("▶", self.play_pause, main=True,
                                 tip="Play / pause all loaded feeds together")
            _btn("▶",  self.next_frame_fn,    tip="Next frame (all feeds)")
            _btn("▶▶", self.skip_forward_fn,  tip="Skip forward 10 s (all feeds)")
            cl.addSpacing(6)

            self.speed_box = QComboBox()
            self.speed_box.addItems(["0.25×", "0.5×", "1×", "2×", "3×"])
            self.speed_box.setCurrentText("1×")
            self.speed_box.currentTextChanged.connect(self._on_speed_change)
            cl.addWidget(self.speed_box)

            lay.addWidget(ctrl)
            lay.addStretch(1)
            outer.addWidget(row2)
            return bar

        def _build_right_panel(self):
            panel = QWidget(); panel.setObjectName("rightPanel"); panel.setFixedWidth(310)
            pl    = QVBoxLayout(panel)
            pl.setContentsMargins(0, 0, 0, 0); pl.setSpacing(0)

            tab_bar = QWidget(); tab_bar.setObjectName("panelTabBar")
            tl      = QHBoxLayout(tab_bar)
            tl.setContentsMargins(0, 0, 0, 0); tl.setSpacing(0)

            self._tab_btns = {}
            for name in ["REDACT", "SYNC", "LOG"]:
                b = QPushButton(name); b.setObjectName("tab")
                b.clicked.connect(lambda _, n=name: self._switch_tab(n))
                tl.addWidget(b); self._tab_btns[name] = b
            pl.addWidget(tab_bar)

            self.tab_stack = QStackedWidget()
            self.tab_stack.setStyleSheet("background:#0d0d11;")
            pl.addWidget(self.tab_stack, stretch=1)

            self._build_redact_tab()
            self._build_sync_tab()
            self._build_log_tab()
            self._switch_tab("REDACT")
            return panel

        def _section_title(self, text):
            l = QLabel(text.upper()); l.setObjectName("sectionTitle"); return l

        def _divider(self):
            line = QFrame(); line.setObjectName("divider")
            line.setFrameShape(QFrame.Shape.HLine)
            line.setStyleSheet("color: #252530;"); return line

        def _build_redact_tab(self):
            w = QWidget(); lay = QVBoxLayout(w)
            lay.setContentsMargins(12, 12, 12, 12); lay.setSpacing(8)

            lay.addWidget(self._section_title("Redaction Type"))
            pill_row = QHBoxLayout(); pill_row.setSpacing(4)
            self._type_pills = {}
            for name in ["Static", "Tracker", "Reset Raw", "Reset Face"]:
                b = QPushButton(name); b.setObjectName("typePill")
                b.clicked.connect(lambda _, n=name: self._set_redact_type(n))
                pill_row.addWidget(b); self._type_pills[name] = b
            pill_row.addStretch(); lay.addLayout(pill_row)
            self._set_redact_type("Static")

            lay.addWidget(self._divider())
            lay.addWidget(self._section_title("Selection Region"))
            self.lbl_bbox = QLabel("No region selected")
            self.lbl_bbox.setObjectName("bboxInfo"); self.lbl_bbox.setWordWrap(True)
            lay.addWidget(self.lbl_bbox)

            lay.addWidget(self._divider())
            lay.addWidget(self._section_title("Frame Range"))
            fr = QHBoxLayout()
            fr.addWidget(QLabel("Start"))
            self.entry_start = QLineEdit(); self.entry_start.setPlaceholderText("e.g. 100")
            fr.addWidget(self.entry_start)
            fr.addWidget(QLabel("End"))
            self.entry_end = QLineEdit(); self.entry_end.setPlaceholderText("e.g. 500")
            fr.addWidget(self.entry_end)
            lay.addLayout(fr)

            btn_redact = QPushButton("▣  REDACT / RESET")
            btn_redact.setObjectName("btnPrimary")
            btn_redact.clicked.connect(self.redaction_reset_fn)
            lay.addWidget(btn_redact)

            lay.addWidget(self._divider())
            lay.addWidget(self._section_title("Face Redaction"))
            ff = QHBoxLayout()
            ff.addWidget(QLabel("Conf."))
            self.conf_box = QComboBox()
            self.conf_box.addItems(["0.25","0.3","0.4","0.5","0.6","0.7","0.75","0.8","0.9"])
            self.conf_box.setCurrentText("0.5"); ff.addWidget(self.conf_box)
            ff.addWidget(QLabel("Batch"))
            self.batch_box = QComboBox()
            self.batch_box.addItems(["32","64","128","256"])
            self.batch_box.setCurrentText("64"); ff.addWidget(self.batch_box)
            lay.addLayout(ff)

            btn_face = QPushButton("◉  RUN FACE REDACT")
            btn_face.setObjectName("btnSecondary")
            btn_face.clicked.connect(self.face_redaction_fn)
            lay.addWidget(btn_face)

            lay.addWidget(self._divider())
            lay.addWidget(self._section_title("Jump To"))
            jr = QHBoxLayout()
            self.spin_hh = QSpinBox(); self.spin_hh.setRange(0, 5);  self.spin_hh.setFixedWidth(44)
            self.spin_mm = QSpinBox(); self.spin_mm.setRange(0, 59); self.spin_mm.setFixedWidth(44)
            self.spin_ss = QSpinBox(); self.spin_ss.setRange(0, 59); self.spin_ss.setFixedWidth(44)
            for sp, lbl in [(self.spin_hh,"h"),(self.spin_mm,"m"),(self.spin_ss,"s")]:
                jr.addWidget(sp); jr.addWidget(QLabel(lbl))
            lay.addLayout(jr)

            btn_jump = QPushButton("→  JUMP")
            btn_jump.setObjectName("btnSecondary")
            btn_jump.clicked.connect(self.jump_fn)
            lay.addWidget(btn_jump)
            lay.addStretch()

            self.tab_stack.addWidget(w)

        def _build_sync_tab(self):
            from PyQt6.QtWidgets import QScrollArea
            scroll = QScrollArea(); scroll.setWidgetResizable(True)
            scroll.setStyleSheet("QScrollArea{border:none;background:#0d0d11;}")
            w = QWidget(); lay = QVBoxLayout(w)
            lay.setContentsMargins(12,12,12,12); lay.setSpacing(8)
            scroll.setWidget(w)

            # Manual Sync
            lay.addWidget(self._section_title("Manual Sync"))
            i1 = QLabel(
                "Scrub each video independently using its own playback bar. "
                "Press ◎ on each video to mark its sync frame. "
                "Then press SET SYNC POINT — this aligns all videos and "
                "immediately crops the viewport to the synced range.")
            i1.setWordWrap(True); i1.setStyleSheet("color:#555;font-size:10px;")
            lay.addWidget(i1)

            self._sync_status_layout = QVBoxLayout()
            self._sync_status_layout.setSpacing(3)
            lay.addLayout(self._sync_status_layout)

            btn_set = QPushButton("◎  SET SYNC POINT")
            btn_set.setObjectName("btnPrimary")
            btn_set.clicked.connect(self._set_sync_point)
            lay.addWidget(btn_set)

            self._sync_result_lbl = QLabel("")
            self._sync_result_lbl.setWordWrap(True)
            self._sync_result_lbl.setStyleSheet("color:#47d4ff;font-size:10px;")
            lay.addWidget(self._sync_result_lbl)

            lay.addWidget(self._divider())

            # Crop info
            lay.addWidget(self._section_title("Crop Range"))
            self._crop_preview_lbl = QLabel("No sync point set.")
            self._crop_preview_lbl.setWordWrap(True)
            self._crop_preview_lbl.setStyleSheet("color:#888;font-size:10px;")
            lay.addWidget(self._crop_preview_lbl)

            btn_reset_crop = QPushButton("↺  RESET CROP")
            btn_reset_crop.setObjectName("btnSecondary")
            btn_reset_crop.clicked.connect(self._reset_crop)
            lay.addWidget(btn_reset_crop)

            self._btn_unlock_feeds = QPushButton("🔓  UNLOCK FEED CONTROLS")
            self._btn_unlock_feeds.setObjectName("btnSecondary")
            self._btn_unlock_feeds.setToolTip(
                "Temporarily unlock per-feed sliders and step buttons.\n"
                "Warning: scrubbing a secondary feed will alter its sync offset.")
            self._btn_unlock_feeds.setCheckable(True)
            self._btn_unlock_feeds.setChecked(False)
            self._btn_unlock_feeds.clicked.connect(self._toggle_feed_lock)
            lay.addWidget(self._btn_unlock_feeds)

            lay.addWidget(self._divider())

            # Auto-Sync OCR
            lay.addWidget(self._section_title("Auto-Sync (OCR Timestamp)"))
            self.offset_form_layout = QVBoxLayout()
            self.offset_form_layout.setSpacing(6)
            lay.addLayout(self.offset_form_layout)
            self._offset_spins: list[QDoubleSpinBox] = []
            btn_auto = QPushButton("⟳  AUTO-SYNC (TIMESTAMP)")
            btn_auto.setObjectName("btnPrimary")
            btn_auto.clicked.connect(self._auto_sync)
            lay.addWidget(btn_auto)
            btn_apply = QPushButton("✓  APPLY OFFSETS")
            btn_apply.setObjectName("btnSecondary")
            btn_apply.clicked.connect(self._apply_offsets)
            lay.addWidget(btn_apply)
            lay.addWidget(self._divider())

            # ── Audio Sync ──────────────────────────────────────────────────
            lay.addWidget(self._section_title("Audio Sync"))
            info_audio = QLabel(
                "Audio is auto-extracted from each video (use ♪ on the "
                "feed bar to override with a .wav). Load the mic .wav "
                "below, then click DETECT ALERT to sync.")
            info_audio.setWordWrap(True)
            info_audio.setStyleSheet("color:#555;font-size:10px;")
            lay.addWidget(info_audio)

            # Mic wav row
            mic_row = QHBoxLayout()
            mic_lbl = QLabel("Mic.wav")
            mic_lbl.setStyleSheet("color:#47d4ff;font-size:10px;min-width:60px;")
            self._mic_path_lbl = QLabel("not loaded")
            self._mic_path_lbl.setStyleSheet("color:#555;font-size:9px;")
            self._mic_path_lbl.setWordWrap(True)
            btn_mic = QPushButton("…")
            btn_mic.setFixedWidth(26)
            btn_mic.setObjectName("btnSecondary")
            btn_mic.clicked.connect(self._load_mic_wav)
            mic_row.addWidget(mic_lbl)
            mic_row.addWidget(self._mic_path_lbl, stretch=1)
            mic_row.addWidget(btn_mic)
            lay.addLayout(mic_row)

            self._audio_result_lbl = QLabel("")
            self._audio_result_lbl.setWordWrap(True)
            self._audio_result_lbl.setStyleSheet("color:#47d4ff;font-size:10px;")
            lay.addWidget(self._audio_result_lbl)

            btn_detect = QPushButton("◉  DETECT ALERT & SYNC AUDIO")
            btn_detect.setObjectName("btnPrimary")
            btn_detect.clicked.connect(self._audio_sync)
            lay.addWidget(btn_detect)


            lay.addStretch()

            self.tab_stack.addWidget(scroll)

        def _build_log_tab(self):
            w = QWidget(); lay = QVBoxLayout(w)
            lay.setContentsMargins(12, 12, 12, 12); lay.setSpacing(8)

            lay.addWidget(self._section_title("Console Output"))
            self.console = QTextEdit()
            self.console.setObjectName("console"); self.console.setReadOnly(True)
            lay.addWidget(self.console, stretch=1)

            btn_clear = QPushButton("✕  CLEAR LOG")
            btn_clear.setObjectName("btnDanger")
            btn_clear.clicked.connect(self.console.clear)
            lay.addWidget(btn_clear)

            self.tab_stack.addWidget(w)

        def _switch_tab(self, name: str):
            for n, b in self._tab_btns.items():
                b.setObjectName("tabActive" if n == name else "tab")
                b.setStyleSheet(""); b.style().unpolish(b); b.style().polish(b)
            self.tab_stack.setCurrentIndex({"REDACT": 0, "SYNC": 1, "LOG": 2}[name])

        # ------------------------------------------------------------------ #
        #  Logging helper
        # ------------------------------------------------------------------ #

        def log(self, msg: str):
            self.console.append(msg)
            self.console.ensureCursorVisible()

        # ------------------------------------------------------------------ #
        #  Feed management
        # ------------------------------------------------------------------ #

        def add_feed(self):
            if len(self.feeds) >= self.MAX_FEEDS:
                self.log(f"Maximum {self.MAX_FEEDS} feeds already loaded."); return

            path, _ = QFileDialog.getOpenFileName(
                self, "Select video file", "./",
                "Video files (*.mp4 *.avi *.mov *.mkv)")
            if not path:
                return

            try:
                feed = FeedState(feed_id=len(self.feeds), file_path=path)
            except IOError as e:
                self.log(f"ERROR loading feed: {e}"); return
            except Exception as e:
                self.log(f"ERROR loading feed: {e}")
                traceback.print_exc()
                return

            self.feeds.append(feed)
            t = FeedDecodeThread(feed)
            t.start()
            self._feed_threads[feed.feed_id] = t
            role = "primary" if feed.feed_id == 0 else "viewer"
            self.log(f"Feed {feed.feed_id+1} [{role}]: {feed.label}  "
                     f"{feed.frame_w}×{feed.frame_h} @ {feed.fps:.2f}fps  "
                     f"dur={FeedState.fmt_time(feed.duration_s)}")

            feed._known_start = None
            feed.offset_s     = 0.0

            # Auto-extract audio from video before building viewport
            self._auto_extract_audio(feed)

            self._rebuild_viewport()
            self._rebuild_sync_offsets()
            self._rebuild_feed_chips()
            self._refresh_audio_track_combo()

            # On first primary feed load, init metadata so Play is instant
            if feed.feed_id == 0:
                try:
                    self._init_primary(feed)
                except Exception as e:
                    self.log(f"ERROR initializing primary feed: {e}")
                    traceback.print_exc()

        def _init_primary(self, feed0):
            """Set up playback cap for feed0.

            Reuses feed0.cap (already open from FeedState.__init__) for normal
            playback — avoids opening the same file twice, which breaks H.264
            decoding on Windows (second handle reads but cap.read() returns False).

            Only opens a new cap when playing the face-redacted version, which is
            a different file entirely.
            """
            face_path = "temp_dir_face/video_face.mp4"
            if os.path.exists(face_path):
                # Face-redacted file — different path, needs its own cap
                in_path = face_path
                if self.video is not None and self.video is not feed0.cap:
                    self.video.release()
                self.video = self._safe_open_cap(in_path)
            else:
                # Raw file — reuse the cap FeedState already has open
                in_path = feed0.file_path
                if self.video is not None and self.video is not feed0.cap:
                    self.video.release()
                self.video = feed0.cap

            self.face_video_file_path = in_path
            self.fps          = feed0.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.frame_w      = int(feed0.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_h      = int(feed0.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.total_frames = int(feed0.cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # sync FeedState metadata
            feed0.fps          = self.fps
            feed0.total_frames = self.total_frames
            feed0.frame_w      = self.frame_w
            feed0.frame_h      = self.frame_h
            feed0.duration_s   = self.total_frames / self.fps

            h, m, s = self._fmt_hms(feed0.duration_s)
            self.total_dur = f"{h:02d}:{m:02d}:{s:02d}"

            self.scrubber.setRange(0, max(self.total_frames, 1))
            self.scrubber.setValue(0)
            self.lbl_time.setText(f"00:00:00 / {self.total_dur}")

            self.log(f"Primary: {feed0.label}  {self.frame_w}×{self.frame_h} "
                     f"@ {self.fps:.2f}fps  {self.total_dur}")

            # Tune timer interval to the video fps so the tick fires at least once
            # per frame. Cap at 1ms — Qt/OS won't go lower anyway.
            self._set_timer_interval(self.fps)

            for d in ["./temp_dir/raw/720p", "./temp_dir/raw/4K",
                      "./temp_dir/face/720p", "./temp_dir/face/4K",
                      "./temp_dir/redact/720p", "./temp_dir/redact/4K"]:
                os.makedirs(d, exist_ok=True)

        def remove_feed(self, feed_id: int):
            target = next((f for f in self.feeds if f.feed_id == feed_id), None)
            if not target:
                return

            # Reset all playback state when primary is removed
            if feed_id == 0:
                self.is_playing = False
                self.btn_play.setText("▶")
                self._audio_pause()
                # Only release self.video if it's a separate cap (face-redacted path).
                # If it's feed0.cap, target.release() below will close it.
                if self.video is not None and (not self.feeds or self.video is not self.feeds[0].cap):
                    self.video.release()
                self.video = None
                self.fps           = None
                self.frame_w       = None
                self.frame_h       = None
                self.total_frames  = 0
                self.frame_num     = 1
                self.master_pos_s  = 0.0
                self.total_dur     = "00:00:00"
                self.face_video_file_path = None
                for vc in self.video_chunks:
                    vc.release()
                self.video_chunks.clear()
                self.num_of_video_chunks    = None
                self.frames_per_video_chunk = None
                self.scrubber.setRange(0, 1)
                self.scrubber.setValue(0)
                self.lbl_time.setText("00:00:00 / 00:00:00")

            was_primary_removal = (feed_id == 0)

            t = self._feed_threads.pop(feed_id, None)
            if t: t.stop()
            target.release()
            self.feeds.remove(target)
            for i, f in enumerate(self.feeds):
                f.feed_id = i
            self.log(f"Feed {feed_id+1} removed.")

            # If the primary was removed but other feeds remain, promote the
            # next feed to primary and rebase all offsets to it — otherwise
            # playback would stall (self.video is None) and the surviving feeds'
            # offset_s values would still be relative to the (now-gone) old
            # primary, causing instant desync when the user presses Play again.
            if was_primary_removal and self.feeds:
                new_primary = self.feeds[0]
                try:
                    self._init_primary(new_primary)
                except Exception as e:
                    self.log(f"ERROR promoting new primary: {e}")
                    traceback.print_exc()
                # Rebase offsets so new primary is the zero reference
                base = new_primary.offset_s
                for f in self.feeds:
                    f.offset_s = f.offset_s - base
                self.master_pos_s         = 0.0
                self.frame_num            = max(1, self._primary_crop_start() + 1)
                self._last_tick           = time.time()
                self._last_rendered_frame = -1

            self._rebuild_viewport()
            self._rebuild_sync_offsets()
            self._rebuild_feed_chips()
            self._refresh_audio_track_combo()
            # Preserve the per-feed slider lock state after a rebuild if still synced
            self._set_feed_scrubs_enabled(not self._sync_locked())
            self._update_master_scrubber()
            # The combo may have snapped to a different feed — make sure the
            # QMediaPlayer's source matches what's now selected.
            self._load_audio_source()

        def _show_first_frame(self, feed):
            try:
                with feed.cap_lock:
                    feed.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = feed.cap.read()
                    feed.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                if ret and frame is not None and feed.feed_id < len(self.feed_canvases):
                    self.feed_canvases[feed.feed_id].display_frame(frame)
            except Exception:
                traceback.print_exc()

        def _refresh_all_canvases(self):
            """Re-display each feed's current frame after a viewport rebuild."""
            for i, feed in enumerate(self.feeds):
                if i >= len(self.feed_canvases):
                    break
                try:
                    target_frame = feed.current_frame_num
                    with feed.cap_lock:
                        feed.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                        ret, frame = feed.cap.read()
                        # restore cap position
                        feed.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    if ret and frame is not None:
                        self.feed_canvases[i].display_frame(frame)
                        self.feed_canvases[i]._update_feed_bar()
                except Exception:
                    traceback.print_exc()

        def _rebuild_viewport(self):
            while self.viewport_layout.count():
                item = self.viewport_layout.takeAt(0)
                if item.widget():
                    item.widget().setParent(None)
            self.feed_canvases.clear()

            # Reset all possible row/column stretches so removing a feed
            # (e.g. 2-feed 1×2 → 1-feed 1×1) doesn't leave stale stretches
            # that keep the remaining canvas pinned to a fraction of the space.
            for r in range(3): self.viewport_layout.setRowStretch(r, 0)
            for c in range(3): self.viewport_layout.setColumnStretch(c, 0)

            n = len(self.feeds)
            if n == 0:
                ph = QLabel("Use  ＋ Add Feed  or  ⊞ Load Chunks  to load a video")
                ph.setAlignment(Qt.AlignmentFlag.AlignCenter)
                ph.setStyleSheet("color: #333; font-size: 16px;")
                self.viewport_layout.addWidget(ph, 0, 0)
                return

            cols = max(1, math.ceil(math.sqrt(n)))
            rows = max(1, math.ceil(n / cols))
            for r in range(rows): self.viewport_layout.setRowStretch(r, 1)
            for c in range(cols): self.viewport_layout.setColumnStretch(c, 1)

            for idx, feed in enumerate(self.feeds):
                r, c   = divmod(idx, cols)
                canvas = FeedCanvas(feed, is_primary=(idx == 0))
                canvas.bboxSelected.connect(self._on_bbox_selected)
                canvas.removeRequested.connect(self.remove_feed)
                canvas.scrubRequested.connect(self._on_feed_scrub)
                canvas.syncMarkRequested.connect(self._on_feed_sync_mark)
                canvas.exportRequested.connect(self._export_feed)
                canvas.audioLoadRequested.connect(self._on_feed_audio_load)
                self.viewport_layout.addWidget(canvas, r, c)
                self.feed_canvases.append(canvas)

            # Schedule a repaint of all canvases so existing feeds don't go dark
            # after a rebuild (new GL widgets need one event-loop tick to initialise)
            QTimer.singleShot(80, self._refresh_all_canvases)

        def _rebuild_feed_chips(self):
            while self.feed_chips_layout.count():
                item = self.feed_chips_layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()

            colors = ["#e8ff47", "#47d4ff", "#ff8c47", "#bf47ff"]
            for feed in self.feeds:
                color = colors[feed.feed_id % 4]
                chip  = QPushButton(f"● {feed.label}")
                chip.setObjectName("feedChipActive" if feed.feed_id == 0 else "feedChip")
                chip.setStyleSheet(f"color: {color};" if feed.feed_id == 0 else "")
                chip.setToolTip(f"Feed {feed.feed_id+1} — use ✕ on the video panel to remove")
                chip.setCursor(Qt.CursorShape.ArrowCursor)
                self.feed_chips_layout.addWidget(chip)

        def _rebuild_sync_offsets(self):
            if hasattr(self,"_sync_status_layout"): self._refresh_sync_panel()
            while self.offset_form_layout.count():
                item = self.offset_form_layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            self._offset_spins.clear()

            colors = ["#e8ff47", "#47d4ff", "#ff8c47", "#bf47ff"]
            for feed in self.feeds:
                row   = QHBoxLayout()
                color = colors[feed.feed_id % 4]
                _sl = feed.label if len(feed.label)<=20 else feed.label[:18]+'...'
                lbl   = QLabel(f"<span style='color:{color}'>&#9679;</span> {_sl}")
                lbl.setTextFormat(Qt.TextFormat.RichText)
                row.addWidget(lbl, stretch=1)
                spin = QDoubleSpinBox()
                spin.setRange(-3600, 3600); spin.setSingleStep(0.1)
                spin.setDecimals(2); spin.setValue(feed.offset_s); spin.setSuffix(" s")
                spin.setFixedWidth(90); row.addWidget(spin)
                self._offset_spins.append(spin)
                w = QWidget(); w.setLayout(row)
                self.offset_form_layout.addWidget(w)

        # ------------------------------------------------------------------ #
        #  Chunks folder  (Path B — from main.py)
        # ------------------------------------------------------------------ #

        def load_chunks_folder(self):
            folder = QFileDialog.getExistingDirectory(
                self, "Select chunks folder (must contain 720p/ and 4K/)", "./")
            if not folder:
                return

            dir_720 = os.path.join(folder, "720p")
            dir_4K  = os.path.join(folder, "4K")
            if not os.path.isdir(dir_720) or not os.path.isdir(dir_4K):
                self.log(f"ERROR: '{folder}' must contain '720p' and '4K' subfolders.")
                return

            chunk_files = sorted(
                [f for f in os.listdir(dir_720) if f.endswith(".mp4")],
                key=lambda f: int(''.join(filter(str.isdigit, f)) or 0)
            )
            if not chunk_files:
                self.log(f"ERROR: No .mp4 files found in '{dir_720}'."); return

            cap0 = cv2.VideoCapture(os.path.join(dir_720, chunk_files[0]))
            if not cap0.isOpened():
                self.log("ERROR: Cannot open first 720p chunk."); return
            fps              = cap0.get(cv2.CAP_PROP_FPS) or 30.0
            frames_per_chunk = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT))
            cap0.release()

            cap4k   = cv2.VideoCapture(os.path.join(dir_4K, chunk_files[0]))
            frame_w = int(cap4k.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h = int(cap4k.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap4k.release()

            num_chunks   = len(chunk_files)
            total_frames = frames_per_chunk * num_chunks

            self.fps                    = fps
            self.frame_w                = frame_w
            self.frame_h                = frame_h
            self.total_frames           = total_frames
            self.frames_per_video_chunk = frames_per_chunk
            self.num_of_video_chunks    = num_chunks

            h, m, s = self._fmt_hms(total_frames / fps)
            self.total_dur = f"{h:02d}:{m:02d}:{s:02d}"

            for vc in self.video_chunks: vc.release()
            self.video_chunks.clear()
            for fname in chunk_files:
                self.video_chunks.append(cv2.VideoCapture(os.path.join(dir_720, fname)))

            if os.path.abspath(folder) != os.path.abspath("./temp_dir/redact"):
                if os.path.exists("./temp_dir/redact"): shutil.rmtree("./temp_dir/redact")
                shutil.copytree(folder, "./temp_dir/redact")
            if not os.path.exists("./temp_dir/raw"):
                shutil.copytree("./temp_dir/redact", "./temp_dir/raw")
            if os.path.exists("./temp_dir/face"): shutil.rmtree("./temp_dir/face")
            shutil.copytree("./temp_dir/redact", "./temp_dir/face")

            self.frame_num    = 1
            self.master_pos_s = 0.0
            self.scrubber.setRange(0, max(total_frames, 1))
            self.scrubber.setValue(0)
            self.lbl_time.setText(f"00:00:00 / {self.total_dur}")

            self._set_timer_interval(self.fps)
            self.log(f"Loaded {num_chunks} chunks from '{folder}'")
            self.log(f"  {frame_w}×{frame_h} @ {fps:.2f}fps | "
                     f"{num_chunks} chunks × {frames_per_chunk} frames | ~{self.total_dur}")
            self.log("Press Play to start.")
            self._switch_tab("LOG")

        # ------------------------------------------------------------------ #
        #  Playback
        # ------------------------------------------------------------------ #

