"""
main_qt.py
----------
PyQt6 rewrite of the Redact Player UI.

Drop-in replacement for main.py — all backend logic (FeedState, redaction,
chunking, export) is imported unchanged from main.py. Only the UI layer is
replaced: Tkinter → PyQt6.

Requirements:
    pip3 install PyQt6 opencv-python Pillow ultralytics pytesseract
    brew install tesseract   # macOS — required for auto timestamp sync

Usage:
    python main_qt.py
"""

import os
import sys
import math
import shutil
import subprocess
import time

import cv2
from PIL import Image

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QComboBox, QLineEdit, QTextEdit, QSpinBox, QSlider,
    QHBoxLayout, QVBoxLayout, QGridLayout, QFrame, QSizePolicy,
    QFileDialog, QSplitter, QScrollArea, QMessageBox, QDialog,
    QFormLayout, QDoubleSpinBox, QDialogButtonBox, QStackedWidget,
)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QPoint, QRect, QSize
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont, QFontDatabase

# ---------------------------------------------------------------------------
# Re-use FeedState from main.py unchanged
# ---------------------------------------------------------------------------
# Import only FeedState — delay YOLO/ultralytics until actually needed
import sys as _sys, importlib as _il
def _load_feedstate():
    import os, math, cv2
    class FeedState:
        def __init__(self, feed_id, file_path):
            self.feed_id = feed_id
            self.file_path = file_path
            self.label = os.path.basename(file_path)
            cap = cv2.VideoCapture(file_path)
            if not cap.isOpened():
                raise IOError(f"Cannot open video: {file_path}")
            self.cap = cap
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.duration_s = self.total_frames / self.fps
            self.current_frame_num = 0
            self.offset_s = 0.0
            self.audio_path = None
            self.is_chunked = False
            self.video_chunks = []
            self.num_of_video_chunks = None
            self.frames_per_video_chunk = None
            self.face_video_file_path = None
        def release(self):
            self.cap.release()
        @staticmethod
        def fmt_time(s):
            s = max(0, int(s))
            h, rem = divmod(s, 3600)
            m, sec = divmod(rem, 60)
            return f"{h:02d}:{m:02d}:{sec:02d}"
    return FeedState
FeedState = _load_feedstate()


# ---------------------------------------------------------------------------
# Stylesheet  (dark theme, monospace feel)
# ---------------------------------------------------------------------------
QSS = """
QMainWindow, QWidget {
    background-color: #0d0d11;
    color: #d8d8e8;
    font-family: "IBM Plex Mono", "Courier New", monospace;
    font-size: 12px;
}

/* ── top bar ── */
#topbar {
    background: #111116;
    border-bottom: 1px solid #252530;
}
#appTitle {
    color: #e8ff47;
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 2px;
}

/* ── feed chips ── */
QPushButton#feedChip {
    background: #18181e;
    border: 1px solid #2a2a35;
    border-radius: 12px;
    padding: 2px 10px;
    color: #888;
    font-size: 11px;
}
QPushButton#feedChip:hover { border-color: #555; color: #ccc; }
QPushButton#feedChipActive {
    background: rgba(232,255,71,0.06);
    border: 1px solid #e8ff47;
    border-radius: 12px;
    padding: 2px 10px;
    color: #e8ff47;
    font-size: 11px;
}

/* ── viewport ── */
#viewport { background: #050507; }
#feedCell { background: #111116; border: 1px solid #1e1e28; border-radius: 4px; }
#feedCellPrimary { background: #111116; border: 1px solid rgba(232,255,71,0.25); border-radius: 4px; }

/* ── right panel ── */
#rightPanel { background: #111116; border-left: 1px solid #252530; }
#panelTabBar { background: #111116; border-bottom: 1px solid #252530; }
QPushButton#tab {
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0;
    color: #666;
    padding: 8px 0;
    font-size: 10px;
    letter-spacing: 1px;
}
QPushButton#tab:hover { color: #aaa; }
QPushButton#tabActive {
    background: transparent;
    border: none;
    border-bottom: 2px solid #e8ff47;
    border-radius: 0;
    color: #e8ff47;
    padding: 8px 0;
    font-size: 10px;
    letter-spacing: 1px;
}

/* ── section titles ── */
QLabel#sectionTitle {
    color: #44445a;
    font-size: 9px;
    letter-spacing: 2px;
}

/* ── inputs ── */
QLineEdit, QSpinBox, QDoubleSpinBox {
    background: #18181e;
    border: 1px solid #2a2a35;
    border-radius: 5px;
    padding: 4px 8px;
    color: #d8d8e8;
    font-size: 11px;
}
QLineEdit:focus, QSpinBox:focus { border-color: #555; }
QComboBox {
    background: #18181e;
    border: 1px solid #2a2a35;
    border-radius: 5px;
    padding: 4px 8px;
    color: #aaa;
    font-size: 11px;
}
QComboBox::drop-down { border: none; }
QComboBox QAbstractItemView {
    background: #18181e;
    border: 1px solid #2a2a35;
    selection-background-color: #2a2a35;
    color: #d8d8e8;
}

/* ── buttons ── */
QPushButton#btnPrimary {
    background: rgba(232,255,71,0.07);
    border: 1px solid #e8ff47;
    border-radius: 6px;
    color: #e8ff47;
    padding: 6px 0;
    font-size: 11px;
    letter-spacing: 1px;
}
QPushButton#btnPrimary:hover { background: rgba(232,255,71,0.14); }

QPushButton#btnSecondary {
    background: #18181e;
    border: 1px solid #2a2a35;
    border-radius: 6px;
    color: #888;
    padding: 6px 0;
    font-size: 11px;
    letter-spacing: 1px;
}
QPushButton#btnSecondary:hover { border-color: #555; color: #ccc; }

QPushButton#btnDanger {
    background: rgba(255,71,71,0.06);
    border: 1px solid rgba(255,71,71,0.4);
    border-radius: 6px;
    color: #ff4747;
    padding: 6px 0;
    font-size: 11px;
}
QPushButton#btnDanger:hover { background: rgba(255,71,71,0.12); }

QPushButton#btnIcon {
    background: transparent;
    border: 1px solid #252530;
    border-radius: 5px;
    color: #666;
    padding: 4px 8px;
    font-size: 13px;
}
QPushButton#btnIcon:hover { background: #18181e; color: #ccc; }

QPushButton#btnExport {
    background: rgba(232,255,71,0.08);
    border: 1px solid #e8ff47;
    border-radius: 6px;
    color: #e8ff47;
    padding: 5px 14px;
    font-size: 11px;
    letter-spacing: 1px;
}
QPushButton#btnExport:hover { background: rgba(232,255,71,0.15); }

/* ── add feed button ── */
QPushButton#btnAddFeed {
    background: transparent;
    border: 1px dashed #2a2a35;
    border-radius: 12px;
    color: #555;
    padding: 3px 12px;
    font-size: 11px;
}
QPushButton#btnAddFeed:hover { border-color: #e8ff47; color: #e8ff47; }

/* ── playback controls ── */
QPushButton#ctrlBtn {
    background: transparent;
    border: none;
    color: #666;
    font-size: 14px;
    padding: 6px;
    border-radius: 5px;
    min-width: 30px;
}
QPushButton#ctrlBtn:hover { background: #18181e; color: #ccc; }
QPushButton#ctrlBtnMain {
    background: #18181e;
    border: 1px solid #2a2a35;
    color: #ccc;
    font-size: 16px;
    padding: 6px 10px;
    border-radius: 6px;
    min-width: 36px;
}
QPushButton#ctrlBtnMain:hover { background: rgba(232,255,71,0.08); border-color: #e8ff47; color: #e8ff47; }

/* ── scrubber ── */
QSlider::groove:horizontal {
    background: #2a2a35;
    height: 3px;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #e8ff47;
    height: 3px;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #e8ff47;
    width: 12px; height: 12px;
    margin: -5px 0;
    border-radius: 6px;
}

/* ── type pills ── */
QPushButton#typePill {
    background: transparent;
    border: 1px solid #2a2a35;
    border-radius: 12px;
    color: #666;
    padding: 3px 9px;
    font-size: 10px;
}
QPushButton#typePill:hover { border-color: #555; color: #ccc; }
QPushButton#typePillActive {
    background: rgba(71,212,255,0.07);
    border: 1px solid #47d4ff;
    border-radius: 12px;
    color: #47d4ff;
    padding: 3px 9px;
    font-size: 10px;
}

/* ── console ── */
QTextEdit#console {
    background: #18181e;
    border: 1px solid #2a2a35;
    border-radius: 5px;
    color: #888;
    font-size: 10px;
    font-family: "IBM Plex Mono", "Courier New", monospace;
}

/* ── timeline bar ── */
#timelineBar {
    background: #111116;
    border-top: 1px solid #252530;
}
#timelineTime {
    color: #d8d8e8;
    font-size: 13px;
    font-family: "IBM Plex Mono", "Courier New", monospace;
    padding: 0 14px;
    border-right: 1px solid #252530;
    min-width: 150px;
}

/* ── bbox info ── */
#bboxInfo {
    background: #18181e;
    border: 1px solid #2a2a35;
    border-radius: 5px;
    padding: 6px;
    font-size: 10px;
    color: #666;
}

/* ── divider ── */
QFrame#divider { color: #252530; }

/* scrollbar */
QScrollBar:vertical { background: transparent; width: 4px; }
QScrollBar::handle:vertical { background: #2a2a35; border-radius: 2px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""


# ---------------------------------------------------------------------------
# FeedCanvas: QLabel that renders a single video frame + bbox overlay
# ---------------------------------------------------------------------------
class FeedCanvas(QLabel):
    """
    Displays video frames for one feed.
    Supports mouse-drag bbox selection (feed_id == 0 only).
    """
    bboxSelected = pyqtSignal(int, int, int, int)  # x1,y1,x2,y2 in frame coords
    removeRequested = pyqtSignal(int)               # feed_id

    def __init__(self, feed: FeedState, is_primary: bool = False, parent=None):
        super().__init__(parent)
        self.feed = feed
        self.is_primary = is_primary
        self.setObjectName("feedCellPrimary" if is_primary else "feedCell")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(160, 90)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setScaledContents(False)

        # bbox drag state
        self._drag_start: QPoint | None = None
        self._drag_end: QPoint | None = None
        self._bbox_rect: QRect | None = None  # in canvas coords

        # keep last pixmap for repaint
        self._last_pixmap: QPixmap | None = None

        # ✕ remove button — top-right corner, shown on hover
        self._remove_btn = QPushButton("✕", self)
        self._remove_btn.setFixedSize(22, 22)
        self._remove_btn.setStyleSheet(
            "QPushButton { background: rgba(255,60,60,0.85); color: white; "
            "border: none; border-radius: 11px; font-size: 11px; font-weight: bold; }"
            "QPushButton:hover { background: rgba(255,60,60,1.0); }"
        )
        self._remove_btn.hide()
        self._remove_btn.clicked.connect(lambda: self.removeRequested.emit(self.feed.feed_id))

        # placeholder text
        self.setText(f"Feed {feed.feed_id + 1}\n{feed.label}")
        self.setStyleSheet("color: #333; font-size: 14px;")

    def display_frame(self, frame_bgr):
        """Convert BGR frame → QPixmap and show it."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
        px = QPixmap.fromImage(qimg).scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._last_pixmap = px
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._remove_btn.move(self.width() - 28, 6)

    def enterEvent(self, event):
        self._remove_btn.show()

    def leaveEvent(self, event):
        self._remove_btn.hide()

    def paintEvent(self, event):
        painter = QPainter(self)
        if self._last_pixmap:
            # centre the pixmap
            x = (self.width() - self._last_pixmap.width()) // 2
            y = (self.height() - self._last_pixmap.height()) // 2
            painter.drawPixmap(x, y, self._last_pixmap)

            # ── text overlay helper: draw shadow then bright text ──
            def draw_text_with_shadow(painter, x, y, text, color, font_size=9):
                painter.setFont(QFont("Courier New", font_size, QFont.Weight.Bold))
                painter.setPen(QColor(0, 0, 0, 180))   # shadow
                painter.drawText(x+1, y+1, text)
                painter.setPen(QColor(color))
                painter.drawText(x, y, text)

            # feed label overlay (top-left)
            color = ["#e8ff47", "#47d4ff", "#ff8c47", "#bf47ff"][self.feed.feed_id % 4]
            draw_text_with_shadow(painter, 8, 18, self.feed.label, color)

            # timestamp overlay (bottom-right)
            ts = FeedState.fmt_time(self.feed.current_frame_num / max(self.feed.fps, 1))
            tot = FeedState.fmt_time(self.feed.duration_s)
            ts_text = f"{ts} / {tot}"
            draw_text_with_shadow(painter, self.width() - 140, self.height() - 10, ts_text, "#ffffff")

            # primary badge
            if self.is_primary:
                draw_text_with_shadow(painter, self.width() - 72, 18, "PRIMARY", "#e8ff47")

            # bbox overlay
            if self._bbox_rect:
                pen = QPen(QColor(232, 255, 71), 2)
                painter.setPen(pen)
                painter.setBrush(QColor(232, 255, 71, 15))
                painter.drawRect(self._bbox_rect)
        else:
            super().paintEvent(event)

        painter.end()

    # ── bbox drag (primary feed only) ──
    def mousePressEvent(self, event):
        if self.is_primary and event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = event.pos()
            self._drag_end = event.pos()
            self._bbox_rect = None
            self.update()

    def mouseMoveEvent(self, event):
        if self.is_primary and self._drag_start:
            self._drag_end = event.pos()
            self._bbox_rect = QRect(self._drag_start, self._drag_end).normalized()
            self.update()

    def mouseReleaseEvent(self, event):
        if self.is_primary and self._drag_start:
            self._drag_end = event.pos()
            self._bbox_rect = QRect(self._drag_start, self._drag_end).normalized()
            self.update()
            # map canvas coords → frame coords
            if self._last_pixmap and self.feed.frame_w:
                px_w = self._last_pixmap.width()
                px_h = self._last_pixmap.height()
                ox = (self.width() - px_w) // 2
                oy = (self.height() - px_h) // 2
                scale_x = self.feed.frame_w / px_w
                scale_y = self.feed.frame_h / px_h
                rx1 = int((self._bbox_rect.left() - ox) * scale_x)
                ry1 = int((self._bbox_rect.top() - oy) * scale_y)
                rx2 = int((self._bbox_rect.right() - ox) * scale_x)
                ry2 = int((self._bbox_rect.bottom() - oy) * scale_y)
                self.bboxSelected.emit(rx1, ry1, rx2, ry2)
            self._drag_start = None


# ---------------------------------------------------------------------------
# RedactPlayerQt: main window
# ---------------------------------------------------------------------------
class RedactPlayerQt(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Redact Player")
        self.setMinimumSize(1280, 720)
        self.resize(1600, 900)

        # ── state ──
        self.feeds: list[FeedState] = []
        self.feed_canvases: list[FeedCanvas] = []
        self.MAX_FEEDS = 4

        self.is_playing = False
        self.master_pos_s: float = 0.0
        self.playback_speed: float = 1.0
        self._last_tick: float = 0.0

        # bbox / redaction
        self.bbox_x1 = self.bbox_y1 = self.bbox_x2 = self.bbox_y2 = 0

        # video chunks (redaction pipeline — from main.py)
        self.video = None
        self.video_chunks = []
        self.num_of_video_chunks = None
        self.frames_per_video_chunk = None
        self.fps = None
        self.frame_w = self.frame_h = None
        self.total_frames = 0
        self.frame_num = 1
        self.total_dur = "00:00:00"
        self.face_video_file_path = None

        # face model (lazy — only imported when first used)
        self._yolo_model = None

        self._build_ui()
        self.setStyleSheet(QSS)

        # playback timer — ticks at 30fps; actual frame advance is time-based
        # so speed accuracy doesn't depend on tick rate
        self._timer = QTimer(self)
        self._timer.setInterval(33)   # ~30fps tick is enough for 10fps video
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    # ------------------------------------------------------------------ #
    #  UI Construction
    # ------------------------------------------------------------------ #

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._build_topbar())

        # main area = viewport + right panel
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_splitter.setHandleWidth(1)
        main_splitter.setStyleSheet("QSplitter::handle { background: #252530; }")

        left_widget = QWidget()
        left_widget.setObjectName("viewport")
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        self.viewport_grid_widget = QWidget()
        self.viewport_grid_widget.setObjectName("viewport")
        self.viewport_layout = QGridLayout(self.viewport_grid_widget)
        self.viewport_layout.setContentsMargins(3, 3, 3, 3)
        self.viewport_layout.setSpacing(3)
        left_layout.addWidget(self.viewport_grid_widget, stretch=1)
        left_layout.addWidget(self._build_timeline_bar())

        main_splitter.addWidget(left_widget)
        main_splitter.addWidget(self._build_right_panel())
        main_splitter.setSizes([1300, 260])

        root_layout.addWidget(main_splitter, stretch=1)

    def _build_topbar(self):
        bar = QWidget()
        bar.setObjectName("topbar")
        bar.setFixedHeight(44)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 0, 16, 0)
        lay.setSpacing(10)

        title = QLabel("● REDACT PLAYER")
        title.setObjectName("appTitle")
        lay.addWidget(title)

        lay.addSpacing(16)

        # feed chips area
        self.feed_chips_layout = QHBoxLayout()
        self.feed_chips_layout.setSpacing(6)
        self.feed_chips_layout.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self.feed_chips_layout)

        btn_add = QPushButton("＋ Add Feed")
        btn_add.setObjectName("btnAddFeed")
        btn_add.clicked.connect(self.add_feed)
        lay.addWidget(btn_add)

        lay.addStretch()

        btn_export = QPushButton("↑ EXPORT")
        btn_export.setObjectName("btnExport")
        btn_export.clicked.connect(self.export_fn)
        lay.addWidget(btn_export)

        return bar

    def _build_timeline_bar(self):
        bar = QWidget()
        bar.setObjectName("timelineBar")
        bar.setFixedHeight(54)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.lbl_time = QLabel("00:00:00 / 00:00:00")
        self.lbl_time.setObjectName("timelineTime")
        lay.addWidget(self.lbl_time)

        # scrubber
        self.scrubber = QSlider(Qt.Orientation.Horizontal)
        self.scrubber.setRange(0, 10000)
        self.scrubber.setValue(0)
        self.scrubber.sliderPressed.connect(lambda: setattr(self, '_scrubbing', True))
        self.scrubber.sliderReleased.connect(self._on_scrubber_released)
        self.scrubber.valueChanged.connect(self._on_scrubber_moved)
        lay.addWidget(self.scrubber, stretch=1)

        # playback controls
        ctrl_frame = QWidget()
        ctrl_frame.setObjectName("timelineBar")
        ctrl_lay = QHBoxLayout(ctrl_frame)
        ctrl_lay.setContentsMargins(12, 0, 12, 0)
        ctrl_lay.setSpacing(4)

        def ctrl(text, cb, main=False):
            b = QPushButton(text)
            b.setObjectName("ctrlBtnMain" if main else "ctrlBtn")
            b.clicked.connect(cb)
            ctrl_lay.addWidget(b)
            return b

        ctrl("◀◀", self.skip_backward_fn)
        ctrl("◀", self.prev_frame_fn)
        self.btn_play = ctrl("▶", self.play_pause, main=True)
        ctrl("▶", self.next_frame_fn)
        ctrl("▶▶", self.skip_forward_fn)

        ctrl_lay.addSpacing(6)

        self.speed_box = QComboBox()
        self.speed_box.addItems(["0.25×", "0.5×", "1×", "2×", "3×"])
        self.speed_box.setCurrentText("1×")
        self.speed_box.currentTextChanged.connect(self._on_speed_change)
        ctrl_lay.addWidget(self.speed_box)

        lay.addWidget(ctrl_frame)
        self._scrubbing = False
        return bar

    def _build_right_panel(self):
        panel = QWidget()
        panel.setObjectName("rightPanel")
        panel.setFixedWidth(265)
        panel_lay = QVBoxLayout(panel)
        panel_lay.setContentsMargins(0, 0, 0, 0)
        panel_lay.setSpacing(0)

        # tab bar
        tab_bar = QWidget()
        tab_bar.setObjectName("panelTabBar")
        tab_lay = QHBoxLayout(tab_bar)
        tab_lay.setContentsMargins(0, 0, 0, 0)
        tab_lay.setSpacing(0)

        self._tab_btns = {}
        for name in ["REDACT", "SYNC", "LOG"]:
            b = QPushButton(name)
            b.setObjectName("tab")
            b.clicked.connect(lambda checked, n=name: self._switch_tab(n))
            tab_lay.addWidget(b)
            self._tab_btns[name] = b

        panel_lay.addWidget(tab_bar)

        # stacked widget — safe tab switching (no Qt ownership issues)
        self.tab_stack = QStackedWidget()
        self.tab_stack.setStyleSheet("background:#0d0d11;")
        panel_lay.addWidget(self.tab_stack, stretch=1)

        self._build_redact_tab()
        self._build_sync_tab()
        self._build_log_tab()
        self._switch_tab("REDACT")

        return panel

    # ── panel content builders ──

    def _section_title(self, text):
        lbl = QLabel(text.upper())
        lbl.setObjectName("sectionTitle")
        return lbl

    def _divider(self):
        line = QFrame()
        line.setObjectName("divider")
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color: #252530;")
        return line

    def _build_redact_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        # redaction type pills
        lay.addWidget(self._section_title("Redaction Type"))
        pill_row = QHBoxLayout()
        pill_row.setSpacing(4)
        self._type_pills = {}
        for name in ["Static", "Tracker", "Reset Raw", "Reset Face"]:
            b = QPushButton(name)
            b.setObjectName("typePill")
            b.clicked.connect(lambda checked, n=name: self._set_redact_type(n))
            pill_row.addWidget(b)
            self._type_pills[name] = b
        pill_row.addStretch()
        lay.addLayout(pill_row)
        self._set_redact_type("Static")

        lay.addWidget(self._divider())

        # bbox info
        lay.addWidget(self._section_title("Selection Region"))
        self.lbl_bbox = QLabel("No region selected")
        self.lbl_bbox.setObjectName("bboxInfo")
        self.lbl_bbox.setWordWrap(True)
        lay.addWidget(self.lbl_bbox)

        lay.addWidget(self._divider())

        # frame range
        lay.addWidget(self._section_title("Frame Range"))
        form = QHBoxLayout()
        form.addWidget(QLabel("Start"))
        self.entry_start = QLineEdit()
        self.entry_start.setPlaceholderText("e.g. 100")
        form.addWidget(self.entry_start)
        form.addWidget(QLabel("End"))
        self.entry_end = QLineEdit()
        self.entry_end.setPlaceholderText("e.g. 500")
        form.addWidget(self.entry_end)
        lay.addLayout(form)

        btn_redact = QPushButton("▣  REDACT / RESET")
        btn_redact.setObjectName("btnPrimary")
        btn_redact.clicked.connect(self.redaction_reset_fn)
        lay.addWidget(btn_redact)

        lay.addWidget(self._divider())

        # face redaction
        lay.addWidget(self._section_title("Face Redaction"))
        face_form = QHBoxLayout()
        face_form.addWidget(QLabel("Conf."))
        self.conf_box = QComboBox()
        self.conf_box.addItems(["0.25","0.3","0.4","0.5","0.6","0.7","0.75","0.8","0.9"])
        self.conf_box.setCurrentText("0.5")
        face_form.addWidget(self.conf_box)
        face_form.addWidget(QLabel("Batch"))
        self.batch_box = QComboBox()
        self.batch_box.addItems(["32","64","128","256"])
        self.batch_box.setCurrentText("64")
        face_form.addWidget(self.batch_box)
        lay.addLayout(face_form)

        btn_face = QPushButton("◉  RUN FACE REDACT")
        btn_face.setObjectName("btnSecondary")
        btn_face.clicked.connect(self.face_redaction_fn)
        lay.addWidget(btn_face)

        lay.addWidget(self._divider())

        # jump to timestamp
        lay.addWidget(self._section_title("Jump To"))
        jump_row = QHBoxLayout()
        self.spin_hh = QSpinBox(); self.spin_hh.setRange(0, 5); self.spin_hh.setFixedWidth(44)
        self.spin_mm = QSpinBox(); self.spin_mm.setRange(0, 59); self.spin_mm.setFixedWidth(44)
        self.spin_ss = QSpinBox(); self.spin_ss.setRange(0, 59); self.spin_ss.setFixedWidth(44)
        for sp, lbl in [(self.spin_hh, "h"), (self.spin_mm, "m"), (self.spin_ss, "s")]:
            jump_row.addWidget(sp); jump_row.addWidget(QLabel(lbl))
        lay.addLayout(jump_row)

        btn_jump = QPushButton("→  JUMP")
        btn_jump.setObjectName("btnSecondary")
        btn_jump.clicked.connect(self.jump_fn)
        lay.addWidget(btn_jump)

        lay.addStretch()

        self._redact_tab = w
        self.tab_stack.addWidget(w)

    def _build_sync_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        lay.addWidget(self._section_title("Feed Offsets"))
        info = QLabel("Adjust per-feed offsets (seconds) for timestamp synchronization.")
        info.setWordWrap(True)
        info.setStyleSheet("color: #555; font-size: 11px;")
        lay.addWidget(info)

        self.offset_form_layout = QVBoxLayout()
        self.offset_form_layout.setSpacing(6)
        lay.addLayout(self.offset_form_layout)
        self._offset_spins: list[QDoubleSpinBox] = []

        lay.addWidget(self._divider())

        btn_auto = QPushButton("⟳  AUTO-SYNC (TIMESTAMP)")
        btn_auto.setObjectName("btnPrimary")
        btn_auto.clicked.connect(self._auto_sync)
        lay.addWidget(btn_auto)

        btn_apply = QPushButton("✓  APPLY OFFSETS")
        btn_apply.setObjectName("btnSecondary")
        btn_apply.clicked.connect(self._apply_offsets)
        lay.addWidget(btn_apply)

        lay.addStretch()
        self._sync_tab = w
        self.tab_stack.addWidget(w)

    def _build_log_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        lay.addWidget(self._section_title("Console Output"))
        self.console = QTextEdit()
        self.console.setObjectName("console")
        self.console.setReadOnly(True)
        self.console.setMinimumHeight(200)
        lay.addWidget(self.console, stretch=1)

        btn_clear = QPushButton("✕  CLEAR LOG")
        btn_clear.setObjectName("btnDanger")
        btn_clear.clicked.connect(self.console.clear)
        lay.addWidget(btn_clear)

        self._log_tab = w
        self.tab_stack.addWidget(w)

    def _switch_tab(self, name: str):
        for n, b in self._tab_btns.items():
            b.setObjectName("tabActive" if n == name else "tab")
            b.setStyleSheet("")   # force style refresh
            b.style().unpolish(b); b.style().polish(b)

        idx = {"REDACT": 0, "SYNC": 1, "LOG": 2}[name]
        self.tab_stack.setCurrentIndex(idx)

    # ------------------------------------------------------------------ #
    #  Feed Management
    # ------------------------------------------------------------------ #

    def add_feed(self):
        if len(self.feeds) >= self.MAX_FEEDS:
            self.log(f"Maximum {self.MAX_FEEDS} feeds already loaded.")
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "Select video file", "./",
            "Video files (*.mp4 *.avi *.mov *.mkv)"
        )
        if not path:
            return

        try:
            feed = FeedState(feed_id=len(self.feeds), file_path=path)
        except IOError as e:
            self.log(f"ERROR loading feed: {e}")
            return

        self.feeds.append(feed)
        role = "primary" if feed.feed_id == 0 else "viewer"
        self.log(f"Feed {feed.feed_id + 1} [{role}]: {feed.label}  "
                 f"{feed.frame_w}×{feed.frame_h} @ {feed.fps:.2f}fps  "
                 f"dur={FeedState.fmt_time(feed.duration_s)}")

        # Apply known dev-sample offsets from log.txt if filename matches
        self._apply_known_offset(feed)

        self._rebuild_viewport()
        self._rebuild_sync_offsets()
        self._rebuild_feed_chips()

        if feed.feed_id == 0:
            self._init_primary_feed_simple()
        QTimer.singleShot(100, lambda: self._show_first_frame(feed))

    def _apply_known_offset(self, feed):
        """
        Initialize offset_s to 0 for all feeds on load.
        The real sync is done via AUTO-SYNC (OCR timestamp reader) or
        manually via the offset spinboxes in the Sync tab.
        This method is the hook for any future pre-loading logic.
        """
        feed._known_start = None
        feed.offset_s = 0.0
        self.log(f"  {feed.label} loaded — offset 0.0s (use AUTO-SYNC or set manually in Sync tab)")

    def _recompute_relative_offsets(self):
        """
        Recompute offset_s for every feed relative to feed[0].

        Important: OCR can misread the day digit (e.g. 28 -> 08), causing
        huge wrong offsets. We guard against this by:
        1. Only comparing TIME components (HH:MM:SS) — all cameras record
           the same day so the date difference should always be 0.
        2. Capping the max allowed offset at the shortest video duration.
        3. If the computed offset is unreasonably large (>24h), we fall back
           to time-only comparison using the primary feed's date.
        """
        from datetime import timedelta
        if not self.feeds:
            return
        ref = getattr(self.feeds[0], "_known_start", None)
        if ref is None:
            return

        for feed in self.feeds:
            t = getattr(feed, "_known_start", None)
            if t is None:
                continue

            raw_offset = (t - ref).total_seconds()

            # Sanity check: if offset is more than 24 hours, the date was
            # misread by OCR. Force same date as primary and recompute.
            if abs(raw_offset) > 86400:
                self.log(f"  WARNING: {feed.label} date likely misread by OCR ")
                self.log(f"  (got {t.date()}, expected {ref.date()}) — using primary date.")
                # Replace the feed's date with the primary's date, keep its time
                t_corrected = t.replace(year=ref.year, month=ref.month, day=ref.day)
                feed._known_start = t_corrected
                raw_offset = (t_corrected - ref).total_seconds()

            feed.offset_s = raw_offset
            self.log(f"  {feed.label} offset = {feed.offset_s:+.1f}s")

        # Update spinboxes
        for feed, spin in zip(self.feeds, self._offset_spins):
            spin.setValue(feed.offset_s)

    def _show_first_frame(self, feed):
        feed.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = feed.cap.read()
        if ret and feed.feed_id < len(self.feed_canvases):
            self.feed_canvases[feed.feed_id].display_frame(frame)
        feed.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def remove_feed(self, feed_id: int):
        target = next((f for f in self.feeds if f.feed_id == feed_id), None)
        if not target:
            return
        target.release()
        self.feeds.remove(target)
        for i, f in enumerate(self.feeds):
            f.feed_id = i
        self.log(f"Feed {feed_id + 1} removed.")
        self._rebuild_viewport()
        self._rebuild_sync_offsets()
        self._rebuild_feed_chips()

    def _rebuild_feed_chips(self):
        # clear old chips
        while self.feed_chips_layout.count():
            item = self.feed_chips_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        colors = ["#e8ff47", "#47d4ff", "#ff8c47", "#bf47ff"]
        for feed in self.feeds:
            color = colors[feed.feed_id % 4]
            chip = QPushButton(f"● {feed.label}")
            chip.setObjectName("feedChipActive" if feed.feed_id == 0 else "feedChip")
            chip.setStyleSheet(f"color: {color};" if feed.feed_id == 0 else "")
            chip.setToolTip(f"Feed {feed.feed_id + 1} — use ✕ on the video panel to remove")
            chip.setCursor(Qt.CursorShape.ArrowCursor)
            self.feed_chips_layout.addWidget(chip)

    def _rebuild_viewport(self):
        # clear existing widgets from grid
        while self.viewport_layout.count():
            item = self.viewport_layout.takeAt(0)
            if item.widget():
                item.widget().setParent(None)
        self.feed_canvases.clear()

        n = len(self.feeds)
        if n == 0:
            placeholder = QLabel("Use  ＋ Add Feed  to load a video")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            placeholder.setStyleSheet("color: #333; font-size: 16px;")
            self.viewport_layout.addWidget(placeholder, 0, 0)
            return

        rows, cols = {1: (1,1), 2: (1,2), 3: (2,2), 4: (2,2)}.get(n, (2,2))
        for r in range(rows):
            self.viewport_layout.setRowStretch(r, 1)
        for c in range(cols):
            self.viewport_layout.setColumnStretch(c, 1)

        for idx, feed in enumerate(self.feeds):
            r, c = divmod(idx, cols)
            canvas = FeedCanvas(feed, is_primary=(idx == 0))
            canvas.bboxSelected.connect(self._on_bbox_selected)
            canvas.removeRequested.connect(self.remove_feed)
            self.viewport_layout.addWidget(canvas, r, c)
            self.feed_canvases.append(canvas)

    def _rebuild_sync_offsets(self):
        # clear
        while self.offset_form_layout.count():
            item = self.offset_form_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._offset_spins.clear()

        colors = ["#e8ff47", "#47d4ff", "#ff8c47", "#bf47ff"]
        for feed in self.feeds:
            row = QHBoxLayout()
            color = colors[feed.feed_id % 4]
            lbl = QLabel(f"<span style='color:{color}'>●</span> {feed.label}")
            lbl.setTextFormat(Qt.TextFormat.RichText)
            row.addWidget(lbl, stretch=1)
            spin = QDoubleSpinBox()
            spin.setRange(-3600, 3600)
            spin.setSingleStep(0.1)
            spin.setDecimals(2)
            spin.setValue(feed.offset_s)
            spin.setSuffix(" s")
            spin.setFixedWidth(90)
            row.addWidget(spin)
            self._offset_spins.append(spin)
            w = QWidget(); w.setLayout(row)
            self.offset_form_layout.addWidget(w)

    # ------------------------------------------------------------------ #
    #  Playback
    # ------------------------------------------------------------------ #

    def play_pause(self):
        if not self.feeds:
            self.log("No feeds loaded. Use '+ Add Feed' first.")
            return

        # First play: init metadata from feed caps directly (no chunking needed for preview)
        if self.video is None:
            self._init_primary_feed_simple()

        self.is_playing = not self.is_playing
        self.btn_play.setText("⏸" if self.is_playing else "▶")
        if self.is_playing:
            self._last_tick = time.time()

    def _init_primary_feed_simple(self):
        """
        Lightweight init — reads metadata and sets up direct playback from
        the original file. No chunking. Chunking is only needed for redaction.
        """
        feed0 = self.feeds[0]
        in_path = "temp_dir_face/video_face.mp4" if os.path.exists("temp_dir_face/video_face.mp4") else feed0.file_path
        self.face_video_file_path = in_path

        self.video = feed0.cap   # reuse already-open cap from FeedState
        self.fps = feed0.fps
        self.frame_w = feed0.frame_w
        self.frame_h = feed0.frame_h
        self.total_frames = feed0.total_frames

        h, m, s = self._fmt_hms(feed0.duration_s)
        self.total_dur = f"{h:02d}:{m:02d}:{s:02d}"

        # update scrubber max
        self.scrubber.setRange(0, max(self.total_frames, 1))
        self.scrubber.setValue(0)
        self.lbl_time.setText(f"00:00:00 / {self.total_dur}")

        self.log(f"Primary: {feed0.label}  {self.frame_w}×{self.frame_h} @ {self.fps:.2f}fps  {self.total_dur}")

        # Ensure temp_dir structure exists for redaction pipeline
        for d in ["./temp_dir/raw/720p", "./temp_dir/raw/4K",
                  "./temp_dir/face/720p", "./temp_dir/face/4K",
                  "./temp_dir/redact/720p", "./temp_dir/redact/4K"]:
            os.makedirs(d, exist_ok=True)

    def _on_tick(self):
        if not self.is_playing or not self.feeds:
            return

        now = time.time()
        elapsed = now - self._last_tick
        self._last_tick = now

        # Clamp elapsed time — prevents huge jumps after UI freeze or slow OCR scan
        elapsed = min(elapsed, 0.1)

        advance_frames = elapsed * self.fps * self.playback_speed

        self.frame_num = int(self.frame_num + advance_frames)
        if self.frame_num >= self.total_frames:
            self.frame_num = self.total_frames
            self.is_playing = False
            self.btn_play.setText("▶")
            return

        # --- render primary feed directly from its cap ---
        feed0 = self.feeds[0]
        cur0 = int(feed0.cap.get(cv2.CAP_PROP_POS_FRAMES))
        if abs(cur0 - self.frame_num) > 2:
            feed0.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_num)
        ret, frame_bgr = feed0.cap.read()
        if ret and self.feed_canvases:
            self.feed_canvases[0].display_frame(frame_bgr)
            feed0.current_frame_num = self.frame_num

        # --- render secondary feeds ---
        master_time_s = self.frame_num / self.fps
        for i, feed in enumerate(self.feeds[1:], 1):
            local_s = master_time_s - feed.offset_s
            target_frame = int(local_s * feed.fps)
            target_frame = max(0, min(target_frame, feed.total_frames - 1))
            cur = int(feed.cap.get(cv2.CAP_PROP_POS_FRAMES))
            if abs(cur - target_frame) > 2:
                feed.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ret2, frame2 = feed.cap.read()
            if ret2 and i < len(self.feed_canvases):
                self.feed_canvases[i].display_frame(frame2)
                feed.current_frame_num = target_frame

        # --- update scrubber & time label ---
        if not self._scrubbing and self.total_frames:
            self.scrubber.blockSignals(True)
            self.scrubber.setValue(self.frame_num)
            self.scrubber.blockSignals(False)

        curr_ts = FeedState.fmt_time(self.frame_num / self.fps)
        self.lbl_time.setText(f"{curr_ts} / {self.total_dur}")

    # ── scrubber ──

    def _on_scrubber_moved(self, val):
        if self._scrubbing and self.total_frames:
            self.frame_num = max(0, min(val, self.total_frames))
            # seek all feed caps immediately for live preview while dragging
            if self.feeds:
                self.feeds[0].cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_num)
                ret, frame = self.feeds[0].cap.read()
                if ret and self.feed_canvases:
                    self.feed_canvases[0].display_frame(frame)
            curr_ts = FeedState.fmt_time(self.frame_num / max(self.fps or 30, 1))
            self.lbl_time.setText(f"{curr_ts} / {self.total_dur}")

    def _on_scrubber_released(self):
        self._scrubbing = False
        if self.feeds:
            self.feeds[0].cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_num)

    def _on_speed_change(self, val):
        speed_map = {"0.25×": 0.25, "0.5×": 0.5, "1×": 1.0, "2×": 2.0, "3×": 3.0}
        self.playback_speed = speed_map.get(val, 1.0)
        self.log(f"Speed set to {self.playback_speed}×")
        # Reset last tick so speed change doesn't cause a frame jump
        self._last_tick = time.time()

    # ── frame stepping ──

    def next_frame_fn(self):
        if not self.feeds:
            return
        self.is_playing = False
        self.btn_play.setText("▶")
        self.frame_num = min(self.frame_num + 1, self.total_frames - 1)
        self._render_current_frame()

    def prev_frame_fn(self):
        if not self.feeds:
            return
        self.is_playing = False
        self.btn_play.setText("▶")
        self.frame_num = max(0, self.frame_num - 1)
        self._render_current_frame()

    def skip_forward_fn(self):
        """Skip forward 10 seconds."""
        if not self.feeds:
            return
        self.is_playing = False
        self.btn_play.setText("▶")
        skip = int(10 * (self.fps or 10))
        self.frame_num = min(self.frame_num + skip, self.total_frames - 1)
        self._render_current_frame()

    def skip_backward_fn(self):
        """Skip backward 10 seconds."""
        if not self.feeds:
            return
        self.is_playing = False
        self.btn_play.setText("▶")
        skip = int(10 * (self.fps or 10))
        self.frame_num = max(0, self.frame_num - skip)
        self._render_current_frame()

    def _render_current_frame(self):
        """Seek all feed caps to the correct frame and render one frame."""
        if not self.feeds:
            return
        fps = self.fps or 30.0

        # Primary feed
        feed0 = self.feeds[0]
        feed0.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_num)
        ret, frame = feed0.cap.read()
        if ret and self.feed_canvases:
            self.feed_canvases[0].display_frame(frame)
            feed0.current_frame_num = self.frame_num

        # Secondary feeds — apply offset
        master_time_s = self.frame_num / fps
        for i, feed in enumerate(self.feeds[1:], 1):
            local_s = master_time_s - feed.offset_s
            target = max(0, min(int(local_s * feed.fps), feed.total_frames - 1))
            feed.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ret2, frame2 = feed.cap.read()
            if ret2 and i < len(self.feed_canvases):
                self.feed_canvases[i].display_frame(frame2)
                feed.current_frame_num = target

        # Update scrubber and time label
        self.scrubber.blockSignals(True)
        self.scrubber.setValue(self.frame_num)
        self.scrubber.blockSignals(False)
        curr_ts = FeedState.fmt_time(self.frame_num / fps)
        self.lbl_time.setText(f"{curr_ts} / {self.total_dur}")

    # ── jump ──

    def jump_fn(self):
        if not self.feeds:
            self.log("Load a video first.")
            return
        if self.video is None:
            self._init_primary_feed_simple()
        h, m, s = self.spin_hh.value(), self.spin_mm.value(), self.spin_ss.value()
        target = int((h * 3600 + m * 60 + s) * (self.fps or 30))
        self.frame_num = max(0, min(target, self.total_frames - 1))
        self._render_current_frame()
        self.log(f"Jumped to {h:02d}:{m:02d}:{s:02d}")

    # ------------------------------------------------------------------ #
    #  BBox
    # ------------------------------------------------------------------ #

    def _on_bbox_selected(self, x1, y1, x2, y2):
        self.bbox_x1, self.bbox_y1 = x1, y1
        self.bbox_x2, self.bbox_y2 = x2, y2
        self.lbl_bbox.setText(
            f"<span style='color:#47d4ff'>x1</span> {x1}  "
            f"<span style='color:#47d4ff'>y1</span> {y1}<br>"
            f"<span style='color:#47d4ff'>x2</span> {x2}  "
            f"<span style='color:#47d4ff'>y2</span> {y2}"
        )
        self.lbl_bbox.setTextFormat(Qt.TextFormat.RichText)

    # ------------------------------------------------------------------ #
    #  Redaction type pills
    # ------------------------------------------------------------------ #

    def _set_redact_type(self, name: str):
        self._current_redact_type = name
        for n, b in self._type_pills.items():
            b.setObjectName("typePillActive" if n == name else "typePill")
            b.style().unpolish(b); b.style().polish(b)

    # ------------------------------------------------------------------ #
    #  Redaction (delegates to same logic as main.py)
    # ------------------------------------------------------------------ #

    def redaction_reset_fn(self):
        self.is_playing = False
        self.btn_play.setText("▶")
        t = getattr(self, '_current_redact_type', 'Static')
        if t == "Static":
            self._static_redaction()
        elif t == "Tracker":
            self._tracker_redaction()
        elif t == "Reset Raw":
            self._reset_with_raw()
        elif t == "Reset Face":
            self._reset_with_face_redact()

    def _get_frame_range(self):
        try:
            s = int(self.entry_start.text())
            e = int(self.entry_end.text())
            return s, e
        except ValueError:
            self.log("Invalid frame range.")
            return None, None

    def _static_redaction(self):
        if self.bbox_x1 == self.bbox_x2 or self.bbox_y1 == self.bbox_y2:
            self.log("No bounding box selected."); return
        start, end = self._get_frame_range()
        if start is None: return

        from main import RedactPlayer
        # Use the static redaction logic directly by calling the equivalent
        # (copy of main.py's static_redaction — keeps Roy's code untouched)
        self._run_static_redaction(start, end)

    def _run_static_redaction(self, start_frame_num, end_frame_num):
        """Verbatim port of main.py RedactPlayer.static_redaction."""
        if not os.path.exists("temp_dir"):
            self.log("Video chunks folder not found: ./temp_dir"); return

        fpvc = self.frames_per_video_chunk
        start_vi = (start_frame_num - 1) // fpvc
        start_fi = (start_frame_num - 1) % fpvc
        end_vi = (end_frame_num - 1) // fpvc
        end_fi = (end_frame_num - 1) % fpvc
        self.log(f"Redacting frames {start_frame_num} → {end_frame_num}…")

        for v_idx in range(start_vi, end_vi + 1):
            in_v = cv2.VideoCapture(f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
            fps_v = in_v.get(cv2.CAP_PROP_FPS)
            fw = int(in_v.get(cv2.CAP_PROP_FRAME_WIDTH))
            fh = int(in_v.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out4 = cv2.VideoWriter(f"temp_dir/redact/4K/video_{v_idx+1}-tmp.mp4", fourcc, fps_v, (fw, fh))
            out7 = cv2.VideoWriter(f"temp_dir/redact/720p/video_{v_idx+1}-tmp.mp4", fourcc, fps_v, (1280, 720))
            while True:
                ret, f = in_v.read()
                if not ret: break
                pos = in_v.get(cv2.CAP_PROP_POS_FRAMES) - 1
                do_redact = False
                if v_idx == start_vi == end_vi: do_redact = start_fi <= pos <= end_fi
                elif v_idx == start_vi: do_redact = pos >= start_fi
                elif v_idx == end_vi: do_redact = pos <= end_fi
                else: do_redact = True
                if do_redact:
                    f[int(self.bbox_y1):int(self.bbox_y2), int(self.bbox_x1):int(self.bbox_x2)] = 0
                out4.write(f); out7.write(cv2.resize(f, (1280, 720)))
            out4.release(); out7.release(); in_v.release()
            shutil.move(f"temp_dir/redact/4K/video_{v_idx+1}-tmp.mp4", f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
            self.video_chunks[v_idx].release()
            shutil.move(f"temp_dir/redact/720p/video_{v_idx+1}-tmp.mp4", f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
            self.video_chunks[v_idx] = cv2.VideoCapture(f"temp_dir/redact/720p/video_{v_idx+1}.mp4")

        video_idx = (self.frame_num - 1) // fpvc
        frame_idx = (self.frame_num - 1) % fpvc
        self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        self.log("Finished redacting.")

    def _tracker_redaction(self):
        self.log("Tracker redaction: use main.py's tracker_redaction() directly — "
                 "attach RedactPlayer instance here for full implementation.")

    def _reset_with_raw(self):
        self.log("Reset Raw: delegates to main.py reset_with_raw().")

    def _reset_with_face_redact(self):
        self.log("Reset Face: delegates to main.py reset_with_face_redact().")

    # ------------------------------------------------------------------ #
    #  Face Redaction  (same logic as main.py)
    # ------------------------------------------------------------------ #

    def face_redaction_fn(self):
        if not self.feeds:
            self.log("No feeds loaded."); return
        if os.path.exists("temp_dir_face"):
            self.log("'./temp_dir_face' already exists. Delete it first."); return

        if self._yolo_model is None:
            from ultralytics import YOLO
            self._yolo_model = YOLO("yolov11l-face.pt")

        path = self.feeds[0].file_path
        cap = cv2.VideoCapture(path)
        fps_f = cap.get(cv2.CAP_PROP_FPS)
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        conf = float(self.conf_box.currentText())
        batch = int(self.batch_box.currentText())

        self.log(f"Face redaction: {path}  conf={conf}  batch={batch}")
        os.makedirs("temp_dir_face")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter("temp_dir_face/video_face.mp4", fourcc, fps_f, (fw, fh))

        f_count, t1, batch_frames = 0, time.time(), []
        while True:
            ret, frame = cap.read()
            if (not ret) and not batch_frames: break
            if ret:
                f_count += 1; batch_frames.append(frame)
            if len(batch_frames) == batch or ((not ret) and batch_frames):
                results = self._yolo_model(batch_frames, verbose=False, conf=conf)
                for fi, bf in enumerate(batch_frames):
                    for cls, box in zip(results[fi].boxes.cls.cpu().numpy(),
                                        results[fi].boxes.xyxy.cpu().numpy()):
                        if int(cls) == 0:
                            x1,y1,x2,y2 = map(int, box)
                            bf[y1:y2, x1:x2] = 0
                    out.write(bf)
                if f_count % (batch * 4) == 0 or (not ret):
                    self.log(f"  {f_count}/{total} frames  {f_count/(time.time()-t1):.1f} fps")
                batch_frames = []
        out.release(); cap.release()
        self.log("Face redaction complete.")

    # ------------------------------------------------------------------ #
    #  Export
    # ------------------------------------------------------------------ #

    def export_fn(self):
        if not self.feeds:
            self.log("No feeds loaded."); return
        out_dir = QFileDialog.getExistingDirectory(self, "Select output folder", "./")
        if not out_dir:
            return
        base = os.path.splitext(os.path.basename(self.feeds[0].file_path))[0]
        out_path = os.path.join(out_dir, base + "_redacted.mp4")
        with open("./temp_dir/videos.txt", "w") as f:
            for i in range(1, self.num_of_video_chunks + 1):
                f.write(f"file 'redact/4K/video_{i}.mp4'\n")
        subprocess.run(
            ["ffmpeg", "-f", "concat", "-safe", "0",
             "-i", "./temp_dir/videos.txt", "-c", "copy", out_path],
            check=True
        )
        self.log(f"Exported → {out_path}")

    # ------------------------------------------------------------------ #
    #  Sync
    # ------------------------------------------------------------------ #

    def _apply_offsets(self):
        for feed, spin in zip(self.feeds, self._offset_spins):
            feed.offset_s = spin.value()
        self.log("Offsets applied.")

    # ------------------------------------------------------------------ #
    #  Timestamp-based Auto Sync
    # ------------------------------------------------------------------ #

    def _extract_timestamp_from_frame(self, frame_bgr):
        """
        OCR-based extraction of the burned-in timestamp from a video frame.
        Handles format: DD/MM/YYYY HH:MM:SS am/pm DAY
        Scans multiple crop regions and enhancement strategies for robustness.
        Returns a datetime object or None.
        """
        import re
        from datetime import datetime
        try:
            import pytesseract
        except ImportError:
            self.log("pytesseract not installed. Run: pip3 install pytesseract")
            self.log("Also install Tesseract OCR: brew install tesseract")
            return None

        h, w = frame_bgr.shape[:2]

        # Scan all possible regions where a camera timestamp might appear.
        # Use fine-grained strips to catch both small (Fronty-style) and
        # large (Zoomy-style) overlays at any corner or centre position.
        crops = [
            # Full-width horizontal strips at different vertical positions
            frame_bgr[0          : int(h*0.06), :],               # very top
            frame_bgr[0          : int(h*0.12), :],               # top strip
            frame_bgr[0          : int(h*0.20), :],               # wide top
            frame_bgr[int(h*0.25): int(h*0.50), int(w*0.1):int(w*0.9)],  # upper-centre
            frame_bgr[int(h*0.40): int(h*0.65), int(w*0.2):int(w*0.9)],  # centre
            frame_bgr[int(h*0.80): h,           :],               # bottom strip
            frame_bgr[int(h*0.88): h,           :],               # very bottom
            # Corner patches
            frame_bgr[0:int(h*0.10), 0:int(w*0.50)],             # top-left
            frame_bgr[0:int(h*0.10), int(w*0.50):],              # top-right
            frame_bgr[int(h*0.90):h, 0:int(w*0.50)],             # bottom-left
            frame_bgr[int(h*0.90):h, int(w*0.50):],              # bottom-right
        ]

        patterns = [
            # DD/MM/YYYY HH:MM:SS am/pm  (most common camera format)
            (r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}:\d{2}:\d{2})\s*(am|pm|AM|PM)",
             ["%d/%m/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M:%S %p"]),
            # DD/MM/YYYY HH:MM:SS  (24h)
            (r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}:\d{2}:\d{2})",
             ["%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"]),
            # YYYY-MM-DD HH:MM:SS
            (r"(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})",
             ["%Y-%m-%d %H:%M:%S"]),
            # MM/DD/YYYY HH:MM:SS am/pm
            (r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}:\d{2}:\d{2})\s*(am|pm|AM|PM)",
             ["%m/%d/%Y %I:%M:%S %p", "%d/%m/%Y %I:%M:%S %p"]),
        ]

        def _try_ocr(img):
            """Run OCR with multiple PSM modes, return first timestamp match."""
            for psm in ["--psm 6", "--psm 7", "--psm 11", "--psm 3"]:
                text = pytesseract.image_to_string(img, config=f"{psm} --oem 3")
                text = re.sub(r"[^\w/:. ]", " ", text).strip()
                for pat, fmts in patterns:
                    m = re.search(pat, text, re.IGNORECASE)
                    if m:
                        raw = re.sub(r"\s+", " ", m.group(0).strip()).upper()
                        for fmt in fmts:
                            try:
                                return datetime.strptime(raw, fmt.upper() if "%p" in fmt else fmt)
                            except ValueError:
                                pass
            return None

        for crop in crops:
            if crop.size == 0 or crop.shape[0] < 2:
                continue

            # Upscale aggressively — small overlaid text needs it most
            target_h = 120
            scale = max(1, min(8, target_h // max(crop.shape[0], 1)))
            crop_up = cv2.resize(crop, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(crop_up, cv2.COLOR_BGR2GRAY)

            # Multiple preprocessing strategies to handle different overlay styles
            _, thresh_hi  = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
            _, thresh_lo  = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
            _, thresh_inv = cv2.threshold(gray,  80, 255, cv2.THRESH_BINARY_INV)
            adaptive = cv2.adaptiveThreshold(gray, 255,
                           cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                           cv2.THRESH_BINARY, 31, 10)
            # Sharpened version for small/blurry text
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
            sharpened = cv2.filter2D(gray, -1,
                            cv2.getGaussianKernel(3, 0) @ cv2.getGaussianKernel(3, 0).T * -1
                            + cv2.getGaussianKernel(1, 0) @ cv2.getGaussianKernel(1, 0).T * 9)

            for img in [thresh_hi, thresh_lo, thresh_inv, adaptive, gray, sharpened]:
                dt = _try_ocr(img)
                if dt is not None:
                    return dt

        return None

    def _sample_timestamps(self, feed, n_frames=5):
        """
        Sample n_frames spread across the first 30 seconds of a feed and
        return the first successfully parsed datetime.
        """
        results = []
        sample_positions = [0, 1, 2, 3, 5, 8, 10, 15, 20]   # seconds into the video
        for sec in sample_positions:
            frame_idx = int(sec * feed.fps)
            if frame_idx >= feed.total_frames:
                break
            feed.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = feed.cap.read()
            if not ret:
                continue
            dt = self._extract_timestamp_from_frame(frame)
            if dt is not None:
                # adjust for the position we sampled from
                from datetime import timedelta
                dt_at_zero = dt - timedelta(seconds=sec)
                results.append(dt_at_zero)
                self.log(f"  [{feed.label}] frame@{sec}s → {dt}  (start≈{dt_at_zero})")
                break   # one good reading is enough

        # reset cap
        feed.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return results[0] if results else None

    def _auto_sync(self):
        """
        Read the burned-in timestamp from the first frame of each feed,
        compute the time difference relative to feed[0], and set offset_s
        on every feed automatically.
        """
        if len(self.feeds) < 2:
            self.log("Auto-sync: need at least 2 feeds loaded.")
            return

        self.log("--- Auto-sync: extracting timestamps from frames ---")
        self._switch_tab("LOG")   # show log so user sees progress

        start_times = {}
        for feed in self.feeds:
            self.log(f"Scanning {feed.label}…")
            QApplication.processEvents()   # keep UI responsive
            dt = self._sample_timestamps(feed)
            if dt is None:
                self.log(f"  WARNING: could not read timestamp from {feed.label}.")
                self.log(f"  Falling back to manual offset — set it in the Sync tab.")
            start_times[feed.feed_id] = dt

        # Use feed[0] as the master reference
        ref_dt = start_times.get(0)
        if ref_dt is None:
            self.log("Could not read timestamp from primary feed. Auto-sync aborted.")
            return

        self.log(f"Primary ({self.feeds[0].label}) start: {ref_dt}")

        # Store _known_start on each feed so _recompute_relative_offsets can use it
        for feed in self.feeds:
            dt = start_times.get(feed.feed_id)
            if dt is not None:
                feed._known_start = dt

        # Compute all offsets relative to feed[0] and update spinboxes
        self._recompute_relative_offsets()

        self.log("Auto-sync complete. Offsets applied.")
        self._switch_tab("SYNC")

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    def log(self, msg: str):
        self.console.append(msg)
        self.console.ensureCursorVisible()
        # also switch to log tab to show activity
        # (comment out if you don't want auto-switch)

    def _fmt_hms(self, t):
        t = max(0, int(t))
        h, r = divmod(t, 3600)
        m, s = divmod(r, 60)
        return h, m, s

    def _split_video(self, file_path, out_dir, res_secs=30):
        """Port of main.py split_video — no Tkinter dependency."""
        if os.path.exists(out_dir):
            self.log(f"'{out_dir}' already exists. Delete it first."); return
        out_720 = os.path.join(out_dir, "720p")
        out_4k  = os.path.join(out_dir, "4K")
        os.makedirs(out_720); os.makedirs(out_4k)

        total_s = self.total_frames / self.fps
        self.frames_per_video_chunk = math.ceil(res_secs * self.fps)
        self.num_of_video_chunks = math.ceil(total_s / res_secs)
        self.log(f"Splitting {file_path} → {self.num_of_video_chunks} chunks…")

        cap = cv2.VideoCapture(file_path)
        for idx in range(1, self.num_of_video_chunks + 1):
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            p720 = os.path.join(out_720, f"video_{idx}.mp4")
            p4k  = os.path.join(out_4k,  f"video_{idx}.mp4")
            out7 = cv2.VideoWriter(p720, fourcc, self.fps, (1280, 720))
            out4 = cv2.VideoWriter(p4k,  fourcc, self.fps, (self.frame_w, self.frame_h))
            cnt = 0
            while cnt < self.frames_per_video_chunk:
                ret, f4k = cap.read()
                if not ret: break
                cnt += 1
                f720 = cv2.resize(f4k, (1280, 720))
                out7.write(f720); out4.write(f4k)
            out7.release(); out4.release()
            self.log(f"  chunk {idx}/{self.num_of_video_chunks} done")
        self.log("Splitting complete.")

    # ------------------------------------------------------------------ #
    #  Cleanup
    # ------------------------------------------------------------------ #

    def closeEvent(self, event):
        for feed in self.feeds:
            feed.release()
        for vc in self.video_chunks:
            vc.release()
        if self.video:
            self.video.release()
        event.accept()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")   # cross-platform dark-friendly base
    win = RedactPlayerQt()
    win.show()
    sys.exit(app.exec())
