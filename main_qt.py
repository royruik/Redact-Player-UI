"""
main_qt.py  —  Redact Player (PyQt6)
-------------------------------------
UI layer: PyQt6 layout from main_qt.py (dark theme, FeedCanvas, right panel tabs).
Logic layer: fully ported from main.py (wall-clock playback, chunking, all
             redaction methods, face redaction, export, load_chunks_folder).

Requirements:
    pip install PyQt6 opencv-python Pillow ultralytics pytesseract PyOpenGL PyOpenGL_accelerate
"""

import os
import sys
import math
import shutil
import subprocess
import tempfile
import threading
import time
import faulthandler

# Enable native C-level crash handler — prints a native stack trace
# when OpenCV / OpenGL / Qt segfault, so we can see the crashing library.
faulthandler.enable()

import ctypes
import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QComboBox, QLineEdit, QTextEdit, QSpinBox, QSlider,
    QHBoxLayout, QVBoxLayout, QGridLayout, QFrame, QSizePolicy,
    QFileDialog, QSplitter, QMessageBox, QDialog,
    QDoubleSpinBox, QStackedWidget, QStyle,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QPoint, QRect, QUrl
try:
    from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
    _HAS_QT_MULTIMEDIA = True
except Exception:
    _HAS_QT_MULTIMEDIA = False
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont
if sys.platform != "darwin":
    from PyQt6.QtOpenGLWidgets import QOpenGLWidget
    from PyQt6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
    from OpenGL.GL import (
        glGenTextures, glBindTexture, glTexImage2D, glTexSubImage2D,
        glTexParameteri, glGenBuffers, glBindBuffer, glBufferData,
        glGenVertexArrays, glBindVertexArray, glEnableVertexAttribArray,
        glVertexAttribPointer, glDrawArrays, glViewport, glPixelStorei,
        glClearColor, glClear, glActiveTexture, glUniform1i, glUniform2f,
        GL_TEXTURE_2D, GL_RGB, GL_BGR, GL_UNSIGNED_BYTE,
        GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER, GL_LINEAR,
        GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE,
        GL_ARRAY_BUFFER, GL_DYNAMIC_DRAW, GL_FLOAT, GL_FALSE,
        GL_TRIANGLE_STRIP, GL_COLOR_BUFFER_BIT, GL_TEXTURE0,
        GL_UNPACK_ALIGNMENT,
    )
else:
    # macOS: OpenGL is deprecated and not needed — QLabel fallback is used instead.
    # Provide placeholders so the module-level class definition succeeds.
    QOpenGLWidget = QLabel
    QOpenGLShader = QOpenGLShaderProgram = None

import traceback

# ---------------------------------------------------------------------------
# Global exception hook — PyQt6 silently swallows unhandled Python exceptions
# in slots/callbacks, which makes the app appear to "crash" with no message.
# This hook prints the full traceback to stderr so we can diagnose issues.
# ---------------------------------------------------------------------------
def _global_excepthook(exc_type, exc_value, exc_tb):
    msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    print(f"\n{'='*60}\nUNHANDLED EXCEPTION (caught by excepthook):\n{msg}{'='*60}\n",
          file=sys.stderr, flush=True)

sys.excepthook = _global_excepthook

# ---------------------------------------------------------------------------
# ffmpeg auto-download (Windows only) — runs once at startup
# ---------------------------------------------------------------------------
_FFMPEG_PATH: str | None = None

def _ensure_ffmpeg():
    global _FFMPEG_PATH
    import shutil as _sh, urllib.request, zipfile, tempfile
    if _sh.which("ffmpeg"):
        _FFMPEG_PATH = _sh.which("ffmpeg"); return
    sd = os.path.dirname(os.path.abspath(__file__))
    for c in [os.path.join(sd,"ffmpeg","bin","ffmpeg.exe"),
              os.path.join(sd,"ffmpeg.exe"),
              r"C:\ffmpeg\bin\ffmpeg.exe"]:
        if os.path.isfile(c): _FFMPEG_PATH = c; return
    if sys.platform != "win32": return
    url = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
    print("[ffmpeg] Not found — downloading...")
    try:
        tmp = os.path.join(tempfile.gettempdir(), "ffmpeg_dl.zip")
        def _prog(b,bs,tot):
            if tot>0: print(f"\r  {min(100,b*bs*100//tot)}%", end="", flush=True)
        urllib.request.urlretrieve(url, tmp, _prog); print()
        with zipfile.ZipFile(tmp,"r") as zf:
            exes = [m for m in zf.namelist() if m.endswith("bin/ffmpeg.exe")]
            if not exes: return
            bin_dir = os.path.join(sd,"ffmpeg","bin")
            os.makedirs(bin_dir,exist_ok=True)
            with zf.open(exes[0]) as src, open(os.path.join(bin_dir,"ffmpeg.exe"),"wb") as dst:
                dst.write(src.read())
        os.remove(tmp)
        _FFMPEG_PATH = os.path.join(bin_dir,"ffmpeg.exe")
        print(f"[ffmpeg] Ready: {_FFMPEG_PATH}")
    except Exception as e:
        print(f"[ffmpeg] Download failed: {e}. Place ffmpeg.exe next to main_qt.py.")

_ensure_ffmpeg()

# ---------------------------------------------------------------------------
# FeedState  (ported from main.py unchanged)
# ---------------------------------------------------------------------------
class FeedState:
    """State container for one video feed."""

    def __init__(self, feed_id: int, file_path: str):
        self.feed_id   = feed_id
        self.file_path = file_path
        self.label     = os.path.basename(file_path)

        # Pick the best hardware-accelerated backend per platform:
        #   Windows → CAP_MSMF  (Media Foundation, DXVA2/D3D11VA GPU decode)
        #   macOS   → CAP_AVFOUNDATION (VideoToolbox GPU decode)
        #   Linux   → CAP_ANY   (FFmpeg, add GStreamer for HW accel if needed)
        if sys.platform == "win32":
            backend = cv2.CAP_MSMF
        elif sys.platform == "darwin":
            backend = cv2.CAP_AVFOUNDATION
        else:
            backend = cv2.CAP_ANY
        cap = cv2.VideoCapture(file_path, backend)
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 0:
            # MSMF failed (Unicode/spaces in path) — fall back to default backend
            cap.release()
            cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {file_path}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap          = cap
        # Serializes all access to `cap` — cv2.VideoCapture is NOT thread-safe,
        # and both the FeedDecodeThread and UI-thread scrub/render paths seek+read
        # this cap. Without the lock, concurrent seeks corrupt the cap's internal
        # position, producing frozen frames on the feed being scrubbed.
        self.cap_lock     = threading.Lock()
        self.fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration_s   = self.total_frames / self.fps
        self.current_frame_num = 0

        self.offset_s      = 0.0
        self.offset_source = "unset"

        self.audio_path  = None
        self.audio_data  = None
        self.sample_rate = None
        self._audio_auto_extracted = False

        self.is_chunked           = False
        self.video_chunks: list   = []
        self.num_of_video_chunks  = None
        self.frames_per_video_chunk = None
        self.face_video_file_path = None

        # sync / crop (set by manual sync workflow)
        self.sync_frame:       int   = 0    # frame chosen as sync point
        self.crop_start_frame: int   = 0    # playback start after crop
        self.crop_end_frame:   int   = -1   # playback end (-1 = total_frames)
        self.is_cropped:       bool  = False

    def release(self):
        self.cap.release()
        for chunk in self.video_chunks:
            chunk.release()

    @staticmethod
    def fmt_time(s: float) -> str:
        s = max(0, int(s))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{sec:02d}"


# ---------------------------------------------------------------------------
# Stylesheet  (dark theme — from main_qt.py, unchanged)
# ---------------------------------------------------------------------------
QSS = """
QMainWindow, QWidget {
    background-color: #0d0d11;
    color: #d8d8e8;
    font-family: "IBM Plex Mono", "Courier New", monospace;
    font-size: 12px;
}
#topbar { background: #111116; border-bottom: 1px solid #252530; }
#appTitle { color: #e8ff47; font-size: 13px; font-weight: bold; letter-spacing: 2px; }

QPushButton#feedChip {
    background: #18181e; border: 1px solid #2a2a35; border-radius: 12px;
    padding: 2px 10px; color: #888; font-size: 11px;
}
QPushButton#feedChip:hover { border-color: #555; color: #ccc; }
QPushButton#feedChipActive {
    background: rgba(232,255,71,0.06); border: 1px solid #e8ff47;
    border-radius: 12px; padding: 2px 10px; color: #e8ff47; font-size: 11px;
}

#viewport { background: #050507; }
#feedCell        { background: #111116; border: 1px solid #1e1e28; border-radius: 4px; }
#feedCellPrimary { background: #111116; border: 1px solid rgba(232,255,71,0.25); border-radius: 4px; }

#rightPanel   { background: #111116; border-left: 1px solid #252530; }
#panelTabBar  { background: #111116; border-bottom: 1px solid #252530; }
QPushButton#tab {
    background: transparent; border: none;
    border-bottom: 2px solid transparent; border-radius: 0;
    color: #666; padding: 8px 0; font-size: 10px; letter-spacing: 1px;
}
QPushButton#tab:hover { color: #aaa; }
QPushButton#tabActive {
    background: transparent; border: none;
    border-bottom: 2px solid #e8ff47; border-radius: 0;
    color: #e8ff47; padding: 8px 0; font-size: 10px; letter-spacing: 1px;
}

QLabel#sectionTitle { color: #44445a; font-size: 9px; letter-spacing: 2px; }
QScrollArea, QScrollArea > QWidget > QWidget { background: #0d0d11; border: none; }

QLineEdit, QSpinBox, QDoubleSpinBox {
    background: #18181e; border: 1px solid #2a2a35; border-radius: 5px;
    padding: 4px 8px; color: #d8d8e8; font-size: 11px;
}
QLineEdit:focus, QSpinBox:focus { border-color: #555; }
QComboBox {
    background: #18181e; border: 1px solid #2a2a35; border-radius: 5px;
    padding: 4px 8px; color: #aaa; font-size: 11px;
}
QComboBox::drop-down { border: none; }
QComboBox QAbstractItemView {
    background: #18181e; border: 1px solid #2a2a35;
    selection-background-color: #2a2a35; color: #d8d8e8;
}

QPushButton#btnPrimary {
    background: rgba(232,255,71,0.07); border: 1px solid #e8ff47;
    border-radius: 6px; color: #e8ff47; padding: 6px 0;
    font-size: 11px; letter-spacing: 1px;
}
QPushButton#btnPrimary:hover { background: rgba(232,255,71,0.14); }
QPushButton#btnSecondary {
    background: #18181e; border: 1px solid #2a2a35; border-radius: 6px;
    color: #888; padding: 6px 0; font-size: 11px; letter-spacing: 1px;
}
QPushButton#btnSecondary:hover { border-color: #555; color: #ccc; }
QPushButton#btnDanger {
    background: rgba(255,71,71,0.06); border: 1px solid rgba(255,71,71,0.4);
    border-radius: 6px; color: #ff4747; padding: 6px 0; font-size: 11px;
}
QPushButton#btnDanger:hover { background: rgba(255,71,71,0.12); }
QPushButton#btnIcon {
    background: transparent; border: 1px solid #252530; border-radius: 5px;
    color: #666; padding: 4px 8px; font-size: 13px;
}
QPushButton#btnIcon:hover { background: #18181e; color: #ccc; }
QPushButton#btnExport {
    background: rgba(232,255,71,0.08); border: 1px solid #e8ff47;
    border-radius: 6px; color: #e8ff47; padding: 5px 14px;
    font-size: 11px; letter-spacing: 1px;
}
QPushButton#btnExport:hover { background: rgba(232,255,71,0.15); }
QPushButton#btnAddFeed {
    background: transparent; border: 1px dashed #2a2a35;
    border-radius: 12px; color: #555; padding: 3px 12px; font-size: 11px;
}
QPushButton#btnAddFeed:hover { border-color: #e8ff47; color: #e8ff47; }
QPushButton#btnLoadChunks {
    background: transparent; border: 1px dashed #2a3545;
    border-radius: 12px; color: #47d4ff; padding: 3px 12px; font-size: 11px;
}
QPushButton#btnLoadChunks:hover { border-color: #47d4ff; }

QPushButton#ctrlBtn {
    background: transparent; border: none; color: #666;
    font-size: 14px; padding: 6px; border-radius: 5px; min-width: 30px;
}
QPushButton#ctrlBtn:hover { background: #18181e; color: #ccc; }
QPushButton#ctrlBtnMain {
    background: #18181e; border: 1px solid #2a2a35; color: #ccc;
    font-size: 16px; padding: 6px 10px; border-radius: 6px; min-width: 36px;
}
QPushButton#ctrlBtnMain:hover {
    background: rgba(232,255,71,0.08); border-color: #e8ff47; color: #e8ff47;
}

QSlider::groove:horizontal { background: #2a2a35; height: 3px; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #e8ff47; height: 3px; border-radius: 2px; }
QSlider::handle:horizontal {
    background: #e8ff47; width: 12px; height: 12px;
    margin: -5px 0; border-radius: 6px;
}

QPushButton#typePill {
    background: transparent; border: 1px solid #2a2a35; border-radius: 12px;
    color: #666; padding: 3px 9px; font-size: 10px;
}
QPushButton#typePill:hover { border-color: #555; color: #ccc; }
QPushButton#typePillActive {
    background: rgba(71,212,255,0.07); border: 1px solid #47d4ff;
    border-radius: 12px; color: #47d4ff; padding: 3px 9px; font-size: 10px;
}

QTextEdit#console {
    background: #18181e; border: 1px solid #2a2a35; border-radius: 5px;
    color: #888; font-size: 10px;
    font-family: "IBM Plex Mono", "Courier New", monospace;
}

#timelineBar { background: #111116; border-top: 1px solid #252530; }
#timelineTime {
    color: #d8d8e8; font-size: 13px;
    font-family: "IBM Plex Mono", "Courier New", monospace;
    padding: 0 14px; border-right: 1px solid #252530; min-width: 150px;
}
#bboxInfo {
    background: #18181e; border: 1px solid #2a2a35; border-radius: 5px;
    padding: 6px; font-size: 10px; color: #666;
}
QFrame#divider { color: #252530; }
QScrollBar:vertical { background: transparent; width: 4px; }
QScrollBar::handle:vertical { background: #2a2a35; border-radius: 2px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""


# ---------------------------------------------------------------------------
# FeedCanvas  —  QOpenGLWidget-based video frame display
#
# Display path:  cap.read() → numpy BGR → GL texture (no cv2.cvtColor,
#                no QPixmap, no PIL) → GLSL fragment shader → screen
#
# Overlay path:  QPainter drawn on top of the GL surface after each frame
#                (bbox rect, label, timestamp, PRIMARY badge)
#
# Redaction:     FeedCanvas never touches the redaction pipeline.
#                Redaction methods (static_redaction etc.) operate directly
#                on 4K chunk files via cv2.VideoCapture/VideoWriter.
# ---------------------------------------------------------------------------

# GLSL shaders ---------------------------------------------------------------
import threading as _threading
import queue as _queue

class FeedDecodeThread(_threading.Thread):
    """One thread per feed — owns its cap exclusively, no shared-pool contention.
    UI thread calls request(frame) then collects via get_result() next tick.
    """
    def __init__(self, feed):
        super().__init__(daemon=True, name=f"decode-feed{feed.feed_id}")
        self._feed   = feed
        self._req    = _queue.Queue(maxsize=1)   # latest frame request
        self._result = _queue.Queue(maxsize=1)   # latest decoded result
        self._stop   = _threading.Event()

    def request(self, frame_num: int):
        """Drop any pending request and queue the new one."""
        try: self._req.get_nowait()
        except _queue.Empty: pass
        try: self._req.put_nowait(frame_num)
        except _queue.Full: pass

    def get_result(self):
        """Return (frame_num, bgr) if a result is ready, else None."""
        try: return self._result.get_nowait()
        except _queue.Empty: return None

    def stop(self): self._stop.set(); self._req.put_nowait(-1)

    def run(self):
        feed = self._feed
        cap = feed.cap
        last = -1
        while not self._stop.is_set():
            try:
                fn = self._req.get(timeout=0.5)
            except _queue.Empty:
                continue
            if fn < 0 or self._stop.is_set():
                break

            # Serialize cap access — UI-thread scrub/render paths also touch
            # this cap. Without the lock, concurrent seeks race and freeze
            # the feed being scrubbed.
            with feed.cap_lock:
                # --- NEW SEEKING LOGIC ---
                cur_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

                if cur_pos == fn:
                    # Already at the correct frame, do nothing before read
                    pass
                elif 0 < (fn - cur_pos) <= 30:
                    # Small forward jump: grab() fast-forwards without decoding pixels
                    for _ in range(fn - cur_pos):
                        cap.grab()
                else:
                    # Backward jump or large scrub: full pipeline seek required
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
                # -------------------------

                ret, frame = cap.read()
            if ret and frame is not None and fn != last:
                last = fn
                try: self._result.get_nowait()  # drop stale result
                except _queue.Empty: pass
                try: self._result.put_nowait((fn, frame))
                except _queue.Full: pass


_VERT_SRC = """
#version 330 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
out vec2 v_uv;
void main() {
    v_uv        = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"""

_FRAG_SRC = """
#version 330 core
uniform sampler2D u_tex;
in  vec2 v_uv;
out vec4 frag;
void main() {
    // GL_BGR upload means OpenGL has already swapped to RGB internally —
    // texture() returns RGB directly, no manual swizzle needed.
    frag = vec4(texture(u_tex, v_uv).rgb, 1.0);
}
"""
# ----------------------------------------------------------------------------


# On macOS, skip OpenGL entirely and use a plain QLabel fallback.
# Roy's OpenGL shaders use GLSL 330 core which macOS restricts.
_USE_GL = (sys.platform != "darwin")


class ClickSlider(QSlider):
    """Seek-anywhere: drag updates label only, release does one seek."""
    def __init__(self, orientation=Qt.Orientation.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self._pressing = False
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressing = True
            val = self._px(event.position().x())
            self.blockSignals(True); self.setValue(val); self.blockSignals(False)
            self.sliderMoved.emit(val)
    def mouseMoveEvent(self, event):
        if self._pressing:
            val = self._px(event.position().x())
            self.blockSignals(True); self.setValue(val); self.blockSignals(False)
            self.sliderMoved.emit(val)
    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._pressing:
            self._pressing = False; self.sliderReleased.emit()
    def _px(self, x):
        hw = 7; w = max(1, self.width()-hw*2)
        return int(self.minimum()+(max(0.,min(1.,(x-hw)/w))*(self.maximum()-self.minimum())))


class FeedCanvas(QOpenGLWidget if _USE_GL else QLabel):
    """
    Video frame display widget.
    On Windows/Linux: OpenGL-accelerated via QOpenGLWidget + GLSL shaders.
    On macOS: plain QLabel + QPainter fallback (identical public API).
    """
    bboxSelected       = pyqtSignal(int, int, int, int)
    removeRequested    = pyqtSignal(int)
    scrubRequested     = pyqtSignal(int, int)   # feed_id, frame
    syncMarkRequested  = pyqtSignal(int)        # feed_id
    exportRequested    = pyqtSignal(int)
    audioLoadRequested = pyqtSignal(int)        # feed_id

    def __init__(self, feed: FeedState, is_primary: bool = False, parent=None):
        super().__init__(parent)
        self.feed       = feed
        self.is_primary = is_primary
        self.setObjectName("feedCellPrimary" if is_primary else "feedCell")
        self.setMinimumSize(160, 90)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        # ── macOS fallback state ──────────────────────────────────────────
        if not _USE_GL:
            self._last_pixmap: QPixmap | None = None
            self.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # ── GL state (Windows/Linux only) ─────────────────────────────────
        self._gl_ready = False
        self._pending_frame: np.ndarray | None = None
        self._tex_id  = None
        self._tex_w   = 0
        self._tex_h   = 0
        self._shader  = None
        self._vao     = None
        self._vbo     = None
        self._has_frame = False

        # bbox drag state (primary feed only)
        self._drag_start: QPoint | None = None
        self._bbox_rect:  QRect  | None = None

        # ✕ remove button
        self._remove_btn = QPushButton("✕", self)
        self._remove_btn.setFixedSize(22, 22)
        self._remove_btn.setStyleSheet(
            "QPushButton{background:rgba(255,60,60,0.85);color:white;"
            "border:none;border-radius:11px;font-size:11px;font-weight:bold;}"
            "QPushButton:hover{background:rgba(255,60,60,1.0);}")
        self._remove_btn.hide()
        self._remove_btn.clicked.connect(
            lambda: self.removeRequested.emit(self.feed.feed_id))

        # Title label — Qt widget on top of GL, always sharp
        feed_colors = ["#e8ff47", "#47d4ff", "#ff8c47", "#bf47ff", "#47ff8c"]
        col = feed_colors[feed.feed_id % 5]
        self._title_lbl = QLabel(feed.label, self)
        self._title_lbl.setStyleSheet(
            f"color:{col};background:rgba(0,0,0,0.55);"
            "font-family:'Courier New';font-size:11px;font-weight:bold;"
            "padding:2px 6px;border-radius:3px;")
        self._title_lbl.adjustSize()
        self._title_lbl.move(8, 6)
        self._title_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        # PRIMARY badge — only shown on feed 0
        self._primary_lbl = QLabel("PRIMARY", self)
        self._primary_lbl.setStyleSheet(
            "color:#e8ff47;background:rgba(0,0,0,0.55);"
            "font-family:'Courier New';font-size:10px;font-weight:bold;"
            "padding:2px 6px;border-radius:3px;")
        self._primary_lbl.adjustSize()
        self._primary_lbl.setVisible(is_primary)
        self._primary_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        # ── per-feed playback bar (always visible at bottom) ─────────────
        # Structure: [◀] [scrubber] [▶] [◎sync] [↑export]
        self._feed_bar = QWidget(self)
        self._feed_bar.setObjectName("feedBar")
        self._feed_bar.setStyleSheet(
            "#feedBar{background:rgba(8,8,14,0.82);}")
        from PyQt6.QtWidgets import QVBoxLayout as _VBL
        _outer = _VBL(self._feed_bar)
        _outer.setContentsMargins(4,2,4,2); _outer.setSpacing(1)

        def _fbtn(txt, tip=""):
            b = QPushButton(txt); b.setFixedSize(22,22)
            b.setToolTip(tip)
            b.setStyleSheet(
                "QPushButton{background:#1a1a24;color:#aaa;border:none;"
                "border-radius:3px;font-size:11px;}"
                "QPushButton:hover{background:#2e2e42;color:#fff;}")
            return b

        self._btn_prev = _fbtn("◀","Previous frame")
        self._btn_prev.clicked.connect(
            lambda: self.scrubRequested.emit(self.feed.feed_id,
                max(self.feed.crop_start_frame, self.feed.current_frame_num-1)))

        self._feed_scrubber = ClickSlider(Qt.Orientation.Horizontal)
        self._feed_scrubber.setRange(0, max(1, feed.total_frames-1))
        self._feed_scrubber.setValue(0)
        self._feed_scrubber.setStyleSheet(
            "QSlider::groove:horizontal{background:#2a2a38;height:6px;border-radius:3px;}"
            "QSlider::sub-page:horizontal{background:#47d4ff;height:6px;border-radius:3px;}"
            "QSlider::handle:horizontal{background:#d8d8e8;width:14px;height:14px;"
            "margin:-4px 0;border-radius:7px;}"
            "QSlider::handle:horizontal:hover{background:#ffffff;}"
        )
        self._feed_scrubber.sliderMoved.connect(self._on_scrub_drag)
        self._feed_scrubber.sliderReleased.connect(self._on_scrub_release)

        self._btn_next = _fbtn("▶","Next frame")
        self._btn_next.clicked.connect(
            lambda: self.scrubRequested.emit(self.feed.feed_id,
                min(self._eff_end()-1, self.feed.current_frame_num+1)))

        self._lbl_pos = QLabel("00:00:00")
        self._lbl_pos.setStyleSheet(
            "color:#888;font-size:8pt;font-family:'Courier New';")
        self._lbl_pos.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._btn_sync = _fbtn("◎","Mark sync point for this feed")
        self._btn_sync.setStyleSheet(
            "QPushButton{background:#1a1a24;color:#e8ff47;border:1px solid #3a3a20;"
            "border-radius:3px;font-size:11px;}"
            "QPushButton:hover{background:#2a2a10;color:#e8ff47;}")
        self._btn_sync.clicked.connect(
            lambda: self.syncMarkRequested.emit(self.feed.feed_id))

        self._btn_export = _fbtn("↑","Export this feed")
        self._btn_export.setStyleSheet(
            "QPushButton{background:rgba(232,255,71,.12);color:#e8ff47;"
            "border:1px solid rgba(232,255,71,.35);border-radius:3px;font-size:11px;}"
            "QPushButton:hover{background:rgba(232,255,71,.25);}")
        self._btn_export.clicked.connect(
            lambda: self.exportRequested.emit(self.feed.feed_id))

        self._btn_audio = _fbtn("♪","No audio — click to load .wav")
        self._btn_audio.setStyleSheet(
            "QPushButton{background:#1a1a24;color:#555;border:none;"
            "border-radius:3px;font-size:11px;}"
            "QPushButton:hover{background:#2e2e42;color:#aaa;}")
        self._btn_audio.clicked.connect(
            lambda: self.audioLoadRequested.emit(self.feed.feed_id))
        # Reflect any audio already set (e.g. auto-extracted before canvas built)
        self._update_audio_indicator()

        _outer.addWidget(self._lbl_pos)
        _row2 = QWidget()
        fbl   = QHBoxLayout(_row2)
        fbl.setContentsMargins(0,0,0,0); fbl.setSpacing(3)
        fbl.addWidget(self._btn_prev)
        fbl.addWidget(self._feed_scrubber, stretch=1)
        fbl.addWidget(self._btn_next)
        fbl.addWidget(self._btn_audio)
        fbl.addWidget(self._btn_sync)
        fbl.addWidget(self._btn_export)
        _outer.addWidget(_row2)
        self._feed_bar.setFixedHeight(44)


    # ── public API ────────────────────────────────────────────────────────────

    def display_frame(self, frame_bgr: np.ndarray):
        try:
            if frame_bgr is None or frame_bgr.size == 0:
                return
            # Normalize to uint8 BGR — some 4K codecs (H.264 High 10, HEVC)
            # return 10/16-bit, grayscale, or BGRA frames.
            if frame_bgr.dtype != np.uint8:
                if frame_bgr.dtype == np.uint16:
                    frame_bgr = (frame_bgr >> 8).astype(np.uint8)
                else:
                    frame_bgr = np.clip(frame_bgr, 0, 255).astype(np.uint8)
            if frame_bgr.ndim == 2:
                frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
            elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4:
                frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2BGR)
            elif frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
                return  # unknown format — skip frame

            # Ensure contiguous memory layout before any processing
            if not frame_bgr.flags['C_CONTIGUOUS']:
                frame_bgr = np.ascontiguousarray(frame_bgr)

            # Downscale large frames — uploading the full 4K frame every
            # tick is wasteful, but downscaling too hard makes burned-in
            # text (timestamps etc.) unreadable. Cap at ~3× the canvas's
            # actual pixel width (accounting for device pixel ratio) so
            # we keep enough detail for crisp text after bilinear sampling.
            h, w = frame_bgr.shape[:2]
            dpr = self.devicePixelRatioF() or 1.0
            max_w = max(1920, int(self.width() * dpr * 3))
            if w > max_w:
                scale = max_w / w
                new_h = max(1, int(h * scale))
                try:
                    frame_bgr = cv2.resize(frame_bgr, (max_w, new_h),
                                           interpolation=cv2.INTER_AREA)
                except cv2.error:
                    frame_bgr = cv2.resize(frame_bgr, (max_w, new_h),
                                           interpolation=cv2.INTER_LINEAR)
            if not _USE_GL:
                # macOS: convert BGR → QPixmap and store for paintEvent
                h, w = frame_bgr.shape[:2]
                rgb   = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                qimg  = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
                self._last_pixmap = QPixmap.fromImage(qimg).scaled(
                    self.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation)
            else:
                self._pending_frame = frame_bgr
            self.update()
            self._update_feed_bar()
        except Exception:
            traceback.print_exc()

    def _on_scrub_drag(self, val):
        self._lbl_pos.setText(f"#{val}  {FeedState.fmt_time(val/max(self.feed.fps,1))}")
    def _on_scrub_release(self):
        self.scrubRequested.emit(self.feed.feed_id, self._feed_scrubber.value())
    def _eff_end(self):
        """Effective last frame (respects crop)."""
        if self.feed.crop_end_frame > 0:
            return self.feed.crop_end_frame
        return self.feed.total_frames

    def _update_feed_bar(self):
        fn  = self.feed.current_frame_num
        ts  = FeedState.fmt_time(fn / max(self.feed.fps, 1))
        tot = FeedState.fmt_time(self.feed.duration_s)
        self._lbl_pos.setText(f"F{fn}  {ts} / {tot}")
        # update scrubber range only when crop boundaries change
        start = self.feed.crop_start_frame
        end   = self._eff_end()
        new_range = (start, max(start + 1, end - 1))
        if getattr(self, '_last_range', None) != new_range:
            self._last_range = new_range
            self._feed_scrubber.blockSignals(True)
            self._feed_scrubber.setRange(*new_range)
            self._feed_scrubber.blockSignals(False)
        # Don't move slider while user is dragging — it fights the drag
        if not self._feed_scrubber.isSliderDown():
            self._feed_scrubber.blockSignals(True)
            self._feed_scrubber.setValue(fn)
            self._feed_scrubber.blockSignals(False)
        # colour the sync-point marker — only reapply stylesheet when pct changes
        if self.feed.sync_frame > 0 and end > start:
            pct = int((self.feed.sync_frame - start) / max(end - start, 1) * 100)
            if getattr(self, '_last_sync_pct', -1) != pct:
                self._last_sync_pct = pct
                self._feed_scrubber.setStyleSheet(
                    "QSlider::groove:horizontal{background:#2a2a38;height:6px;border-radius:3px;}"
                    f"QSlider::sub-page:horizontal{{background:qlineargradient("
                    f"x1:0,y1:0,x2:1,y2:0,"
                    f"stop:0 #47d4ff,stop:{pct/100:.3f} #47d4ff,"
                    f"stop:{pct/100+0.001:.3f} #e8ff47,stop:1 #e8ff47);"
                    "height:6px;border-radius:3px;}"
                    "QSlider::handle:horizontal{background:#d8d8e8;width:14px;height:14px;"
                    "margin:-4px 0;border-radius:7px;}"
                    "QSlider::handle:horizontal:hover{background:#ffffff;}")

    def _update_audio_indicator(self):
        """Update the ♪ button appearance based on feed audio state."""
        if self.feed.audio_path:
            tip = os.path.basename(self.feed.audio_path)
            if self.feed._audio_auto_extracted:
                self._btn_audio.setStyleSheet(
                    "QPushButton{background:rgba(71,212,255,.12);color:#47d4ff;"
                    "border:1px solid rgba(71,212,255,.35);border-radius:3px;font-size:11px;}"
                    "QPushButton:hover{background:rgba(71,212,255,.25);}")
                tip = f"Auto: {tip}"
            else:
                self._btn_audio.setStyleSheet(
                    "QPushButton{background:rgba(71,255,120,.12);color:#47ff78;"
                    "border:1px solid rgba(71,255,120,.35);border-radius:3px;font-size:11px;}"
                    "QPushButton:hover{background:rgba(71,255,120,.25);}")
            self._btn_audio.setToolTip(tip)
        else:
            self._btn_audio.setStyleSheet(
                "QPushButton{background:#1a1a24;color:#555;border:none;"
                "border-radius:3px;font-size:11px;}"
                "QPushButton:hover{background:#2e2e42;color:#aaa;}")
            self._btn_audio.setToolTip("No audio — click to load .wav")


    # ── GL lifecycle (Windows/Linux only — skipped on macOS) ─────────────────

    def initializeGL(self):
        if not _USE_GL: return
        """Called once by Qt after the GL context is created."""
        self._gl_ready = False   # set True only when fully initialised
        glClearColor(0.05, 0.05, 0.07, 1.0)   # near-black background

        # CRITICAL: default GL_UNPACK_ALIGNMENT is 4, which causes a segfault
        # on BGR/RGB uploads when (width * 3) is not a multiple of 4 — OpenGL
        # reads past the buffer end. Set to 1 so any row width works.
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

        # Compile shaders
        self._shader = QOpenGLShaderProgram(self)
        self._shader.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex,   _VERT_SRC)
        self._shader.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FRAG_SRC)
        self._shader.link()

        # Full-screen quad  (NDC pos + UV, UV y-flipped so row-0 = top)
        #  pos          uv
        # (-1, 1)  →  (0, 0)   top-left
        # ( 1, 1)  →  (1, 0)   top-right
        # (-1,-1)  →  (0, 1)   bottom-left
        # ( 1,-1)  →  (1, 1)   bottom-right
        quad = np.array([
            -1.0,  1.0,   0.0, 0.0,
             1.0,  1.0,   1.0, 0.0,
            -1.0, -1.0,   0.0, 1.0,
             1.0, -1.0,   1.0, 1.0,
        ], dtype=np.float32)

        self._vao = glGenVertexArrays(1)
        glBindVertexArray(self._vao)

        self._vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self._vbo)
        glBufferData(GL_ARRAY_BUFFER, quad.nbytes, quad, GL_DYNAMIC_DRAW)

        stride = 4 * quad.itemsize   # 4 floats per vertex
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride, None)           # pos
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride,
                              ctypes.c_void_p(2 * quad.itemsize))                # uv

        glBindVertexArray(0)

        # Texture (will be allocated on first frame)
        self._tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self._tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glBindTexture(GL_TEXTURE_2D, 0)

        self._gl_ready = True   # all GL objects allocated — safe to paintGL

    def resizeGL(self, w: int, h: int):
        if not _USE_GL or not getattr(self, '_gl_ready', False):
            return
        glViewport(0, 0, w, h)
        self._update_quad(w, h)

    def _update_quad(self, widget_w: int, widget_h: int):
        """
        Recompute quad NDC vertices to letterbox/pillarbox the video
        inside the widget while preserving the video's aspect ratio.
        """
        vw = self.feed.frame_w or widget_w
        vh = self.feed.frame_h or widget_h
        if vw == 0 or vh == 0 or widget_w == 0 or widget_h == 0:
            return

        video_ar  = vw / vh
        widget_ar = widget_w / widget_h

        if widget_ar > video_ar:
            # Widget is wider → pillarbox: shrink x
            sx = video_ar / widget_ar
            sy = 1.0
        else:
            # Widget is taller → letterbox: shrink y
            sx = 1.0
            sy = widget_ar / video_ar

        quad = np.array([
            -sx,  sy,   0.0, 0.0,
             sx,  sy,   1.0, 0.0,
            -sx, -sy,   0.0, 1.0,
             sx, -sy,   1.0, 1.0,
        ], dtype=np.float32)

        if self._vbo is not None:
            # Context must already be current (called from paintGL or resizeGL).
            # Do NOT call makeCurrent/doneCurrent here — releasing the context
            # mid-paintGL poisons all subsequent GL calls.
            glBindBuffer(GL_ARRAY_BUFFER, self._vbo)
            glBufferData(GL_ARRAY_BUFFER, quad.nbytes, quad, GL_DYNAMIC_DRAW)
            glBindBuffer(GL_ARRAY_BUFFER, 0)

    def paintGL(self):
        """Called by Qt each time the widget needs repainting (GL mode only)."""
        if not _USE_GL or not getattr(self, '_gl_ready', False):
            return

        try:
            self._paintGL_inner()
        except Exception:
            traceback.print_exc()

    def _paintGL_inner(self):
        glClear(GL_COLOR_BUFFER_BIT)

        # Upload new frame if one is waiting
        if self._pending_frame is not None:
            frame = self._pending_frame
            self._pending_frame = None
            # Validate frame before GL upload — wrong dtype/channels = segfault
            if (frame.ndim != 3 or frame.shape[2] != 3
                    or frame.dtype != np.uint8 or frame.size == 0):
                return  # display_frame should have normalized, but guard here too
            h, w = frame.shape[:2]

            # np.ascontiguousarray is a no-op if already C-contiguous (most frames
            # from cap.read() are). Passing the array directly to PyOpenGL avoids
            # the full 6MB .tobytes() copy that was happening on every frame.
            frame_c = np.ascontiguousarray(frame)
            # Re-assert byte alignment — default GL_UNPACK_ALIGNMENT=4 causes
            # an access violation on widths where (w * 3) is not a multiple of 4.
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
            glBindTexture(GL_TEXTURE_2D, self._tex_id)
            if w != self._tex_w or h != self._tex_h:
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0,
                             GL_BGR, GL_UNSIGNED_BYTE, frame_c)
                self._tex_w, self._tex_h = w, h
                self._has_frame = True
                self._update_quad(self.width(), self.height())
            else:
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h,
                                GL_BGR, GL_UNSIGNED_BYTE, frame_c)
            glBindTexture(GL_TEXTURE_2D, 0)

        if not self._has_frame:
            return

        # Draw textured quad
        self._shader.bind()
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self._tex_id)
        self._shader.setUniformValue("u_tex", 0)
        glBindVertexArray(self._vao)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        glBindVertexArray(0)
        glBindTexture(GL_TEXTURE_2D, 0)
        self._shader.release()

        # ── Overlay via QPainter ───────────────────────────────────────────
        # beginNativePainting / endNativePainting bracket is required when
        # mixing QPainter with raw GL calls inside paintGL — it saves/restores
        # Qt's GL state so the two don't clobber each other.
        painter = QPainter(self)
        painter.beginNativePainting()
        painter.endNativePainting()
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        def _shadow(px, py, text, color, size=11):
            f = QFont("Courier New", size, QFont.Weight.Bold)
            f.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
            painter.setFont(f)
            # Semi-opaque dark halo behind the text so it stays readable
            # on bright video without producing the muddy "double-print"
            # look of a 1px offset shadow.
            painter.setPen(QColor(0, 0, 0, 200))
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                painter.drawText(px + dx, py + dy, text)
            painter.setPen(QColor(color))
            painter.drawText(px, py, text)

        # Title drawn as QLabel widget (no GL involvement) — see _title_lbl
        if self._bbox_rect:
            painter.setPen(QPen(QColor(232, 255, 71), 2))
            painter.setBrush(QColor(232, 255, 71, 15))
            painter.drawRect(self._bbox_rect)

        painter.end()

    # ── Widget events ─────────────────────────────────────────────────────────

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._remove_btn.move(self.width()-28, 6)
        self._feed_bar.setGeometry(0, self.height()-44, self.width(), 44)
        self._primary_lbl.move(self.width() - self._primary_lbl.width() - 8, 6)
        self._title_lbl.raise_()
        self._primary_lbl.raise_()

    # ── macOS QPainter fallback ───────────────────────────────────────────
    def paintEvent(self, event):
        if _USE_GL:
            super().paintEvent(event)
            return
        # Draw frame pixmap centred, then text overlays
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(8, 8, 14))
        if self._last_pixmap:
            x = (self.width()  - self._last_pixmap.width())  // 2
            y = (self.height() - self._last_pixmap.height()) // 2
            painter.drawPixmap(x, y, self._last_pixmap)

        def _shadow(px, py, text, color, size=11):
            f = QFont("Courier New", size, QFont.Weight.Bold)
            f.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
            painter.setFont(f)
            painter.setPen(QColor(0, 0, 0, 200))
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                painter.drawText(px + dx, py + dy, text)
            painter.setPen(QColor(color))
            painter.drawText(px, py, text)

        # Title drawn as QLabel widget — see _title_lbl
        if self._bbox_rect:
            painter.setPen(QPen(QColor(232, 255, 71), 2))
            painter.setBrush(QColor(232, 255, 71, 15))
            painter.drawRect(self._bbox_rect)
        painter.end()

    def enterEvent(self, event): self._remove_btn.show()
    def leaveEvent(self, event): self._remove_btn.hide()
    def showEvent(self, event):
        super().showEvent(event)
        self._feed_bar.raise_()
        self._title_lbl.raise_()
        self._primary_lbl.raise_()

    def mousePressEvent(self, event):
        if self.is_primary and event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = event.pos()
            self._bbox_rect  = None
            self.update()

    def mouseMoveEvent(self, event):
        if self.is_primary and self._drag_start:
            self._bbox_rect = QRect(self._drag_start, event.pos()).normalized()
            self.update()

    def mouseReleaseEvent(self, event):
        if self.is_primary and self._drag_start:
            self._bbox_rect = QRect(self._drag_start, event.pos()).normalized()
            self.update()
            if self.feed.frame_w and self._tex_w:
                # Map widget coords → original frame coords via the letterbox quad
                # Compute the letterboxed display rect first
                vw, vh = self.feed.frame_w, self.feed.frame_h
                ww, wh = self.width(), self.height()
                video_ar  = vw / vh
                widget_ar = ww / wh
                if widget_ar > video_ar:
                    disp_w = int(wh * video_ar)
                    disp_h = wh
                else:
                    disp_w = ww
                    disp_h = int(ww / video_ar)
                ox = (ww - disp_w) // 2
                oy = (wh - disp_h) // 2
                sx = vw / disp_w
                sy = vh / disp_h
                self.bboxSelected.emit(
                    int((self._bbox_rect.left()   - ox) * sx),
                    int((self._bbox_rect.top()    - oy) * sy),
                    int((self._bbox_rect.right()  - ox) * sx),
                    int((self._bbox_rect.bottom() - oy) * sy),
                )
            self._drag_start = None


# ---------------------------------------------------------------------------
# RedactPlayerQt  —  main window
# ---------------------------------------------------------------------------
class RedactPlayerQt(QMainWindow):
    # Thread-safe signals for background workers to communicate with the UI
    _log_signal        = pyqtSignal(str)
    _audio_done_signal = pyqtSignal(int)   # feed_id

    def __init__(self):
        super().__init__()
        self._log_signal.connect(self.log)
        self._audio_done_signal.connect(self._on_audio_extracted)
        self.setWindowTitle("Redact Player")
        self.setMinimumSize(1280, 720)
        self.resize(1600, 900)

        # ── feeds ──
        self.feeds: list[FeedState]      = []
        self.feed_canvases: list[FeedCanvas] = []
        self.MAX_FEEDS = 5

        # ── playback state (wall-clock approach from main.py) ──
        self.video      = None       # raw cap for primary feed playback
        self.is_playing = False
        self.master_pos_s: float  = 0.0
        self._last_tick:  float   = 0.0
        self.playback_speed: float = 1.0
        self._scrubbing = False

        # ── video metadata ──
        self.fps                    = None
        self.frame_w                = None
        self.frame_h                = None
        self.total_frames           = 0
        self.frame_num              = 1
        self.total_dur              = "00:00:00"
        self.face_video_file_path   = None
        # ── chunking (redaction pipeline only) ──
        self.video_chunks: list        = []
        self.num_of_video_chunks       = None
        self.frames_per_video_chunk    = None

        # ── bbox ──
        self.bbox_x1 = self.bbox_y1 = self.bbox_x2 = self.bbox_y2 = 0

        # ── redaction log ──
        self.redaction_log: list[dict] = []

        # track last rendered frame to avoid reading cap when frame hasn't changed
        self._last_rendered_frame: int = -1

        # Thread pool for parallel secondary feed decoding
        from concurrent.futures import ThreadPoolExecutor
        self._decode_pool = ThreadPoolExecutor(max_workers=4)
        self._feed_threads: dict = {}   # feed_id → FeedDecodeThread

        self._temp_files: list[str] = []  # temp dirs for Unicode path copies
        self._mic_wav_path: str | None = None
        self._mic_audio_offset_s: float = 0.0

        # ── synchronized audio playback ──
        # The video plays silently on the GL canvases; audio is played by a
        # separate QMediaPlayer kept in sync via master_pos_s. The user picks
        # which feed's audio track is active (default: primary = feed 0).
        self._audio_player = None
        self._audio_output = None
        self._audio_current_feed_id: int = 0
        self._audio_current_source: str | None = None   # path currently loaded
        self._audio_resync_threshold_s = 0.25           # reseek if drift > this
        if _HAS_QT_MULTIMEDIA:
            self._audio_player = QMediaPlayer(self)
            self._audio_output = QAudioOutput(self)
            self._audio_player.setAudioOutput(self._audio_output)
            self._audio_output.setVolume(1.0)

        # ── face model (lazy) ──
        self._yolo_model = None

        self._build_ui()
        self.setStyleSheet(QSS)

        # Playback timer — fires at ~60fps; actual speed controlled by wall clock
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)  # bypasses Windows 15ms coalescing
        self._timer.setInterval(8)  # updated to video fps on load via _set_timer_interval()
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    # ------------------------------------------------------------------ #
    #  UI construction
    # ------------------------------------------------------------------ #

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

    def play_pause(self):
        has_source = (self.video is not None and self.video.isOpened()) or bool(self.video_chunks)
        if not has_source:
            if not self.feeds:
                self.log("No feeds loaded. Use '+ Add Feed' or '⊞ Load Chunks'."); return
            # feeds present but video not init yet — should not happen after add_feed, but guard
            if self.feeds:
                self._init_primary(self.feeds[0])
                return

        self.is_playing = not self.is_playing
        self.btn_play.setText("⏸" if self.is_playing else "▶")
        if self.is_playing:
            self._last_tick           = time.time()
            self._last_rendered_frame = -1  # force first frame decode
            self._audio_play()
        else:
            self._audio_pause()

    @staticmethod
    def _decode_feed_frame(feed, target_frame, always_seek=False):
        """Decode one frame from a feed's cap (runs in thread pool)."""
        with feed.cap_lock:
            if not always_seek:
                cur = int(feed.cap.get(cv2.CAP_PROP_POS_FRAMES))
                if cur == target_frame:
                    pass
                elif 0 < (target_frame - cur) <= 30:
                    for _ in range(target_frame - cur):
                        feed.cap.grab()
                else:
                    feed.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            else:
                feed.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            return feed.cap.read()

    # ── master-clock helpers ──────────────────────────────────────────
    # master_pos_s is always "seconds elapsed since the primary feed's
    # crop_start". When no crop is set, crop_start is 0 and it is just
    # seconds since frame 0. Every scrub/step handler must go through
    # _frame_to_master() so the clock stays consistent with _on_tick_inner().
    def _primary_crop_start(self):
        if self.feeds and self.feeds[0].is_cropped:
            return max(0, self.feeds[0].crop_start_frame)
        return 0

    def _master_to_frame(self, master_s):
        fps = self.fps if self.fps else 30.0
        return int(max(0.0, master_s) * fps) + self._primary_crop_start() + 1

    def _frame_to_master(self, frame_num):
        fps = self.fps if self.fps else 30.0
        return max(0.0, (frame_num - 1 - self._primary_crop_start()) / fps)

    def _sync_locked(self):
        """True once the user has applied a sync (any feed is cropped)."""
        return bool(self.feeds) and any(f.is_cropped for f in self.feeds)

    def _set_feed_scrubs_enabled(self, enabled: bool):
        """Lock the entire per-feed playback bar while a sync is active —
        slider, prev/next step buttons, and sync-mark button are all
        disabled so the user can only drive playback from the master bar."""
        tip = "" if enabled else "Locked during sync — use the master bar below"
        for c in self.feed_canvases:
            for attr in ("_feed_scrubber", "_btn_prev", "_btn_next", "_btn_sync"):
                w = getattr(c, attr, None)
                if w is not None:
                    w.setEnabled(enabled)
                    w.setToolTip(tip if attr != "_btn_sync" else
                                 ("Mark sync point for this feed" if enabled else tip))
        # Keep the unlock toggle in the SYNC tab in sync with the actual state
        btn = getattr(self, "_btn_unlock_feeds", None)
        if btn is not None:
            btn.setChecked(enabled and self._sync_locked())

    def _toggle_feed_lock(self):
        """Manually unlock/re-lock per-feed controls from the SYNC tab."""
        unlocked = self._btn_unlock_feeds.isChecked()
        self._set_feed_scrubs_enabled(unlocked)
        # Keep the button checked state consistent (the setter above updates it)
        self._btn_unlock_feeds.setChecked(unlocked)
        if unlocked:
            self._btn_unlock_feeds.setText("🔒  LOCK FEED CONTROLS")
            self.log("Per-feed controls unlocked — scrubbing a secondary feed "
                     "will alter its sync offset.")
        else:
            self._btn_unlock_feeds.setText("🔓  UNLOCK FEED CONTROLS")
            self.log("Per-feed controls locked.")

    def _on_tick(self):
        """Wall-clock playback tick — advances master_pos_s by real elapsed time.

        cap.read() is only called when frame_num actually changes.
        The timer fires at 60fps but for a 10fps video only 1 in 6 ticks
        will trigger a decode — this is what keeps the video at the correct speed.
        """
        if not self.is_playing:
            return

        has_source = (self.video is not None and self.video.isOpened()) or bool(self.video_chunks)
        if not has_source or self.total_frames == 0:
            return

        try:
            self._on_tick_inner()
        except Exception:
            traceback.print_exc()

    def _on_tick_inner(self):
        fps = self.fps if self.fps else 30.0
        spd = self.playback_speed

        now     = time.time()
        elapsed = min(now - self._last_tick, 0.5)
        self._last_tick = now

        self.master_pos_s += elapsed * spd

        # Use crop range for primary feed if set
        feed0      = self.feeds[0] if self.feeds else None
        crop_start = (feed0.crop_start_frame if feed0 and feed0.is_cropped else 0)
        crop_end   = (feed0.crop_end_frame   if feed0 and feed0.is_cropped and feed0.crop_end_frame>0
                      else self.total_frames)
        crop_dur_s = (crop_end - crop_start) / fps

        if self.master_pos_s >= crop_dur_s:
            self.master_pos_s = crop_dur_s
            self.is_playing   = False
            self.btn_play.setText("▶")
            self._audio_pause()

        new_frame_num = max(crop_start+1, int(self.master_pos_s * fps) + crop_start + 1)

        # Only decode and display when the target frame has actually changed.
        # Without this guard, a 60fps timer reading a 10fps video calls cap.read()
        # 6 times per frame, advancing the cap 6 positions before displaying anything.
        if new_frame_num == self._last_rendered_frame:
            # Same frame — just keep the scrubber/label in sync and return
            if not self._scrubbing and self.total_frames:
                self.scrubber.blockSignals(True)
                self.scrubber.setValue(self.frame_num)
                self.scrubber.blockSignals(False)
            return

        self.frame_num             = new_frame_num
        self._last_rendered_frame  = new_frame_num

        # ── All feeds via dedicated per-feed threads — zero UI blocking ─
        if self.feeds:
            # 1. Collect any frames decoded by threads last tick
            for i, feed in enumerate(self.feeds):
                t = self._feed_threads.get(feed.feed_id)
                if not t: continue
                result = t.get_result()
                if result is not None:
                    fn, frame = result
                    if i < len(self.feed_canvases):
                        self.feed_canvases[i].display_frame(frame)
                        feed.current_frame_num = fn

            # 2. Request next frames from all threads
            for i, feed in enumerate(self.feeds):
                t = self._feed_threads.get(feed.feed_id)
                if not t: continue
                if i == 0:
                    target = max(
                        feed.crop_start_frame if feed.is_cropped else 0,
                        min(self.frame_num - 1, feed.total_frames - 1))
                else:
                    local_s = self.master_pos_s - feed.offset_s
                    s_start = feed.crop_start_frame if feed.is_cropped else 0
                    target  = max(0, min(int(local_s * feed.fps) + s_start,
                                         feed.total_frames - 1))
                if target != getattr(feed, '_last_req_frame', -1):
                    t.request(target)
                    feed._last_req_frame = target

        # ── scrubber + time label ──────────────────────────────────────
        if not self._scrubbing and self.total_frames:
            self.scrubber.blockSignals(True)
            self.scrubber.setValue(self.frame_num)
            self.scrubber.blockSignals(False)
        self.lbl_time.setText(
            f"{FeedState.fmt_time(self.master_pos_s)} / {self.total_dur}")
        if hasattr(self, "lbl_master_time"):
            self.lbl_master_time.setText(
                f"{FeedState.fmt_time(self.master_pos_s)} / {self.total_dur}")

        # Keep audio locked to video — re-seek if drift exceeds threshold
        self._audio_maybe_resync()

    # ── scrubber ──

    def _on_scrubber_moved(self, val):
        if not self.total_frames:
            return
        self.frame_num    = max(1, min(val, self.total_frames))
        self.master_pos_s = self._frame_to_master(self.frame_num)
        self.lbl_time.setText(
            f"{FeedState.fmt_time(self.master_pos_s)} / {self.total_dur}")
        # During drag defer frame decoding to release; for click/keyboard render now
        if not self._scrubbing and self.feeds:
            self._render_current_frame()
            self._sync_audio_position()

    def _on_scrubber_released(self):
        self._scrubbing   = False
        self.master_pos_s = self._frame_to_master(self.frame_num)
        # Reset wall-clock anchor so playback doesn't skip the scrubbed-over time
        self._last_tick           = time.time()
        self._last_rendered_frame = -1
        if self.feeds:
            self._render_current_frame()
            self._sync_audio_position()

    def _on_speed_change(self, val):
        speed_map = {"0.25×": 0.25, "0.5×": 0.5, "1×": 1.0, "2×": 2.0, "3×": 3.0}
        self.playback_speed = speed_map.get(val, 1.0)
        self._last_tick     = time.time()
        self.log(f"Speed: {self.playback_speed}×")
        if self._audio_player is not None:
            try:
                self._audio_player.setPlaybackRate(float(self.playback_speed))
            except Exception:
                traceback.print_exc()

    # ── frame stepping ──

    def next_frame_fn(self):
        if not self.feeds: return
        self.is_playing = False; self.btn_play.setText("▶")
        self._audio_pause()
        self.frame_num    = min(self.frame_num + 1, self.total_frames)
        self.master_pos_s = self._frame_to_master(self.frame_num)
        self._last_tick           = time.time()
        self._last_rendered_frame = -1
        self._render_current_frame()
        self._sync_audio_position()
        self._update_master_scrubber()

    def prev_frame_fn(self):
        if not self.feeds: return
        self.is_playing = False; self.btn_play.setText("▶")
        self._audio_pause()
        self.frame_num    = max(1, self.frame_num - 1)
        self.master_pos_s = self._frame_to_master(self.frame_num)
        self._last_tick           = time.time()
        self._last_rendered_frame = -1
        self._render_current_frame()
        self._sync_audio_position()
        self._update_master_scrubber()

    def skip_forward_fn(self):
        if not self.feeds: return
        self.is_playing = False; self.btn_play.setText("▶")
        self._audio_pause()
        fps = self.fps if self.fps else 30.0
        self.frame_num    = min(self.frame_num + int(10 * fps), self.total_frames)
        self.master_pos_s = self._frame_to_master(self.frame_num)
        self._last_tick           = time.time()
        self._last_rendered_frame = -1
        self._render_current_frame()
        self._sync_audio_position()
        self._update_master_scrubber()

    def skip_backward_fn(self):
        if not self.feeds: return
        self.is_playing = False; self.btn_play.setText("▶")
        self._audio_pause()
        fps = self.fps if self.fps else 30.0
        self.frame_num    = max(1, self.frame_num - int(10 * fps))
        self.master_pos_s = self._frame_to_master(self.frame_num)
        self._last_tick           = time.time()
        self._last_rendered_frame = -1
        self._render_current_frame()
        self._sync_audio_position()
        self._update_master_scrubber()

    def _update_master_scrubber(self):
        """Push current frame_num into the global scrubber without emitting."""
        if not hasattr(self, "scrubber"):
            return
        self.scrubber.blockSignals(True)
        self.scrubber.setValue(self.frame_num)
        self.scrubber.blockSignals(False)
        if hasattr(self, "lbl_master_time"):
            self.lbl_master_time.setText(
                f"{FeedState.fmt_time(self.master_pos_s)} / {self.total_dur}")

    def _render_current_frame(self):
        """Seek all caps to frame_num and render one frame."""
        if not self.feeds: return
        try:
            fps = self.fps if self.fps else 30.0

            feed0 = self.feeds[0]
            # self.video is usually the same object as feed0.cap (set by
            # _init_primary). Always lock to serialize with FeedDecodeThread
            # — concurrent seeks on the MSMF backend crash with a COM
            # assertion (IMFSample pointer already in use).
            cap = self.video if (self.video and self.video.isOpened()) else feed0.cap
            with feed0.cap_lock:
                cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_num - 1)
                ret, frame = cap.read()
            if ret and frame is not None and self.feed_canvases:
                self.feed_canvases[0].display_frame(frame)
                feed0.current_frame_num = self.frame_num
                feed0._last_req_frame = self.frame_num - 1

            # Use master_pos_s (crop-relative) for secondary feeds — same
            # formula as _on_tick_inner — so step/scrub and playback put
            # secondaries at the exact same frame for any given clock value.
            tasks = []
            for i, feed in enumerate(self.feeds[1:], 1):
                local_s  = self.master_pos_s - feed.offset_s
                s_start  = feed.crop_start_frame if feed.is_cropped else 0
                target_frame = max(0, min(int(local_s * feed.fps) + s_start,
                                          feed.total_frames - 1))
                tasks.append((i, feed, target_frame,
                              self._decode_pool.submit(
                                  self._decode_feed_frame, feed, target_frame, True)))

            for i, feed, target_frame, future in tasks:
                try:
                    ret2, frame2 = future.result(timeout=0.15)
                except Exception:
                    continue
                if ret2 and frame2 is not None and i < len(self.feed_canvases):
                    self.feed_canvases[i].display_frame(frame2)
                    feed.current_frame_num = target_frame
        except Exception:
            traceback.print_exc()

        self.scrubber.blockSignals(True)
        self.scrubber.setValue(self.frame_num)
        self.scrubber.blockSignals(False)
        self.lbl_time.setText(
            f"{FeedState.fmt_time(self.master_pos_s)} / {self.total_dur}")

    def jump_fn(self):
        if not self.feeds:
            self.log("Load a video first."); return
        fps = self.fps if self.fps else 30.0
        h, m, s = self.spin_hh.value(), self.spin_mm.value(), self.spin_ss.value()
        target = int((h * 3600 + m * 60 + s) * fps)
        if target > self.total_frames:
            self.log(f"Timestamp {h:02d}:{m:02d}:{s:02d} is outside the video range.")
            return
        self.frame_num    = max(1, min(target, self.total_frames))
        self.master_pos_s = (self.frame_num - 1) / fps
        self._render_current_frame()
        self._sync_audio_position()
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
            f"<span style='color:#47d4ff'>y2</span> {y2}")
        self.lbl_bbox.setTextFormat(Qt.TextFormat.RichText)

    def _set_redact_type(self, name: str):
        self._current_redact_type = name
        for n, b in self._type_pills.items():
            b.setObjectName("typePillActive" if n == name else "typePill")
            b.style().unpolish(b); b.style().polish(b)

    # ------------------------------------------------------------------ #
    #  Chunking  (from main.py)
    # ------------------------------------------------------------------ #

    def _ensure_chunks(self):
        """Build chunks if not already done. Returns True if ready."""
        if self.video_chunks:
            return True
        if not self.feeds or self.video is None:
            self.log("Load a video before redacting."); return False

        feed0 = self.feeds[0]
        self.log("Building chunks for redaction (one-time, please wait)...")
        QApplication.processEvents()
        self.split_video(file_path=feed0.file_path, out_dir="./temp_dir/raw", res_secs=30)
        shutil.copytree("./temp_dir/raw", "./temp_dir/face")
        shutil.copytree("./temp_dir/raw", "./temp_dir/redact")

        for idx in range(1, self.num_of_video_chunks + 1):
            self.video_chunks.append(
                cv2.VideoCapture(f"./temp_dir/redact/720p/video_{idx}.mp4"))

        feed0.is_chunked = True
        self.log("Chunks ready.")
        return True

    def split_video(self, file_path, out_dir, res_secs=30):
        """Split video into chunks via OpenCV (single pass, 4K + 720p)."""
        if os.path.exists(out_dir):
            self.log(f"'{out_dir}' already exists — skipping split."); return

        out_720 = os.path.join(out_dir, "720p")
        out_4K  = os.path.join(out_dir, "4K")
        os.makedirs(out_720); os.makedirs(out_4K)

        total_secs = self.total_frames / self.fps
        self.frames_per_video_chunk = math.ceil(res_secs * self.fps)
        self.num_of_video_chunks    = math.ceil(total_secs / res_secs)
        self.log(f"Splitting into {self.num_of_video_chunks} chunks…")

        cap    = cv2.VideoCapture(file_path)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        for idx in range(1, self.num_of_video_chunks + 1):
            p720 = os.path.join(out_720, f"video_{idx}.mp4")
            p4K  = os.path.join(out_4K,  f"video_{idx}.mp4")
            w720 = cv2.VideoWriter(p720, fourcc, self.fps, (1280, 720))
            w4K  = cv2.VideoWriter(p4K,  fourcc, self.fps, (self.frame_w, self.frame_h))
            self.log(f"  chunk {idx}/{self.num_of_video_chunks}…")
            QApplication.processEvents()
            cnt = 0
            while cnt < self.frames_per_video_chunk:
                ret, f = cap.read()
                if not ret: break
                cnt += 1
                w720.write(cv2.resize(f, (1280, 720)))
                w4K.write(f)
            w720.release(); w4K.release()
        cap.release()
        self.log("Splitting complete.")

    # ------------------------------------------------------------------ #
    #  Redaction  (full implementations from main.py)
    # ------------------------------------------------------------------ #

    def redaction_reset_fn(self):
        self.is_playing = False; self.btn_play.setText("▶")
        t = getattr(self, "_current_redact_type", "Static")

        if t in ("Static", "Tracker"):
            try:
                start_f = int(self.entry_start.text())
                end_f   = int(self.entry_end.text())
                self.redaction_log.append({
                    "type": t, "start_frame": start_f, "end_frame": end_f,
                    "bbox": (self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2),
                })
                self.log(f"[Log] {t}: frames {start_f}–{end_f}  "
                         f"bbox=({self.bbox_x1},{self.bbox_y1},{self.bbox_x2},{self.bbox_y2})")
            except (ValueError, AttributeError):
                pass

        if   t == "Static":      self.static_redaction()
        elif t == "Tracker":     self.tracker_redaction()
        elif t == "Reset Raw":   self.reset_with_raw()
        elif t == "Reset Face":  self.reset_with_face_redact()

    def _get_frame_range(self):
        try:
            return int(self.entry_start.text()), int(self.entry_end.text())
        except ValueError:
            self.log("Invalid frame range."); return None, None

    def static_redaction(self):
        if self.bbox_x1 == self.bbox_x2 or self.bbox_y1 == self.bbox_y2:
            self.log("No bounding box selected."); return
        start_frame_num, end_frame_num = self._get_frame_range()
        if start_frame_num is None: return

        if not self._ensure_chunks(): return
        fpvc = self.frames_per_video_chunk
        start_vi = (start_frame_num-1)//fpvc; start_fi = (start_frame_num-1)%fpvc
        end_vi   = (end_frame_num  -1)//fpvc; end_fi   = (end_frame_num  -1)%fpvc
        self.log(f"Redacting frames {start_frame_num}–{end_frame_num}…")

        if not os.path.exists("temp_dir"):
            self.log("Video chunks folder not found: ./temp_dir"); return

        for v_idx in range(start_vi, end_vi+1):
            self.log(f"  chunk {v_idx+1}…"); QApplication.processEvents()
            in_v   = cv2.VideoCapture(f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
            fps_v  = in_v.get(cv2.CAP_PROP_FPS)
            fw, fh = int(in_v.get(cv2.CAP_PROP_FRAME_WIDTH)), int(in_v.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out4   = cv2.VideoWriter(f"temp_dir/redact/4K/video_{v_idx+1}-tmp.mp4",  fourcc, fps_v, (fw, fh))
            out7   = cv2.VideoWriter(f"temp_dir/redact/720p/video_{v_idx+1}-tmp.mp4", fourcc, fps_v, (1280,720))
            while True:
                ret, f = in_v.read()
                if not ret: break
                pos = in_v.get(cv2.CAP_PROP_POS_FRAMES) - 1
                if   v_idx == start_vi == end_vi: do = start_fi <= pos <= end_fi
                elif v_idx == start_vi:           do = pos >= start_fi
                elif v_idx == end_vi:             do = pos <= end_fi
                else:                             do = True
                if do:
                    f[int(self.bbox_y1):int(self.bbox_y2),
                      int(self.bbox_x1):int(self.bbox_x2)] = 0
                out4.write(f); out7.write(cv2.resize(f, (1280, 720)))
            out4.release(); out7.release(); in_v.release()
            shutil.move(f"temp_dir/redact/4K/video_{v_idx+1}-tmp.mp4",
                        f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
            self.video_chunks[v_idx].release()
            shutil.move(f"temp_dir/redact/720p/video_{v_idx+1}-tmp.mp4",
                        f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
            self.video_chunks[v_idx] = cv2.VideoCapture(f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
        self.log("Finished redacting.")

    def tracker_redaction(self):
        if self.bbox_x1 == self.bbox_x2 or self.bbox_y1 == self.bbox_y2:
            self.log("No bounding box selected."); return
        start_frame_num, end_frame_num = self._get_frame_range()
        if start_frame_num is None: return
        if not self._ensure_chunks(): return

        fpvc  = self.frames_per_video_chunk
        start_vi = (start_frame_num-1)//fpvc; start_fi = (start_frame_num-1)%fpvc
        end_vi   = (end_frame_num  -1)//fpvc; end_fi   = (end_frame_num  -1)%fpvc
        total_redact_frames = end_frame_num - start_frame_num + 1
        self.log(f"Tracker: Redacting frames {start_frame_num}–{end_frame_num}…")

        if not os.path.exists("temp_dir"):
            self.log("Video chunks folder not found: ./temp_dir"); return

        csrt_tracker = cv2.legacy.TrackerCSRT_create()
        bbox_init    = (self.bbox_x1, self.bbox_y1,
                        self.bbox_x2-self.bbox_x1, self.bbox_y2-self.bbox_y1)

        count = redact_frame_count = 0; end_tracker = False
        for v_idx in range(start_vi, end_vi+1):
            count += 1
            self.log(f"  chunk {count}/{end_vi-start_vi+1}…"); QApplication.processEvents()
            in_v   = cv2.VideoCapture(f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
            fps_v  = in_v.get(cv2.CAP_PROP_FPS)
            fw, fh = int(in_v.get(cv2.CAP_PROP_FRAME_WIDTH)), int(in_v.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out4   = cv2.VideoWriter(f"temp_dir/redact/4K/video_{v_idx+1}-tmp.mp4",  fourcc, fps_v, (fw, fh))
            out7   = cv2.VideoWriter(f"temp_dir/redact/720p/video_{v_idx+1}-tmp.mp4", fourcc, fps_v, (1280,720))
            while True:
                ret, f = in_v.read()
                if not ret: break
                pos = in_v.get(cv2.CAP_PROP_POS_FRAMES) - 1
                if   v_idx == start_vi == end_vi: in_range = start_fi <= pos <= end_fi
                elif v_idx == start_vi:           in_range = pos >= start_fi
                elif v_idx == end_vi:             in_range = pos <= end_fi
                else:                             in_range = True
                if in_range: redact_frame_count += 1

                if count == 1 and redact_frame_count == 1:
                    tracker_success = csrt_tracker.init(f, bbox_init); bbox = bbox_init
                elif redact_frame_count <= total_redact_frames and not end_tracker:
                    tracker_success, bbox = csrt_tracker.update(f)

                if 1 <= redact_frame_count <= total_redact_frames and tracker_success and not end_tracker:
                    x1 = min(max(0, int(bbox[0])), fw)
                    y1 = min(max(0, int(bbox[1])), fh)
                    x2 = min(max(0, int(x1+bbox[2])), fw)
                    y2 = min(max(0, int(y1+bbox[3])), fh)
                    if in_range: f[y1:y2, x1:x2] = 0

                if redact_frame_count == total_redact_frames: end_tracker = True
                out4.write(f); out7.write(cv2.resize(f, (1280, 720)))
            out4.release(); out7.release(); in_v.release()
            shutil.move(f"temp_dir/redact/4K/video_{v_idx+1}-tmp.mp4",
                        f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
            self.video_chunks[v_idx].release()
            shutil.move(f"temp_dir/redact/720p/video_{v_idx+1}-tmp.mp4",
                        f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
            self.video_chunks[v_idx] = cv2.VideoCapture(f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
        self.log("Finished tracker redaction.")

    def reset_with_raw(self):
        start_frame_num, end_frame_num = self._get_frame_range()
        if start_frame_num is None: return
        if not self._ensure_chunks(): return
        fpvc     = self.frames_per_video_chunk
        start_vi = (start_frame_num-1)//fpvc; start_fi = (start_frame_num-1)%fpvc
        end_vi   = (end_frame_num  -1)//fpvc; end_fi   = (end_frame_num  -1)%fpvc
        self.log(f"Reset Raw: frames {start_frame_num}–{end_frame_num}…")
        if not os.path.exists("temp_dir"):
            self.log("Video chunks folder not found."); return
        for v_idx in range(start_vi, end_vi+1):
            self.log(f"  chunk {v_idx+1}…"); QApplication.processEvents()
            in_v    = cv2.VideoCapture(f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
            reset_v = cv2.VideoCapture(f"temp_dir/raw/4K/video_{v_idx+1}.mp4")
            fps_v   = in_v.get(cv2.CAP_PROP_FPS)
            fw, fh  = int(in_v.get(cv2.CAP_PROP_FRAME_WIDTH)), int(in_v.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
            out4    = cv2.VideoWriter(f"temp_dir/redact/4K/video_{v_idx+1}-tmp.mp4",  fourcc, fps_v, (fw, fh))
            out7    = cv2.VideoWriter(f"temp_dir/redact/720p/video_{v_idx+1}-tmp.mp4", fourcc, fps_v, (1280,720))
            while True:
                ret, f = in_v.read(); _, rf = reset_v.read()
                if not ret: break
                pos = in_v.get(cv2.CAP_PROP_POS_FRAMES) - 1
                if   v_idx == start_vi == end_vi: do = start_fi <= pos <= end_fi
                elif v_idx == start_vi:           do = pos >= start_fi
                elif v_idx == end_vi:             do = pos <= end_fi
                else:                             do = True
                if do: f = rf
                out4.write(f); out7.write(cv2.resize(f, (1280, 720)))
            out4.release(); out7.release(); in_v.release(); reset_v.release()
            shutil.move(f"temp_dir/redact/4K/video_{v_idx+1}-tmp.mp4",
                        f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
            self.video_chunks[v_idx].release()
            shutil.move(f"temp_dir/redact/720p/video_{v_idx+1}-tmp.mp4",
                        f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
            self.video_chunks[v_idx] = cv2.VideoCapture(f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
        self.log("Finished resetting with raw.")

    def reset_with_face_redact(self):
        start_frame_num, end_frame_num = self._get_frame_range()
        if start_frame_num is None: return
        if not self._ensure_chunks(): return
        fpvc     = self.frames_per_video_chunk
        start_vi = (start_frame_num-1)//fpvc; start_fi = (start_frame_num-1)%fpvc
        end_vi   = (end_frame_num  -1)//fpvc; end_fi   = (end_frame_num  -1)%fpvc
        self.log(f"Reset Face: frames {start_frame_num}–{end_frame_num}…")
        if not os.path.exists("temp_dir"):
            self.log("Video chunks folder not found."); return
        for v_idx in range(start_vi, end_vi+1):
            self.log(f"  chunk {v_idx+1}…"); QApplication.processEvents()
            in_v    = cv2.VideoCapture(f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
            reset_v = cv2.VideoCapture(f"temp_dir/face/4K/video_{v_idx+1}.mp4")
            fps_v   = in_v.get(cv2.CAP_PROP_FPS)
            fw, fh  = int(in_v.get(cv2.CAP_PROP_FRAME_WIDTH)), int(in_v.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
            out4    = cv2.VideoWriter(f"temp_dir/redact/4K/video_{v_idx+1}-tmp.mp4",  fourcc, fps_v, (fw, fh))
            out7    = cv2.VideoWriter(f"temp_dir/redact/720p/video_{v_idx+1}-tmp.mp4", fourcc, fps_v, (1280,720))
            while True:
                ret, f = in_v.read(); _, rf = reset_v.read()
                if not ret: break
                pos = in_v.get(cv2.CAP_PROP_POS_FRAMES) - 1
                if   v_idx == start_vi == end_vi: do = start_fi <= pos <= end_fi
                elif v_idx == start_vi:           do = pos >= start_fi
                elif v_idx == end_vi:             do = pos <= end_fi
                else:                             do = True
                if do: f = rf
                out4.write(f); out7.write(cv2.resize(f, (1280, 720)))
            out4.release(); out7.release(); in_v.release(); reset_v.release()
            shutil.move(f"temp_dir/redact/4K/video_{v_idx+1}-tmp.mp4",
                        f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
            self.video_chunks[v_idx].release()
            shutil.move(f"temp_dir/redact/720p/video_{v_idx+1}-tmp.mp4",
                        f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
            self.video_chunks[v_idx] = cv2.VideoCapture(f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
        self.log("Finished resetting with face redact.")

    # ------------------------------------------------------------------ #
    #  Face redaction  (from main_qt.py — lazy YOLO load)
    # ------------------------------------------------------------------ #

    def face_redaction_fn(self):
        if not self.feeds:
            self.log("No feeds loaded."); return
        if os.path.exists("temp_dir_face"):
            self.log("'./temp_dir_face' already exists. Delete it first."); return

        if self._yolo_model is None:
            from ultralytics import YOLO
            self._yolo_model = YOLO("yolov11l-face.pt")

        path  = self.feeds[0].file_path
        cap   = cv2.VideoCapture(path)
        fps_f = cap.get(cv2.CAP_PROP_FPS)
        fw    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        conf  = float(self.conf_box.currentText())
        batch = int(self.batch_box.currentText())

        self.log(f"Face redaction: {path}  conf={conf}  batch={batch}")
        os.makedirs("temp_dir_face")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out    = cv2.VideoWriter("temp_dir_face/video_face.mp4", fourcc, fps_f, (fw, fh))

        f_count, t1, batch_frames = 0, time.time(), []
        while True:
            ret, frame = cap.read()
            if (not ret) and not batch_frames: break
            if ret: f_count += 1; batch_frames.append(frame)
            if len(batch_frames) == batch or ((not ret) and batch_frames):
                results = self._yolo_model(batch_frames, verbose=False, conf=conf)
                for fi, bf in enumerate(batch_frames):
                    for cls, box in zip(results[fi].boxes.cls.cpu().numpy(),
                                        results[fi].boxes.xyxy.cpu().numpy()):
                        if int(cls) == 0:
                            x1, y1, x2, y2 = map(int, box)
                            bf[y1:y2, x1:x2] = 0
                    out.write(bf)
                if f_count % (batch * 4) == 0 or (not ret):
                    self.log(f"  {f_count}/{total} frames  {f_count/(time.time()-t1):.1f} fps")
                    QApplication.processEvents()
                batch_frames = []
        out.release(); cap.release()
        self.log("Face redaction complete.")

    # ------------------------------------------------------------------ #
    #  Export  (from main.py)
    # ------------------------------------------------------------------ #

    def export_fn(self):
        """Top-bar export."""
        if not self.feeds: self.log("No feeds loaded."); return
        if len(self.feeds) == 1:
            self._export_feed(0)
        else:
            from PyQt6.QtWidgets import QInputDialog
            names = [f"Feed {f.feed_id+1}: {f.label}" for f in self.feeds]
            choice, ok = QInputDialog.getItem(self,"Export","Select feed:",names,0,False)
            if not ok: return
            self._export_feed(self.feeds[names.index(choice)].feed_id)

    # ── Per-feed scrub / sync-mark ──────────────────────────────────────────

    def _on_feed_scrub(self, feed_id: int, frame: int):
        """Seek one feed to a specific frame.

        Lightweight: updates frame number and clock/offset immediately (cheap).
        The expensive decode (cap.set + cap.read) is throttled to ~25fps so
        dragging the slider stays smooth even for 4K H.264 files.

        While a sync is active, non-primary per-feed scrubs are IGNORED —
        the per-feed sliders are also disabled in the UI, but guard here too
        so programmatic seeks (◀/▶ step buttons) can't silently desync feeds.
        """
        feed = next((f for f in self.feeds if f.feed_id==feed_id), None)
        if not feed: return
        self.is_playing = False; self.btn_play.setText("▶")
        frame = max(feed.crop_start_frame, min(frame, self._feed_eff_end(feed)-1))

        # During synced playback, only the primary feed can drive the clock.
        # Redirect a secondary-feed scrub to the primary so all feeds move
        # together instead of that one feed losing its offset.
        if feed_id != 0 and self._sync_locked():
            if self.feeds:
                primary = self.feeds[0]
                # Convert this feed's target frame into primary's frame-space
                local_s = (frame - (feed.crop_start_frame if feed.is_cropped else 0)) / max(feed.fps,1)
                master_s = local_s + feed.offset_s
                prim_start = primary.crop_start_frame if primary.is_cropped else 0
                prim_frame = int(master_s * max(primary.fps,1)) + prim_start + 1
                self._on_feed_scrub(0, prim_frame)
            return

        feed.current_frame_num = frame

        if feed_id == 0:
            self.frame_num    = frame
            self.master_pos_s = self._frame_to_master(frame)
            self._last_tick           = time.time()
            self._last_rendered_frame = -1
            self.scrubber.blockSignals(True)
            self.scrubber.setValue(frame)
            self.scrubber.blockSignals(False)
            if hasattr(self, "lbl_master_time"):
                self.lbl_master_time.setText(
                    f"{FeedState.fmt_time(self.master_pos_s)} / {self.total_dur}")
            self.lbl_time.setText(
                f"{FeedState.fmt_time(self.master_pos_s)} / {self.total_dur}")
        else:
            fps    = feed.fps if feed.fps else 30.0
            s_start = feed.crop_start_frame if feed.is_cropped else 0
            feed.offset_s = self.master_pos_s - (frame - s_start) / fps

        # Throttle the expensive seek+decode to at most every 40ms (~25fps).
        # The slider position and clock update above are instant so the UI
        # stays responsive even while the decode is deferred.
        self._pending_scrub = (feed_id, frame)
        now = time.time()
        if now - getattr(self, '_last_scrub_decode_t', 0) >= 0.04:
            self._do_scrub_decode()
        else:
            if not hasattr(self, '_scrub_timer'):
                self._scrub_timer = QTimer(self)
                self._scrub_timer.setSingleShot(True)
                self._scrub_timer.timeout.connect(self._do_scrub_decode)
            if not self._scrub_timer.isActive():
                self._scrub_timer.start(40)

    def _do_scrub_decode(self):
        """Execute the pending throttled scrub decode."""
        pending = getattr(self, '_pending_scrub', None)
        if not pending:
            return
        feed_id, frame = pending
        self._pending_scrub = None
        self._last_scrub_decode_t = time.time()

        feed = next((f for f in self.feeds if f.feed_id == feed_id), None)
        if not feed:
            return
        try:
            with feed.cap_lock:
                feed.cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ret, img = feed.cap.read()
            if ret and img is not None and feed_id < len(self.feed_canvases):
                self.feed_canvases[feed_id].display_frame(img)
            # Keep the decode-thread's internal "last requested frame" tracker
            # in sync so the next playback tick doesn't immediately re-seek
            # back to an outdated position.
            feed._last_req_frame = frame
            feed.current_frame_num = frame
        except Exception:
            traceback.print_exc()
        if hasattr(self, "_sync_status_layout"):
            self._refresh_sync_panel()

    def _on_feed_sync_mark(self, feed_id: int):
        """Mark this feed's current frame as its sync point."""
        feed = next((f for f in self.feeds if f.feed_id==feed_id), None)
        if not feed: return
        feed.sync_frame = feed.current_frame_num
        ts = FeedState.fmt_time(feed.sync_frame / max(feed.fps,1))
        self.log(f"Feed {feed_id+1} sync marked: frame {feed.sync_frame} ({ts})")
        if feed_id < len(self.feed_canvases):
            self.feed_canvases[feed_id]._update_feed_bar()
        if hasattr(self,"_sync_status_layout"): self._refresh_sync_panel()

    def _feed_eff_end(self, feed):
        if feed.crop_end_frame > 0: return feed.crop_end_frame
        return feed.total_frames

    def _set_sync_point(self):
        """Align all feeds at their marked sync frames and apply crop to viewport."""
        if not self.feeds: self.log("No feeds."); return
        # Use current frame if not explicitly marked
        for feed in self.feeds:
            if feed.sync_frame == 0:
                feed.sync_frame = feed.current_frame_num

        ref_s = self.feeds[0].sync_frame / max(self.feeds[0].fps,1)
        for feed in self.feeds:
            feed.offset_s = feed.sync_frame / max(feed.fps,1) - ref_s

        # Compute shared duration from each feed's sync point to its end
        min_dur_s = min(
            (feed.total_frames - feed.sync_frame) / max(feed.fps,1)
            for feed in self.feeds)

        # Apply crop to each feed's viewport range immediately
        for feed in self.feeds:
            feed.crop_start_frame = feed.sync_frame
            feed.crop_end_frame   = feed.sync_frame + int(min_dur_s * feed.fps)
            feed.is_cropped       = True

        self.is_playing = False
        self.btn_play.setText("▶")

        # Reset playback to start of cropped range
        self.master_pos_s = 0.0
        self.frame_num    = max(1, self.feeds[0].crop_start_frame)
        fps0 = self.feeds[0].fps
        crop_frames = self.feeds[0].crop_end_frame - self.feeds[0].crop_start_frame
        # Block signals so setRange/setValue don't fire _on_scrubber_moved
        # as a side effect — that handler calls _sync_audio_position with
        # intermediate state and also re-seeks the video caps, producing
        # the audible strobe when the user subsequently presses play.
        self.scrubber.blockSignals(True)
        self.scrubber.setRange(self.feeds[0].crop_start_frame,
                               self.feeds[0].crop_end_frame)
        self.scrubber.setValue(self.feeds[0].crop_start_frame)
        self.scrubber.blockSignals(False)
        self.lbl_time.setText(
            f"00:00:00 / {FeedState.fmt_time(min_dur_s)}")

        # Seek all feeds to their crop start and show the first cropped frame.
        # Use cap_lock to serialize with FeedDecodeThread — without this the
        # MSMF backend on Windows asserts when two threads touch the same
        # COM IMFSample pointer concurrently.
        for i, feed in enumerate(self.feeds):
            feed.current_frame_num = feed.crop_start_frame   # keep label in sync
            with feed.cap_lock:
                feed.cap.set(cv2.CAP_PROP_POS_FRAMES, feed.crop_start_frame)
                ret, img = feed.cap.read()
            if ret and i < len(self.feed_canvases):
                self.feed_canvases[i].display_frame(img)
                self.feed_canvases[i]._update_feed_bar()

        # Lock per-feed scrubbers so dragging one feed's slider can't rewrite
        # its offset_s and break the sync — only the master bar moves time now.
        self._set_feed_scrubs_enabled(False)
        # Reset the unlock toggle to locked state
        btn = getattr(self, "_btn_unlock_feeds", None)
        if btn is not None:
            btn.setChecked(False)
            btn.setText("🔓  UNLOCK FEED CONTROLS")
        self._last_tick           = time.time()
        self._last_rendered_frame = -1
        self._update_master_scrubber()

        lines = [f"F{f.feed_id+1}:{f.offset_s:+.2f}s" for f in self.feeds]
        self._sync_result_lbl.setText(
            f"Synced. Duration: {min_dur_s:.1f}s  |  " + "  ".join(lines))
        self._update_crop_preview()
        self._rebuild_sync_offsets()
        self._refresh_sync_panel()
        self.log(f"Sync applied. Viewport cropped to {min_dur_s:.1f}s per feed.")
        self._switch_tab("SYNC")

    def _reset_crop(self):
        """Remove crop — restore full video range in viewport."""
        for feed in self.feeds:
            feed.crop_start_frame = 0
            feed.crop_end_frame   = -1
            feed.sync_frame       = 0
            feed.is_cropped       = False
        if self.feeds:
            feed0 = self.feeds[0]
            self.scrubber.setRange(0, feed0.total_frames)
            self.lbl_time.setText(f"00:00:00 / {FeedState.fmt_time(feed0.duration_s)}")
        for i, canvas in enumerate(self.feed_canvases):
            canvas._update_feed_bar()
        self._crop_preview_lbl.setText("Crop reset.")
        self._sync_result_lbl.setText("")
        # Unlock per-feed scrubbers now that sync is no longer active
        self._set_feed_scrubs_enabled(True)
        # Reset the unlock toggle
        btn = getattr(self, "_btn_unlock_feeds", None)
        if btn is not None:
            btn.setChecked(False)
            btn.setText("🔓  UNLOCK FEED CONTROLS")
        self._last_tick           = time.time()
        self._last_rendered_frame = -1
        self._update_master_scrubber()
        self.log("Crop reset — full video range restored.")

    def _refresh_sync_panel(self):
        if not hasattr(self,"_sync_status_layout"): return
        while self._sync_status_layout.count():
            item = self._sync_status_layout.takeAt(0)
            if item.widget(): item.widget().deleteLater()
        colors = ["#e8ff47","#47d4ff","#ff8c47","#bf47ff"]
        for feed in self.feeds:
            fn    = feed.current_frame_num
            ts    = FeedState.fmt_time(fn/max(feed.fps,1))
            col   = colors[feed.feed_id%4]
            short = feed.label if len(feed.label)<=26 else feed.label[:24]+"..."
            sync_info = (f' <span style="color:#e8ff47">◎{feed.sync_frame}</span>'
                         if feed.sync_frame>0 else "")
            crop_info = (f' <span style="color:#47d4ff">crop:{FeedState.fmt_time(feed.crop_start_frame/max(feed.fps,1))}</span>'
                         if feed.is_cropped else "")
            lbl = QLabel(
                f"<span style='color:{col}'>&#9679;</span> <b>{short}</b>"
                f"{sync_info}{crop_info}<br>"
                f"&nbsp;&nbsp;now: #{fn} ({ts})")
            lbl.setTextFormat(Qt.TextFormat.RichText)
            lbl.setWordWrap(True)
            lbl.setStyleSheet("font-size:10px;padding:2px 0;")
            self._sync_status_layout.addWidget(lbl)

    def _update_crop_preview(self):
        if not self.feeds or not any(f.is_cropped for f in self.feeds):
            self._crop_preview_lbl.setText("No sync point set."); return
        lines = []
        for feed in self.feeds:
            start_s = feed.crop_start_frame/max(feed.fps,1)
            end_s   = feed.crop_end_frame/max(feed.fps,1) if feed.crop_end_frame>0 else feed.duration_s
            short   = feed.label if len(feed.label)<=16 else feed.label[:14]+"..."
            lines.append(f"{short}: {FeedState.fmt_time(start_s)}"
                         f"→{FeedState.fmt_time(end_s)}")
        self._crop_preview_lbl.setText("\n".join(lines))

    def _get_ffmpeg(self):
        global _FFMPEG_PATH
        if _FFMPEG_PATH and os.path.isfile(_FFMPEG_PATH): return _FFMPEG_PATH
        import shutil as _sh
        ff = _sh.which("ffmpeg")
        if ff: _FFMPEG_PATH=ff; return ff
        sd = os.path.dirname(os.path.abspath(__file__))
        for c in [os.path.join(sd,"ffmpeg","bin","ffmpeg.exe"),
                  os.path.join(sd,"ffmpeg.exe"),
                  r"C:fmpeginfmpeg.exe"]:
            if os.path.isfile(c): _FFMPEG_PATH=c; return c
        return None

    def _ffmpeg_cmd(self, *args):
        ff = self._get_ffmpeg()
        if not ff:
            raise FileNotFoundError(
                "ffmpeg not found. Auto-download may have failed.\n"
                "Place ffmpeg.exe next to main_qt.py.")
        return [ff]+list(args)

    def _build_export_cmd(self, feed, out_path: str) -> list | None:
        """Build an ffmpeg export command for one feed.

        Always stream-copies video. If feed.audio_path is set, muxes the WAV
        in as AAC — no separate "Export with Audio" step needed.
        Returns None if ffmpeg is not found.
        """
        try:
            cmd = self._ffmpeg_cmd("-y")
        except FileNotFoundError as e:
            self.log(str(e)); return None

        crop_start_s = round(feed.crop_start_frame / max(feed.fps, 1))                        if feed.crop_start_frame > 0 else 0.0
        crop_dur_s   = ((feed.crop_end_frame - feed.crop_start_frame) / max(feed.fps, 1)
                        if feed.crop_end_frame > 0 else None)

        audio_path = getattr(feed, "audio_path", None)
        has_audio  = bool(audio_path and os.path.exists(audio_path))

        # Video input (with optional seek)
        if crop_start_s > 0:
            cmd += ["-ss", f"{crop_start_s:.1f}"]
        cmd += ["-i", feed.file_path]

        # Audio input (WAV seek matches video seek)
        if has_audio:
            cmd += ["-ss", f"{max(0.0, crop_start_s):.1f}", "-i", audio_path]

        # Duration cap
        if crop_dur_s is not None:
            cmd += ["-t", f"{crop_dur_s:.6f}"]

        # Output mapping
        if has_audio:
            cmd += ["-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", out_path]
        else:
            cmd += ["-c", "copy", out_path]

        return cmd

    def _export_feed(self, feed_id: int):
        feed = next((f for f in self.feeds if f.feed_id == feed_id), None)
        if not feed: return
        out_dir = QFileDialog.getExistingDirectory(self, "Select output folder", "./")
        if not out_dir: return
        base     = os.path.splitext(os.path.basename(feed.file_path))[0]
        out_path = os.path.join(out_dir, base + "_export.mp4")
        # Redaction chunks (feed 0 only, no audio mux in this path)
        if feed_id == 0 and self.num_of_video_chunks and os.path.exists("temp_dir/redact/4K"):
            with open("./temp_dir/videos.txt", "w") as fh:
                for i in range(1, self.num_of_video_chunks + 1):
                    fh.write(f"file 'redact/4K/video_{i}.mp4'\n")
            try:
                subprocess.run(self._ffmpeg_cmd("-y", "-f", "concat", "-safe", "0",
                    "-i", "./temp_dir/videos.txt", "-c", "copy", out_path),
                    check=True, capture_output=True)
                self.log(f"Exported -> {out_path}"); return
            except (FileNotFoundError, subprocess.CalledProcessError) as e:
                self.log(f"Export error: {e}"); return
        # Build cmd — audio muxed in automatically if feed.audio_path is set
        cmd = self._build_export_cmd(feed, out_path)
        if cmd is None: return
        has_audio = bool(getattr(feed, "audio_path", None))
        self.log(f"Exporting {feed.label}" + (" + audio" if has_audio else "") + "…")
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            self.log(f"  -> {out_path}")
        except subprocess.CalledProcessError as e:
            self.log(f"  FAIL: {e.stderr.decode(errors='replace')}")

    def _export_all_cropped(self):
        """Export all feeds — video + assigned audio if any."""
        if not self.feeds: self.log("No feeds loaded."); return
        out_dir = QFileDialog.getExistingDirectory(self, "Select output folder", "./")
        if not out_dir: return
        for feed in self.feeds:
            self._export_feed_to(feed, out_dir)

    def _export_feed_to(self, feed, out_dir):
        """Export one feed to out_dir — audio muxed in if feed.audio_path is set."""
        base     = os.path.splitext(os.path.basename(feed.file_path))[0]
        out_path = os.path.join(out_dir, base + "_export.mp4")
        cmd = self._build_export_cmd(feed, out_path)
        if cmd is None: return
        has_audio = bool(getattr(feed, "audio_path", None))
        self.log(f"Exporting {feed.label}" + (" + audio" if has_audio else "") + "…")
        QApplication.processEvents()
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            self.log(f"  -> {out_path}")
        except subprocess.CalledProcessError as e:
            self.log(f"  FAIL: {e.stderr.decode(errors='replace')}")

    # ------------------------------------------------------------------ #
    #  Sync  (auto-sync + OCR from main_qt.py, unchanged)
    # ------------------------------------------------------------------ #

    def _apply_offsets(self):
        for feed, spin in zip(self.feeds, self._offset_spins):
            feed.offset_s = spin.value()
        self.log("Offsets applied.")

    def _auto_sync(self):
        if len(self.feeds) < 2:
            self.log("Auto-sync: need at least 2 feeds loaded."); return
        self.log("--- Auto-sync: extracting timestamps from frames ---")
        self._switch_tab("LOG")

        start_times = {}
        for feed in self.feeds:
            self.log(f"Scanning {feed.label}…")
            QApplication.processEvents()
            dt = self._sample_timestamps(feed)
            if dt is None:
                self.log(f"  WARNING: could not read timestamp from {feed.label}.")
            start_times[feed.feed_id] = dt

        ref_dt = start_times.get(0)
        if ref_dt is None:
            self.log("Could not read timestamp from primary feed. Aborted."); return
        self.log(f"Primary ({self.feeds[0].label}) start: {ref_dt}")

        for feed in self.feeds:
            dt = start_times.get(feed.feed_id)
            if dt is not None:
                feed._known_start = dt
        self._recompute_relative_offsets()
        self.log("Auto-sync complete.")
        self._switch_tab("SYNC")

    def _recompute_relative_offsets(self):
        from datetime import timedelta
        if not self.feeds: return
        ref = getattr(self.feeds[0], "_known_start", None)
        if ref is None: return
        for feed in self.feeds:
            t = getattr(feed, "_known_start", None)
            if t is None: continue
            raw_offset = (t - ref).total_seconds()
            if abs(raw_offset) > 86400:
                self.log(f"  WARNING: {feed.label} date likely misread — using primary date.")
                t = t.replace(year=ref.year, month=ref.month, day=ref.day)
                feed._known_start = t
                raw_offset = (t - ref).total_seconds()
            feed.offset_s = raw_offset
            self.log(f"  {feed.label} offset = {feed.offset_s:+.1f}s")
        for feed, spin in zip(self.feeds, self._offset_spins):
            spin.setValue(feed.offset_s)

    def _extract_timestamp_from_frame(self, frame_bgr):
        import re
        from datetime import datetime
        try:
            import pytesseract
        except ImportError:
            self.log("pytesseract not installed. Run: pip install pytesseract"); return None

        h, w = frame_bgr.shape[:2]
        crops = [
            frame_bgr[0:int(h*0.06), :], frame_bgr[0:int(h*0.12), :],
            frame_bgr[0:int(h*0.20), :],
            frame_bgr[int(h*0.25):int(h*0.50), int(w*0.1):int(w*0.9)],
            frame_bgr[int(h*0.80):h, :], frame_bgr[int(h*0.88):h, :],
            frame_bgr[0:int(h*0.10), 0:int(w*0.50)],
            frame_bgr[0:int(h*0.10), int(w*0.50):],
            frame_bgr[int(h*0.90):h, 0:int(w*0.50)],
            frame_bgr[int(h*0.90):h, int(w*0.50):],
        ]
        patterns = [
            (r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}:\d{2}:\d{2})\s*(am|pm|AM|PM)",
             ["%d/%m/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M:%S %p"]),
            (r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}:\d{2}:\d{2})",
             ["%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"]),
            (r"(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})", ["%Y-%m-%d %H:%M:%S"]),
        ]
        def _try_ocr(img):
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
                            except ValueError: pass
            return None

        for crop in crops:
            if crop.size == 0 or crop.shape[0] < 2: continue
            scale   = max(1, min(8, 120 // max(crop.shape[0], 1)))
            crop_up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            gray    = cv2.cvtColor(crop_up, cv2.COLOR_BGR2GRAY)
            _, th   = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
            _, tl   = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
            _, ti   = cv2.threshold(gray,  80, 255, cv2.THRESH_BINARY_INV)
            ad      = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY, 31, 10)
            for img in [th, tl, ti, ad, gray]:
                dt = _try_ocr(img)
                if dt is not None: return dt
        return None

    def _sample_timestamps(self, feed, n_frames=5):
        from datetime import timedelta
        for sec in [0, 1, 2, 3, 5, 8, 10, 15, 20]:
            frame_idx = int(sec * feed.fps)
            if frame_idx >= feed.total_frames: break
            with feed.cap_lock:
                feed.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = feed.cap.read()
            if not ret: continue
            dt = self._extract_timestamp_from_frame(frame)
            if dt is not None:
                dt_at_zero = dt - timedelta(seconds=sec)
                self.log(f"  [{feed.label}] frame@{sec}s → {dt}  (start≈{dt_at_zero})")
                with feed.cap_lock:
                    feed.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return dt_at_zero
        with feed.cap_lock:
            feed.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return None


    # ------------------------------------------------------------------ #
    #  Audio Sync
    # ------------------------------------------------------------------ #

    def _auto_extract_audio(self, feed):
        """Start audio extraction in a background thread (non-blocking)."""
        ff = self._get_ffmpeg()
        if not ff:
            return
        self._decode_pool.submit(self._do_extract_audio, feed, ff)

    def _do_extract_audio(self, feed, ff):
        """Background worker: probe for audio stream and extract to temp .wav.

        Runs in ThreadPoolExecutor — must NOT call any Qt widget methods
        directly.  Use self._log_signal / self._audio_done_signal instead.
        """
        feed_id = feed.feed_id
        try:
            result = subprocess.run(
                [ff, "-i", feed.file_path, "-hide_banner"],
                capture_output=True, text=True, timeout=10)
            if "Audio:" not in result.stderr:
                self._log_signal.emit(
                    f"Feed {feed_id+1}: no audio track in video")
                return
        except Exception:
            return

        tmp_dir = os.path.join(tempfile.gettempdir(), "redact_player_audio")
        os.makedirs(tmp_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(feed.file_path))[0]
        wav_path = os.path.join(tmp_dir, f"{base}_feed{feed_id}.wav")

        try:
            subprocess.run(
                [ff, "-y", "-i", feed.file_path, "-vn",
                 "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "1", wav_path],
                capture_output=True, timeout=300)
            if os.path.isfile(wav_path) and os.path.getsize(wav_path) > 44:
                feed.audio_path = wav_path
                feed._audio_auto_extracted = True
                self._audio_done_signal.emit(feed_id)
        except Exception as e:
            self._log_signal.emit(
                f"Feed {feed_id+1}: audio extraction failed: {e}")

    def _on_audio_extracted(self, feed_id: int):
        """Called on main thread after background audio extraction finishes."""
        feed = next((f for f in self.feeds if f.feed_id == feed_id), None)
        if not feed or not feed.audio_path:
            return
        self.log(f"Feed {feed_id+1}: audio extracted from video")
        if feed_id < len(self.feed_canvases):
            self.feed_canvases[feed_id]._update_audio_indicator()
        # Refresh the audio track combo and (re)load the active source if this
        # feed is the one currently selected.
        self._refresh_audio_track_combo()
        if feed_id == self._audio_current_feed_id:
            self._load_audio_source()

    def _on_feed_audio_load(self, feed_id: int):
        """Open file dialog to load a .wav for a feed (overrides auto-extracted)."""
        path, _ = QFileDialog.getOpenFileName(
            self, f"Select .wav for Feed {feed_id+1}", "./", "WAV files (*.wav)")
        if not path:
            return
        feed = next((f for f in self.feeds if f.feed_id == feed_id), None)
        if feed:
            feed.audio_path = path
            feed._audio_auto_extracted = False
            self.log(f"Feed {feed_id+1} audio: {os.path.basename(path)}")
            if feed_id < len(self.feed_canvases):
                self.feed_canvases[feed_id]._update_audio_indicator()
            self._refresh_audio_track_combo()
            if feed_id == self._audio_current_feed_id:
                self._load_audio_source()

    # ── audio playback (QMediaPlayer, synced to master_pos_s) ──

    # Sentinel for the "Mic" entry in the audio-track combo (feed_ids are ≥0,
    # and -1 is already "None"). When Mic is loaded it is treated as the
    # preferred primary audio track.
    MIC_TRACK_ID = -2

    def _refresh_audio_track_combo(self):
        """Rebuild the audio-track dropdown to match current feeds."""
        combo = getattr(self, "audio_track_combo", None)
        if combo is None:
            return
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("None", -1)
        # Mic.wav, if loaded, is listed first so it reads as the primary source.
        if self._mic_wav_path:
            combo.addItem(
                f"Mic: {os.path.basename(self._mic_wav_path)}",
                self.MIC_TRACK_ID)
        for feed in self.feeds:
            label = f"Feed {feed.feed_id + 1}: {feed.label}"
            if not feed.audio_path:
                label += "  (no audio)"
            combo.addItem(label, feed.feed_id)
        # Restore previous selection if still present
        idx = combo.findData(self._audio_current_feed_id)
        if idx < 0:
            # Fall back: prefer mic if loaded, else primary feed, else None
            if self._mic_wav_path:
                idx = combo.findData(self.MIC_TRACK_ID)
            elif self.feeds:
                idx = combo.findData(0)
            self._audio_current_feed_id = combo.itemData(idx) if idx >= 0 else -1
        combo.setCurrentIndex(max(0, idx))
        combo.blockSignals(False)

    def _on_audio_track_changed(self, idx: int):
        if not hasattr(self, "audio_track_combo"):
            return
        feed_id = self.audio_track_combo.itemData(idx)
        if feed_id is None:
            feed_id = -1
        self._audio_current_feed_id = int(feed_id)
        self._load_audio_source()

    def _load_audio_source(self):
        """Point the QMediaPlayer at the currently selected audio source
        (a feed's audio_path, or the standalone Mic.wav)."""
        if self._audio_player is None:
            return
        fid = self._audio_current_feed_id
        if fid == self.MIC_TRACK_ID:
            src = self._mic_wav_path
        else:
            feed = next((f for f in self.feeds if f.feed_id == fid), None)
            src = feed.audio_path if feed else None
        if src == self._audio_current_source:
            return
        self._audio_current_source = src
        if src and os.path.isfile(src):
            self._audio_player.setSource(QUrl.fromLocalFile(os.path.abspath(src)))
            self._sync_audio_position()
            if self.is_playing:
                self._audio_player.play()
        else:
            self._audio_player.stop()
            self._audio_player.setSource(QUrl())

    def _audio_feed_time_s(self) -> float | None:
        """Position (seconds) within the active audio file that matches the
        current master playback time. Returns None if no active source."""
        fid = self._audio_current_feed_id
        if fid == self.MIC_TRACK_ID:
            mic_offset = getattr(self, "_mic_audio_offset_s", 0.0)
            ref_start = 0.0
            if self.feeds and self.feeds[0].is_cropped and self.feeds[0].fps:
                ref_start = self.feeds[0].crop_start_frame / self.feeds[0].fps
            pos = self.master_pos_s + ref_start - mic_offset
            if pos < 0:
                return None
            return pos
        feed = next((f for f in self.feeds if f.feed_id == fid), None)
        if feed is None:
            return None
        fps = feed.fps or 30.0
        if fid == 0:
            # Primary: master_pos_s is already in primary-video time, but the
            # scrubber range starts at crop_start, so add crop_start offset.
            base = (feed.crop_start_frame / fps) if feed.is_cropped else 0.0
            return max(0.0, self.master_pos_s + base)
        # Secondary feed: apply its sync offset so playback stays in lockstep.
        local = self.master_pos_s - feed.offset_s
        if feed.is_cropped:
            local += feed.crop_start_frame / fps
        return max(0.0, local)

    def _sync_audio_position(self):
        """Seek the audio player to match the current video position."""
        if self._audio_player is None or not self._audio_current_source:
            return
        t = self._audio_feed_time_s()
        if t is None:
            if (self._audio_player.playbackState()
                    == QMediaPlayer.PlaybackState.PlayingState):
                self._audio_player.pause()
            return
        try:
            self._audio_player.setPosition(int(t * 1000))
        except Exception:
            traceback.print_exc()

    def _audio_play(self):
        if self._audio_player is None or not self._audio_current_source:
            return
        t = self._audio_feed_time_s()
        if t is None:
            return
        try:
            self._audio_player.setPosition(int(t * 1000))
            self._audio_player.setPlaybackRate(float(self.playback_speed))
            self._audio_player.play()
        except Exception:
            traceback.print_exc()

    def _audio_pause(self):
        if self._audio_player is None:
            return
        try:
            self._audio_player.pause()
        except Exception:
            traceback.print_exc()

    def _audio_maybe_resync(self):
        """Called each tick during playback: re-seek if audio drifts beyond
        the threshold (e.g. after a hiccup or speed change)."""
        if self._audio_player is None or not self._audio_current_source:
            return
        t = self._audio_feed_time_s()
        playing = (self._audio_player.playbackState()
                   == QMediaPlayer.PlaybackState.PlayingState)
        if t is None:
            if playing:
                self._audio_player.pause()
            return
        if not playing and self.is_playing:
            self._audio_player.setPosition(int(t * 1000))
            self._audio_player.play()
            return
        if not playing:
            return
        cur = self._audio_player.position() / 1000.0
        if abs(cur - t) > self._audio_resync_threshold_s:
            try:
                self._audio_player.setPosition(int(t * 1000))
            except Exception:
                traceback.print_exc()

    def _load_mic_wav(self):
        """Open file dialog to load the standalone mic .wav."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Mic.wav", "./", "WAV files (*.wav)")
        if not path:
            return
        self._mic_wav_path = path
        self._mic_path_lbl.setText(os.path.basename(path))
        self.log(f"Mic audio: {path}")
        # When Mic.wav is loaded, promote it to the primary playback source so
        # the user hears the dedicated mic track instead of whichever feed's
        # embedded audio was previously active.
        self._audio_current_feed_id = self.MIC_TRACK_ID
        self._refresh_audio_track_combo()
        self._load_audio_source()

    def _find_alert_time(self, wav_path: str, search_minutes: float = 5.0):
        """
        Find the alert trigger event in a .wav file.
        Loads only the first search_minutes, computes RMS energy envelope,
        and returns the time in seconds of the first major energy spike.
        Returns None if no spike found.
        """
        import wave
        try:
            import numpy as np
        except ImportError:
            self.log("numpy not found — run: pip install numpy"); return None

        try:
            with wave.open(wav_path, "rb") as wf:
                sr         = wf.getframerate()
                n_ch       = wf.getnchannels()
                samp_w     = wf.getsampwidth()
                max_frames = int(sr * search_minutes * 60)
                n_frames   = min(wf.getnframes(), max_frames)
                raw        = wf.readframes(n_frames)
        except Exception as e:
            self.log(f"  Could not open {os.path.basename(wav_path)}: {e}")
            return None

        fmt = {1: "b", 2: "h", 4: "i"}.get(samp_w)
        if fmt is None:
            self.log(f"  Unsupported sample width {samp_w}"); return None

        n_samples = len(raw) // (samp_w * n_ch)
        samples   = np.frombuffer(raw, dtype=np.dtype(f"<{fmt}")).astype(np.float32)
        if n_ch > 1:
            samples = samples[:n_samples * n_ch].reshape(-1, n_ch).mean(axis=1)
        else:
            samples = samples[:n_samples]

        peak = np.max(np.abs(samples))
        if peak > 0:
            samples /= peak

        # RMS energy envelope with ~50ms windows
        win    = max(1, int(sr * 0.05))
        pad    = (win - len(samples) % win) % win
        padded = np.concatenate([samples, np.zeros(pad)])
        frames = padded.reshape(-1, win)
        rms    = np.sqrt(np.mean(frames ** 2, axis=1))

        # Find first window at 90% of max energy (the alert spike)
        threshold = 0.90 * rms.max()
        hits      = np.where(rms >= threshold)[0]
        if len(hits) == 0:
            threshold = 0.70 * rms.max()
            hits      = np.where(rms >= threshold)[0]
        if len(hits) == 0:
            return None

        return float(hits[0] * win) / sr

    def _load_audio_mono(self, wav_path: str, target_sr: int = 8000,
                         max_seconds: float = 600.0):
        """
        Load a WAV file, mix to mono float32, and downsample to target_sr.
        Only the first max_seconds of audio is loaded to keep memory use low.
        Returns (samples_float32, target_sr) or None on error.
        """
        import wave
        try:
            import numpy as np
        except ImportError:
            return None
        try:
            with wave.open(wav_path, "rb") as wf:
                sr      = wf.getframerate()
                n_ch    = wf.getnchannels()
                samp_w  = wf.getsampwidth()
                n_max   = int(sr * max_seconds)
                n_read  = min(wf.getnframes(), n_max)
                raw     = wf.readframes(n_read)
        except Exception as e:
            self.log(f"  Cannot open {os.path.basename(wav_path)}: {e}")
            return None

        fmt = {1: "b", 2: "h", 4: "i"}.get(samp_w)
        if fmt is None:
            self.log(f"  Unsupported sample width {samp_w} in {os.path.basename(wav_path)}")
            return None

        n_samp  = len(raw) // (samp_w * n_ch)
        samples = np.frombuffer(raw, dtype=np.dtype(f"<{fmt}")).astype(np.float32)
        if n_ch > 1:
            samples = samples[: n_samp * n_ch].reshape(-1, n_ch).mean(axis=1)
        else:
            samples = samples[:n_samp]

        # Downsample via linear interpolation (cheap, good enough for sync)
        if sr != target_sr:
            n_out   = max(1, int(len(samples) * target_sr / sr))
            samples = np.interp(
                np.linspace(0, len(samples) - 1, n_out),
                np.arange(len(samples)),
                samples,
            ).astype(np.float32)

        return samples, target_sr

    def _find_siren_onset(self, samples: "np.ndarray", sr: int) -> "float | None":
        """
        Return the onset time (seconds) of the first prominent, sustained audio
        event (the siren).  Uses the energy-derivative method: find the first
        large, sustained *rise* in RMS energy rather than an absolute level.

        Returns None if no clear onset is found.
        """
        import numpy as np
        WIN_S   = 0.10   # 100 ms RMS windows
        MIN_S   = 1.0    # minimum sustained duration to count as siren

        win    = max(1, int(sr * WIN_S))
        n_wins = len(samples) // win
        if n_wins < 4:
            return None

        frames = samples[:n_wins * win].reshape(n_wins, win)
        rms    = np.sqrt(np.mean(frames ** 2, axis=1))
        peak   = rms.max()
        if peak == 0:
            return None

        # ── Derivative approach: find the first large sustained energy rise ──
        # Smooth the RMS envelope with a 0.5 s moving average to avoid false
        # triggers from short transients (coughs, clicks, bumps).
        smooth_wins = max(1, int(0.5 / WIN_S))
        kernel      = np.ones(smooth_wins) / smooth_wins
        rms_smooth  = np.convolve(rms, kernel, mode="valid")

        # Compute forward difference (energy rise per window)
        diff = np.diff(rms_smooth)
        if len(diff) == 0:
            return None

        # Threshold: first point where the derivative exceeds 30 % of the max
        # derivative — i.e. the first big energy jump, not a gentle fade-in.
        max_diff  = diff.max()
        if max_diff <= 0:
            return None
        threshold = 0.30 * max_diff

        # Also require absolute level to be at least 20 % of peak afterwards
        # (so we don't flag a small bump in an otherwise silent file).
        abs_thresh = 0.20 * peak
        min_wins_s = max(1, round(MIN_S / WIN_S))

        for i, d in enumerate(diff):
            if d >= threshold:
                # Check that energy stays above abs_thresh for min_wins_s
                start = i + smooth_wins // 2   # map back to original rms index
                if start + min_wins_s > len(rms):
                    continue
                if all(rms[start + j] >= abs_thresh for j in range(min_wins_s)):
                    return float(start * win) / sr

        return None

    def _xcorr_offset(self, ref: "np.ndarray", tgt: "np.ndarray",
                      sr: int, max_offset_s: float = 600.0,
                      phat: bool = False):
        """
        Find the time by which *tgt* is delayed relative to *ref*.

        When *phat* is True uses GCC-PHAT (Generalized Cross-Correlation
        with Phase Transform) which whitens the spectrum so that no single
        frequency (e.g. a periodic siren) can dominate.  This produces a
        sharp impulse at the true lag and is the standard algorithm for
        Time Difference of Arrival (TDOA) estimation.

        Returns (offset_s, confidence):
          offset_s > 0  →  tgt started later than ref
          offset_s < 0  →  tgt started earlier than ref
          confidence    ∈ [0, 1]; higher → more reliable
        """
        import numpy as np

        max_lag = min(int(max_offset_s * sr), max(len(ref), len(tgt)))

        # Zero-mean + RMS-normalise each signal for amplitude-agnostic correlation
        def prep(x: "np.ndarray") -> "np.ndarray":
            x = x - x.mean()
            rms = float(np.sqrt(np.mean(x ** 2)))
            return x / (rms + 1e-9)

        ref_p = prep(ref)
        tgt_p = prep(tgt)

        # FFT length — next power of two large enough for full correlation
        n     = len(ref_p) + len(tgt_p)
        n_fft = 1 << (n - 1).bit_length()

        R = np.fft.rfft(ref_p, n=n_fft)
        T = np.fft.rfft(tgt_p, n=n_fft)
        cross_spec = R * np.conj(T)

        if phat:
            # GCC-PHAT: normalise by magnitude → only phase information survives.
            # This prevents any single frequency (like a periodic siren) from
            # dominating and produces a sharp peak at the true lag.
            mag = np.abs(cross_spec)
            cross_spec = cross_spec / (mag + 1e-10)

        corr = np.fft.irfft(cross_spec)

        # Build a view centred at lag=0: indices cover −max_lag … +max_lag
        # corr[k]         → lag +k  (tgt delayed by k samples)
        # corr[n_fft − k] → lag −k  (tgt advanced by k samples)
        neg_half = corr[n_fft - max_lag :]        # lags −max_lag … −1
        pos_half = corr[: max_lag + 1]            # lags  0 … +max_lag
        centered = np.concatenate([neg_half, pos_half])

        peak_idx    = int(np.argmax(np.abs(centered)))
        lag_samples = peak_idx - max_lag           # signed lag in samples

        # Confidence: peak-to-mean ratio normalised to [0, 1].
        # PHAT produces a sharp spike at the true lag so peak >> mean.
        # Use a log scale so the score is intuitive and independent of
        # window size:  ratio=1 (flat noise) → 0.0
        #               ratio=3               → 0.50
        #               ratio=10              → 0.70
        #               ratio=100             → 0.85
        import math as _math
        abs_centered = np.abs(centered)
        peak_val   = float(abs_centered[peak_idx])
        mean_val   = float(abs_centered.mean()) + 1e-12
        ratio      = peak_val / mean_val
        confidence = max(0.0, min(1.0, 1.0 - 1.0 / _math.log2(ratio + 1.0)))

        # offset_s > 0 → tgt started later than ref (tgt lags ref)
        # Derivation: corr[k] = Σ_t ref[t]·tgt[t−k].  The peak at k=+d means
        # tgt's content shifted back by d matches ref → tgt leads ref by d samples
        # → tgt started d/sr seconds LATER → positive offset.  No negation needed.
        offset_s = float(lag_samples) / sr
        return offset_s, confidence

    def _audio_sync(self):
        """
        Synchronise all loaded feeds by cross-correlating their audio tracks.

        Strategy
        --------
        1. Load every feed's .wav (and mic.wav if present), downsampled to 8 kHz.
        2. Use Feed 1 (index 0) as the reference waveform.
        3. Cross-correlate each other feed against the reference to obtain the
           time delay: how many seconds later (or earlier) that feed started
           recording the same ambient sound.
        4. Derive the *common* time window where every feed has valid content.
        5. Set each feed's crop_start/crop_end so that playback begins at the
           start of that common window, then zero out offset_s (the crop carries
           all alignment information so the secondary-feed formula stays clean).
        """
        self._switch_tab("LOG")
        self.log("--- Audio sync: cross-correlation ---")
        QApplication.processEvents()

        if not self.feeds:
            self.log("No feeds loaded."); return

        RESAMPLE_HZ = 8000

        # ── 1. load audio ────────────────────────────────────────────────
        feed_audio: dict = {}   # label → (FeedState | None, samples)
        for feed in self.feeds:
            if not feed.audio_path:
                self.log(f"  WARNING: Feed {feed.feed_id+1} ({feed.label}) "
                         "has no .wav — skipping.")
                continue
            self.log(f"  Loading {feed.label}…")
            QApplication.processEvents()
            result = self._load_audio_mono(feed.audio_path, target_sr=RESAMPLE_HZ)
            if result is None:
                continue
            samples, _ = result
            dur_s = len(samples) / RESAMPLE_HZ
            self.log(f"    {dur_s:.1f}s loaded")
            feed_audio[feed.label] = (feed, samples)

        mic_samples = None
        if self._mic_wav_path:
            self.log("  Loading Mic.wav…")
            QApplication.processEvents()
            result = self._load_audio_mono(self._mic_wav_path, target_sr=RESAMPLE_HZ)
            if result:
                mic_samples, _ = result
                self.log(f"    {len(mic_samples)/RESAMPLE_HZ:.1f}s loaded")
        else:
            self.log("  WARNING: Mic.wav not loaded.")

        if not feed_audio:
            self.log("No audio could be loaded."); return

        # ── 2. reference = first feed with audio ─────────────────────────
        ref_label = self.feeds[0].label if self.feeds[0].label in feed_audio else None
        if ref_label is None:
            ref_label = next(iter(feed_audio))
        ref_feed, ref_samples = feed_audio[ref_label]
        ref_dur_s = len(ref_samples) / RESAMPLE_HZ
        self.log(f"  Reference: {ref_label} ({ref_dur_s:.1f}s)")

        # ── 3. GCC-PHAT cross-correlation to find per-feed time offsets ───
        #
        # GCC-PHAT (Generalized Cross-Correlation with Phase Transform) is
        # the standard TDOA algorithm.  It whitens the spectrum so that no
        # single frequency (like a periodic siren) can dominate, producing a
        # sharp impulse at the true lag.
        #
        # We cross-correlate the first 5 minutes of each audio file against
        # the reference.  This focuses on the siren region while including
        # enough audio for reliable correlation.

        SYNC_WINDOW = 5 * 60 * RESAMPLE_HZ   # 5-minute window for correlation

        # Log siren onset times for diagnostic purposes (not used for offsets)
        self.log("  Siren onset detection (diagnostic):")
        for label, (feed, samples) in feed_audio.items():
            t = self._find_siren_onset(samples, RESAMPLE_HZ)
            self.log(f"    {label}: {f'{t:.3f}s' if t is not None else 'not found'}")
        if mic_samples is not None:
            t = self._find_siren_onset(mic_samples, RESAMPLE_HZ)
            self.log(f"    Mic: {f'{t:.3f}s' if t is not None else 'not found'}")

        xcorr_offsets: dict = {ref_label: 0.0}
        result_lines = [f"F{ref_feed.feed_id+1}: 0.000s (ref)"]

        for label, (feed, samples) in feed_audio.items():
            if label == ref_label:
                continue
            self.log(f"  GCC-PHAT: {label} vs {ref_label}…")
            QApplication.processEvents()
            offset_s, conf = self._xcorr_offset(
                ref_samples[:SYNC_WINDOW], samples[:SYNC_WINDOW],
                RESAMPLE_HZ, phat=True)
            self.log(f"    offset {offset_s:+.3f}s  (confidence {conf:.3f})")
            if conf < 0.05:
                self.log("    WARNING: low confidence — result may be unreliable.")
            xcorr_offsets[label] = offset_s
            result_lines.append(
                f"F{feed.feed_id+1}: {offset_s:+.3f}s (conf {conf:.2f})")

        if mic_samples is not None:
            self.log("  GCC-PHAT: Mic.wav vs reference…")
            QApplication.processEvents()
            mic_off, mic_conf = self._xcorr_offset(
                ref_samples[:SYNC_WINDOW], mic_samples[:SYNC_WINDOW],
                RESAMPLE_HZ, phat=True)
            self.log(f"    Mic offset {mic_off:+.3f}s  (confidence {mic_conf:.3f})")
            self._mic_audio_offset_s = mic_off
            result_lines.append(
                f"Mic: {mic_off:+.3f}s (conf {mic_conf:.2f})")

        # ── 4. common time window (in master / reference clock seconds) ───
        # Feed N has content for master_pos_s in [offset_N, offset_N + dur_N].
        # Use the video's actual duration (not the possibly-capped audio length).
        feed_windows = []
        for label, (feed, samples) in feed_audio.items():
            off   = xcorr_offsets[label]
            dur   = feed.duration_s          # video duration, not capped audio length
            feed_windows.append((off, off + dur, feed))

        common_start_s = max(w[0] for w in feed_windows)   # latest start
        common_end_s   = min(w[1] for w in feed_windows)   # earliest end
        common_start_s = max(0.0, common_start_s)

        if common_end_s <= common_start_s:
            self.log("ERROR: feeds have no overlapping audio content."); return

        common_dur_s = common_end_s - common_start_s
        self.log(f"  Common window: {common_start_s:.3f}s → {common_end_s:.3f}s "
                 f"({common_dur_s:.1f}s)")

        # ── 5. apply crop; zero offset_s (crop carries all alignment) ────
        #
        # For each feed, the common window starts at (common_start_s − offset_N)
        # seconds into that feed's own recording.  We set crop_start/end to those
        # positions and set offset_s = 0 so the standard playback formula
        #   target_frame = int(master_pos_s * fps) + crop_start
        # produces perfectly aligned frames across all feeds.
        synced_feeds = []
        for label, (feed, _) in feed_audio.items():
            off           = xcorr_offsets[label]
            feed_start_s  = common_start_s - off   # ≥ 0 by construction
            feed_end_s    = common_end_s   - off

            feed.crop_start_frame = max(0, int(feed_start_s * feed.fps))
            feed.crop_end_frame   = min(feed.total_frames,
                                        int(feed_end_s   * feed.fps))
            feed.is_cropped       = True
            feed.offset_s         = 0.0
            feed.audio_offset_s   = off             # kept for audio export math
            feed.sync_frame       = feed.crop_start_frame
            synced_feeds.append(feed)

        # Update spinner widgets (all offsets are now 0)
        for feed, spin in zip(self.feeds, self._offset_spins):
            spin.setValue(feed.offset_s)

        # Reset master clock to beginning of the common window
        self.master_pos_s = 0.0
        self.frame_num    = max(1, self.feeds[0].crop_start_frame)
        self.scrubber.blockSignals(True)
        self.scrubber.setRange(self.feeds[0].crop_start_frame,
                               self.feeds[0].crop_end_frame)
        self.scrubber.setValue(self.feeds[0].crop_start_frame)
        self.scrubber.blockSignals(False)
        self.lbl_time.setText(f"00:00:00 / {FeedState.fmt_time(common_dur_s)}")

        # Seek every synced feed to its crop start and refresh its canvas
        for i, feed in enumerate(self.feeds):
            if not feed.is_cropped:
                continue
            feed.current_frame_num = feed.crop_start_frame
            with feed.cap_lock:
                feed.cap.set(cv2.CAP_PROP_POS_FRAMES, feed.crop_start_frame)
                ret, img = feed.cap.read()
            if ret and i < len(self.feed_canvases):
                self.feed_canvases[i].display_frame(img)
                self.feed_canvases[i]._update_feed_bar()

        self._update_crop_preview()
        self._rebuild_sync_offsets()
        self._refresh_sync_panel()

        self._audio_result_lbl.setText(
            "Audio synced via cross-correlation.  " + "  ".join(result_lines))
        self.log(f"Audio sync complete. Common window: {common_dur_s:.1f}s")
        self._switch_tab("SYNC")

    def _export_all_with_audio(self):
        """Export all feeds as .mp4 with aligned wav, plus trimmed mic wav."""
        if not self.feeds:
            self.log("No feeds loaded."); return
        out_dir = QFileDialog.getExistingDirectory(self, "Select output folder", "./")
        if not out_dir: return

        for feed in self.feeds:
            self._export_feed_with_audio(feed, out_dir)
        if self._mic_wav_path:
            self._export_mic_wav(out_dir)
        self.log("All exports complete.")

    def _export_feed_with_audio(self, feed, out_dir: str):
        """Export one feed as 4K .mp4 with wav muxed in, respecting crop."""
        base     = os.path.splitext(os.path.basename(feed.file_path))[0]
        out_path = os.path.join(out_dir, base + "_synced.mp4")
        try:
            cmd = self._ffmpeg_cmd("-y")
        except FileNotFoundError as e:
            self.log(str(e)); return

        crop_start_s = feed.crop_start_frame / max(feed.fps, 1) if feed.is_cropped else 0.0
        crop_dur_s   = None
        if feed.is_cropped and feed.crop_end_frame > 0:
            crop_dur_s = (feed.crop_end_frame - feed.crop_start_frame) / max(feed.fps, 1)

        if crop_start_s > 0:
            cmd += ["-ss", f"{crop_start_s:.6f}"]
        cmd += ["-i", feed.file_path]

        audio_path   = getattr(feed, "audio_path", None)
        has_audio    = bool(audio_path and os.path.exists(audio_path))

        if has_audio:
            # The feed's WAV is in sync with its own video file, so the correct
            # start position in the WAV is the same as crop_start_s in the video.
            # (audio_offset_s encodes the inter-feed lag, which is already baked
            # into crop_start_frame — adding it here would cancel the crop offset.)
            wav_start = max(0.0, crop_start_s)
            cmd += ["-ss", f"{wav_start:.6f}", "-i", audio_path]

        if crop_dur_s is not None:
            cmd += ["-t", f"{crop_dur_s:.6f}"]

        if has_audio:
            cmd += ["-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", out_path]
        else:
            cmd += ["-c", "copy", out_path]

        self.log(f"Exporting {feed.label} with audio…")
        QApplication.processEvents()
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            self.log(f"  → {out_path}")
        except subprocess.CalledProcessError as e:
            self.log(f"  FAIL: {e.stderr.decode(errors='replace')}")

    def _export_mic_wav(self, out_dir: str):
        """Trim and export the mic .wav aligned to the sync window."""
        if not self._mic_wav_path: return
        base     = os.path.splitext(os.path.basename(self._mic_wav_path))[0]
        out_path = os.path.join(out_dir, base + "_synced.wav")

        mic_offset = getattr(self, "_mic_audio_offset_s", 0.0)
        dur_s      = None
        ref_start  = 0.0
        if self.feeds and self.feeds[0].is_cropped:
            ref_start = self.feeds[0].crop_start_frame / max(self.feeds[0].fps, 1)
            if self.feeds[0].crop_end_frame > 0:
                dur_s = ((self.feeds[0].crop_end_frame - self.feeds[0].crop_start_frame)
                         / max(self.feeds[0].fps, 1))

        # mic_offset > 0 → Mic started later than reference.
        # Mic file position at master_pos = master_pos − mic_offset, so at the
        # start of the common window we seek to ref_start − mic_offset.
        # If mic_offset > ref_start (Mic starts after the common window begins),
        # this goes negative and is clamped to 0 (start from beginning of Mic).
        wav_start = max(0.0, ref_start - mic_offset)
        try:
            cmd = self._ffmpeg_cmd("-y", "-ss", f"{wav_start:.6f}",
                                   "-i", self._mic_wav_path)
            if dur_s:
                cmd += ["-t", f"{dur_s:.6f}"]
            cmd += ["-c", "copy", out_path]
            subprocess.run(cmd, check=True, capture_output=True)
            self.log(f"Mic wav exported → {out_path}")
        except subprocess.CalledProcessError as e:
            self.log(f"Mic export FAIL: {e.stderr.decode(errors='replace')}")

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    def _safe_open_cap(self, path: str):
        """
        Open a cv2.VideoCapture, working around the MSMF limitation that it
        cannot handle Unicode characters or certain special characters in file
        paths (common with CJK filenames on Windows).

        Strategy: attempt to open directly first. If MSMF reports 0x0 (opened
        but unreadable), copy the file to an ASCII temp path and open from there.
        The temp file is tracked in self._temp_files and deleted on closeEvent.
        """
        import tempfile
        if sys.platform == "win32":
            backend = cv2.CAP_MSMF
        elif sys.platform == "darwin":
            backend = cv2.CAP_AVFOUNDATION
        else:
            backend = cv2.CAP_ANY

        cap = cv2.VideoCapture(path, backend)
        if cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_WIDTH) > 0:
            return cap   # opened fine

        # MSMF failed on this path — copy to ASCII temp and retry
        cap.release()
        ext     = os.path.splitext(path)[1] or ".mp4"
        tmpdir  = tempfile.mkdtemp(prefix="rp_")
        tmpfile = os.path.join(tmpdir, "video" + ext)
        self.log(f"  [info] Path contains Unicode/spaces — copying to temp for MSMF…")
        import shutil as _sh
        _sh.copy2(path, tmpfile)
        self._temp_files.append(tmpdir)   # cleaned up on exit
        cap = cv2.VideoCapture(tmpfile, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(tmpfile)
        return cap

    def _set_timer_interval(self, fps: float):
        """Set the playback timer interval so it fires at least once per frame.

        For 30fps  → 16ms  (one tick per frame, timer matches display)
        For 60fps  → 8ms
        For 120fps → 4ms   (fires every 4ms; wall-clock math still governs
                            exactly which frame is shown — no duplicate decodes)
        Minimum is 1ms (OS/Qt lower bound). On Windows, PreciseTimer handles
        anything >= 1ms accurately.
        """
        if not fps or fps <= 0:
            return
        interval = max(1, int(1000.0 / fps))
        self._timer.setInterval(interval)
        self.log(f"Playback timer: {interval}ms / tick  ({fps:.2f}fps video)")

    def _fmt_hms(self, t):
        t = max(0, int(t))
        h, r = divmod(t, 3600)
        m, s = divmod(r, 60)
        return h, m, s

    # ------------------------------------------------------------------ #
    #  Cleanup
    # ------------------------------------------------------------------ #

    def closeEvent(self, event):
        self.is_playing = False
        for t in self._feed_threads.values(): t.stop()
        self._feed_threads.clear()
        for feed in self.feeds:
            feed.release()
        for vc in self.video_chunks:
            vc.release()
        if self.video:
            self.video.release()
        for d in ["temp_dir", "temp_dir_face"]:
            if os.path.exists(d):
                shutil.rmtree(d)
        # Clean up any Unicode-path temp copies
        for tmpdir in self._temp_files:
            if os.path.exists(tmpdir):
                shutil.rmtree(tmpdir, ignore_errors=True)
        event.accept()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = RedactPlayerQt()
    win.show()
    sys.exit(app.exec())