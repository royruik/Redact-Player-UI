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

# ----------------------------------------------------------------------------


# On macOS, skip OpenGL entirely and use a plain QLabel fallback.
# Roy's OpenGL shaders use GLSL 330 core which macOS restricts.
_USE_GL = (sys.platform != "darwin")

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


