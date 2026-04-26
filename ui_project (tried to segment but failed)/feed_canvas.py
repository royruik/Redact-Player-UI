"""
feed_canvas.py — GL shaders, stylesheet, ClickSlider, FeedCanvas widget.
"""
from feed_state import FeedState, _USE_GL, cv2, np, sys
from PyQt6.QtWidgets import (
    QWidget, QLabel, QPushButton, QSlider, QHBoxLayout, QVBoxLayout,
    QSizePolicy, QApplication,
)
from PyQt6.QtCore    import Qt, pyqtSignal, QPoint, QRect
from PyQt6.QtGui     import QImage, QPixmap, QPainter, QPen, QColor, QFont

if _USE_GL:
    from PyQt6.QtOpenGLWidgets import QOpenGLWidget
    from PyQt6.QtOpenGL        import QOpenGLShader, QOpenGLShaderProgram
    from OpenGL.GL import (
        glGenTextures, glBindTexture, glTexImage2D, glTexSubImage2D,
        glTexParameteri, glGenBuffers, glBindBuffer, glBufferData,
        glGenVertexArrays, glBindVertexArray, glEnableVertexAttribArray,
        glVertexAttribPointer, glDrawArrays, glViewport,
        glClearColor, glClear, glActiveTexture, glUniform1i, glUniform2f,
        GL_TEXTURE_2D, GL_RGB, GL_BGR, GL_UNSIGNED_BYTE,
        GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER, GL_LINEAR,
        GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE,
        GL_ARRAY_BUFFER, GL_DYNAMIC_DRAW, GL_FLOAT, GL_FALSE,
        GL_TRIANGLE_STRIP, GL_COLOR_BUFFER_BIT, GL_TEXTURE0,
    )
    import ctypes
else:
    QOpenGLWidget = QLabel
    QOpenGLShader = QOpenGLShaderProgram = None
    import ctypes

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
