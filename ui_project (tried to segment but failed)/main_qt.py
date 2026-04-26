"""
main_qt.py — Entry point.
RedactPlayerQt assembles all mixins and launches the application.
"""
import sys
from PyQt6.QtWidgets import QApplication, QMainWindow
from PyQt6.QtCore    import Qt

from feed_state  import FeedState, FeedDecodeThread, pyqtSignal, QMediaPlayer, QAudioOutput, QTimer, _USE_GL,  QSS, _HAS_QT_MULTIMEDIA
from feed_canvas import FeedCanvas, ClickSlider
from ui_builder  import UIBuilderMixin
from playback    import PlaybackMixin
from redaction   import RedactionMixin
from sync_export import SyncExportMixin
from audio       import AudioMixin
from helpers     import HelpersMixin


class RedactPlayerQt(
    UIBuilderMixin,
    PlaybackMixin,
    RedactionMixin,
    SyncExportMixin,
    AudioMixin,
    HelpersMixin,
    QMainWindow,
):
    """Main application window — behaviour split across mixin modules."""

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


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = RedactPlayerQt()
    win.show()
