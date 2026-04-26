"""
helpers.py — Safe cap open, timer interval, format helpers, closeEvent.
Mixed into RedactPlayerQt via inheritance.
"""
import os, sys, shutil, tempfile
import cv2
from PyQt6.QtWidgets import QApplication

class HelpersMixin:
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
