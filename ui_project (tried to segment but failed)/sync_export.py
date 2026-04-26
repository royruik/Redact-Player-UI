"""
sync_export.py — Manual sync, crop, ffmpeg export, OCR auto-sync.
Mixed into RedactPlayerQt via inheritance.
"""
import os, subprocess, math
import cv2
from PyQt6.QtWidgets import QFileDialog, QApplication, QInputDialog

class SyncExportMixin:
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
                      r"C:\ffmpeg\bin\ffmpeg.exe"]:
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

