"""
playback.py — Playback engine: play/pause, tick loop, scrubbing, transport.
Mixed into RedactPlayerQt via inheritance.
"""

class PlaybackMixin:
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

