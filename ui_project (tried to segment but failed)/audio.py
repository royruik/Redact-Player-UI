"""
audio.py — Audio extraction, QMediaPlayer sync, GCC-PHAT cross-correlation,
           audio alert-spike synchronization, audio export.
Mixed into RedactPlayerQt via inheritance.
"""
import os, subprocess
import cv2
from PyQt6.QtWidgets import QFileDialog, QApplication
from PyQt6.QtCore    import Qt

class AudioMixin:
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

