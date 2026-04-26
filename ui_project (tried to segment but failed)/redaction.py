"""
redaction.py — Bounding-box selection, static/tracker/face redaction.
Mixed into RedactPlayerQt via inheritance.
"""
import os, shutil, math, time
import cv2
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore    import Qt

class RedactionMixin:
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

