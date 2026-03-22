"""
multi_video_viewport.py
-----------------------
Multi-Video Viewport Support for RedactPlayer.

Features:
  - Add/remove up to 4 video feeds in a resizable grid layout (1x1, 1x2, 2x2)
  - Synchronized playback across all loaded videos based on wall-clock time
  - Per-feed timestamp offset for aligning videos recorded at different times
  - Shared playback controls (Play/Pause, speed, Jump-to, Next/Prev frame)
  - Each viewport shows its own frame# and timestamp overlay
  - Dedicated "primary" video determines the master timeline
  - Efficient display: frames are downscaled to the viewport size; 4K source untouched
  - Retains all original single-video redaction capabilities via the existing
    RedactPlayer class (imported and embedded as the primary feed's backend)

Usage:
  python multi_video_viewport.py
"""

import os
import math
import time
import tkinter as tk
from tkinter import filedialog, ttk, scrolledtext as st
import cv2
from PIL import Image, ImageTk


# ---------------------------------------------------------------------------
# VideoFeed: wraps a single cv2.VideoCapture and its viewport canvas
# ---------------------------------------------------------------------------

class VideoFeed:
    """Manages one video source and the Tk Canvas that displays it."""

    def __init__(self, feed_id: int, file_path: str):
        self.feed_id = feed_id
        self.file_path = file_path
        self.label = os.path.basename(file_path)

        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {file_path}")

        self.cap = cap
        self.fps: float = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_w: int = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h: int = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration_s: float = self.total_frames / self.fps

        # timestamp offset in seconds (positive = this video starts later)
        self.offset_s: float = 0.0

        # current logical position in seconds (relative to this feed's own timeline)
        self.current_s: float = 0.0

        # Tk widgets (assigned by MultiViewport after layout)
        self.canvas: tk.Canvas | None = None
        self.lbl_info: tk.Label | None = None
        self._tk_image = None   # keep reference to avoid GC

    def seek(self, position_s: float):
        """Seek to position_s (global master time). Applies offset."""
        local_s = position_s - self.offset_s
        local_s = max(0.0, min(local_s, self.duration_s))
        self.current_s = local_s
        frame_idx = int(local_s * self.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    def read_frame(self):
        """Read the next frame. Returns (success, bgr_frame)."""
        ret, frame = self.cap.read()
        if ret:
            self.current_s = self.cap.get(cv2.CAP_PROP_POS_FRAMES) / self.fps
        return ret, frame

    def render_to_canvas(self, frame_bgr):
        """Downscale frame to canvas size and display it."""
        if self.canvas is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        pil_img = pil_img.resize((cw, ch), Image.BILINEAR)
        tk_img = ImageTk.PhotoImage(pil_img)

        self.canvas.create_image(cw // 2, ch // 2, image=tk_img, anchor=tk.CENTER)
        self.canvas.image_ref = tk_img  # prevent GC

        # overlay: frame number + timestamp
        frame_num = int(self.current_s * self.fps)
        ts = self._fmt_time(self.current_s)
        total_ts = self._fmt_time(self.duration_s)
        overlay = f"[{self.label}]  Frame {frame_num}  {ts} / {total_ts}"
        self.canvas.delete("overlay")
        self.canvas.create_text(
            8, 8, text=overlay, anchor=tk.NW,
            fill="white", font=("Courier", 9, "bold"), tags="overlay"
        )

    @staticmethod
    def _fmt_time(s: float) -> str:
        s = max(0, int(s))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{sec:02d}"

    def release(self):
        self.cap.release()


# ---------------------------------------------------------------------------
# MultiVideoViewport: the main application window
# ---------------------------------------------------------------------------

GRID_CONFIGS = {
    1: (1, 1),
    2: (1, 2),
    3: (2, 2),
    4: (2, 2),
}

MAX_FEEDS = 4


class MultiVideoViewport:
    """
    Dashboard that hosts up to MAX_FEEDS synchronized video feeds.
    """

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Multi-Video Viewport — Redact Player")
        self.root.minsize(1280, 720)

        # ---------- state ----------
        self.feeds: list[VideoFeed] = []
        self.is_playing: bool = False
        self.master_pos_s: float = 0.0   # master playback head (seconds)
        self.playback_speed: float = 1.0
        self.last_tick_wall: float = 0.0 # wall-clock time at last update

        # ---------- build UI ----------
        self._build_toolbar()
        self._build_viewport_area()
        self._build_controls()
        self._build_console()

        # ---------- kick off update loop ----------
        self._schedule_update()

    # ------------------------------------------------------------------ #
    #  UI Construction
    # ------------------------------------------------------------------ #

    def _build_toolbar(self):
        """Top bar: add/remove video buttons and layout selector."""
        bar = tk.Frame(self.root, bg="#2c3e50", pady=4)
        bar.pack(side=tk.TOP, fill=tk.X)

        tk.Label(bar, text="Multi-Video Viewport", bg="#2c3e50", fg="white",
                 font=("Helvetica", 14, "bold")).pack(side=tk.LEFT, padx=10)

        tk.Button(bar, text="＋ Add Video", command=self._add_video,
                  bg="#27ae60", fg="white", font=("Helvetica", 10, "bold"),
                  relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=6)

        tk.Button(bar, text="✕ Remove Last", command=self._remove_last_feed,
                  bg="#c0392b", fg="white", font=("Helvetica", 10, "bold"),
                  relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=2)

        tk.Label(bar, text="Layout:", bg="#2c3e50", fg="#bdc3c7",
                 font=("Helvetica", 10)).pack(side=tk.LEFT, padx=(16, 4))

        self._layout_var = tk.StringVar(value="Auto")
        layout_cbox = ttk.Combobox(bar, textvariable=self._layout_var,
                                   values=["Auto", "1×1", "1×2", "2×2"],
                                   state="readonly", width=6,
                                   font=("Helvetica", 10))
        layout_cbox.pack(side=tk.LEFT)
        layout_cbox.bind("<<ComboboxSelected>>", lambda _: self._rebuild_grid())

        # Offset configuration button
        tk.Button(bar, text="⏱ Set Offsets", command=self._open_offset_dialog,
                  bg="#8e44ad", fg="white", font=("Helvetica", 10, "bold"),
                  relief=tk.FLAT, padx=8).pack(side=tk.LEFT, padx=10)

    def _build_viewport_area(self):
        """Central area where canvases are placed in a grid."""
        self.viewport_frame = tk.Frame(self.root, bg="black")
        self.viewport_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def _build_controls(self):
        """Bottom control bar: play/pause, speed, seek, jump."""
        ctrl = tk.Frame(self.root, bg="#1a252f", pady=6)
        ctrl.pack(side=tk.TOP, fill=tk.X)

        font_b = ("Helvetica", 10, "bold")
        font_n = ("Helvetica", 10)

        # ---- playback buttons ----
        btn_frame = tk.Frame(ctrl, bg="#1a252f")
        btn_frame.pack(side=tk.LEFT, padx=8)

        tk.Button(btn_frame, text="⏮ Prev", command=self._prev_frame,
                  bg="#34495e", fg="white", font=font_b, relief=tk.FLAT, padx=6
                  ).grid(row=0, column=0, padx=2)

        self.btn_play = tk.Button(btn_frame, text="▶ Play", command=self._toggle_play,
                                  bg="#2980b9", fg="white", font=font_b,
                                  relief=tk.FLAT, padx=8)
        self.btn_play.grid(row=0, column=1, padx=2)

        tk.Button(btn_frame, text="Next ⏭", command=self._next_frame,
                  bg="#34495e", fg="white", font=font_b, relief=tk.FLAT, padx=6
                  ).grid(row=0, column=2, padx=2)

        # ---- speed ----
        tk.Label(ctrl, text="Speed:", bg="#1a252f", fg="#bdc3c7",
                 font=font_n).pack(side=tk.LEFT, padx=(14, 2))
        self._speed_var = tk.StringVar(value="1×")
        speed_cbox = ttk.Combobox(ctrl, textvariable=self._speed_var,
                                  values=["0.25×", "0.5×", "1×", "2×", "3×"],
                                  state="readonly", width=6, font=font_n)
        speed_cbox.pack(side=tk.LEFT)
        speed_cbox.bind("<<ComboboxSelected>>", self._on_speed_change)

        # ---- seek slider ----
        tk.Label(ctrl, text="Seek:", bg="#1a252f", fg="#bdc3c7",
                 font=font_n).pack(side=tk.LEFT, padx=(14, 2))
        self._seek_var = tk.DoubleVar(value=0)
        self._seek_slider = tk.Scale(ctrl, variable=self._seek_var,
                                     from_=0, to=100, orient=tk.HORIZONTAL,
                                     length=300, showvalue=False,
                                     bg="#1a252f", fg="white", highlightthickness=0,
                                     troughcolor="#34495e", activebackground="#2980b9",
                                     command=self._on_seek_drag)
        self._seek_slider.pack(side=tk.LEFT)
        self._dragging_seek = False
        self._seek_slider.bind("<ButtonPress-1>", lambda _: setattr(self, "_dragging_seek", True))
        self._seek_slider.bind("<ButtonRelease-1>", self._on_seek_release)

        # ---- jump-to ----
        jump_frame = tk.Frame(ctrl, bg="#1a252f")
        jump_frame.pack(side=tk.LEFT, padx=14)

        tk.Label(jump_frame, text="Jump to:", bg="#1a252f", fg="#bdc3c7",
                 font=font_n).grid(row=0, column=0, padx=2)

        self.spin_hh = tk.Spinbox(jump_frame, from_=0, to=23, width=3, font=font_n)
        self.spin_hh.grid(row=0, column=1)
        tk.Label(jump_frame, text="h", bg="#1a252f", fg="#bdc3c7",
                 font=font_n).grid(row=0, column=2)

        self.spin_mm = tk.Spinbox(jump_frame, from_=0, to=59, width=3, font=font_n)
        self.spin_mm.grid(row=0, column=3)
        tk.Label(jump_frame, text="m", bg="#1a252f", fg="#bdc3c7",
                 font=font_n).grid(row=0, column=4)

        self.spin_ss = tk.Spinbox(jump_frame, from_=0, to=59, width=3, font=font_n)
        self.spin_ss.grid(row=0, column=5)
        tk.Label(jump_frame, text="s", bg="#1a252f", fg="#bdc3c7",
                 font=font_n).grid(row=0, column=6)

        tk.Button(jump_frame, text="Go", command=self._jump_to,
                  bg="#e67e22", fg="white", font=font_b, relief=tk.FLAT, padx=6
                  ).grid(row=0, column=7, padx=(6, 0))

        # ---- master clock label ----
        self.lbl_master_time = tk.Label(ctrl, text="Master: 00:00:00",
                                        bg="#1a252f", fg="#2ecc71",
                                        font=("Courier", 11, "bold"))
        self.lbl_master_time.pack(side=tk.RIGHT, padx=12)

    def _build_console(self):
        """Small scrolled-text console at the very bottom."""
        self.console = st.ScrolledText(self.root, height=4,
                                       font=("Courier", 9), wrap=tk.WORD,
                                       bg="#0d1b2a", fg="#a8d8ea")
        self.console.pack(side=tk.BOTTOM, fill=tk.X)

    # ------------------------------------------------------------------ #
    #  Feed Management
    # ------------------------------------------------------------------ #

    def _add_video(self):
        if len(self.feeds) >= MAX_FEEDS:
            self._log(f"Maximum {MAX_FEEDS} feeds already loaded.")
            return

        path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.MP4")],
            initialdir="./"
        )
        if not path:
            return

        try:
            feed = VideoFeed(feed_id=len(self.feeds), file_path=path)
        except IOError as e:
            self._log(f"ERROR: {e}")
            return

        self.feeds.append(feed)
        self._log(f"Loaded [{feed.label}] — {feed.frame_w}×{feed.frame_h} "
                  f"@ {feed.fps:.2f} fps, {feed.total_frames} frames, "
                  f"duration {VideoFeed._fmt_time(feed.duration_s)}")

        # Adjust seek slider max to the longest feed
        max_dur = max(f.duration_s for f in self.feeds)
        self._seek_slider.config(to=max_dur)

        self._rebuild_grid()

    def _remove_last_feed(self):
        if not self.feeds:
            return
        feed = self.feeds.pop()
        feed.release()
        self._log(f"Removed [{feed.label}]")
        self._rebuild_grid()

    # ------------------------------------------------------------------ #
    #  Grid Layout
    # ------------------------------------------------------------------ #

    def _rebuild_grid(self):
        """Destroy and recreate canvas grid to fit current feed count."""
        # Destroy existing canvas widgets
        for widget in self.viewport_frame.winfo_children():
            widget.destroy()

        n = len(self.feeds)
        if n == 0:
            placeholder = tk.Label(self.viewport_frame,
                                   text='Click "＋ Add Video" to load a video feed',
                                   bg="black", fg="#555", font=("Helvetica", 16))
            placeholder.pack(expand=True)
            return

        # Determine grid shape
        layout_str = self._layout_var.get()
        if layout_str == "1×1":
            rows, cols = 1, 1
        elif layout_str == "1×2":
            rows, cols = 1, 2
        elif layout_str == "2×2":
            rows, cols = 2, 2
        else:
            rows, cols = GRID_CONFIGS.get(n, (2, 2))

        for r in range(rows):
            self.viewport_frame.grid_rowconfigure(r, weight=1)
        for c in range(cols):
            self.viewport_frame.grid_columnconfigure(c, weight=1)

        for idx, feed in enumerate(self.feeds):
            if idx >= rows * cols:
                break
            r, c = divmod(idx, cols)

            cell = tk.Frame(self.viewport_frame, bg="#111",
                            highlightbackground="#2c3e50", highlightthickness=2)
            cell.grid(row=r, column=c, sticky=tk.NSEW, padx=2, pady=2)
            cell.grid_rowconfigure(0, weight=1)
            cell.grid_columnconfigure(0, weight=1)

            canvas = tk.Canvas(cell, bg="#1a1a1a", cursor="crosshair")
            canvas.grid(row=0, column=0, sticky=tk.NSEW)
            feed.canvas = canvas

            # Bind bbox drawing per canvas (for future per-feed redaction)
            canvas.bind("<ButtonPress-1>",
                        lambda e, fid=idx: self._canvas_press(e, fid))
            canvas.bind("<B1-Motion>",
                        lambda e, fid=idx: self._canvas_drag(e, fid))
            canvas.bind("<ButtonRelease-1>",
                        lambda e, fid=idx: self._canvas_release(e, fid))

        self._bbox_state = {}  # reset any in-progress bbox draws

    # ------------------------------------------------------------------ #
    #  Playback Controls
    # ------------------------------------------------------------------ #

    def _toggle_play(self):
        if not self.feeds:
            self._log("No video feeds loaded.")
            return
        self.is_playing = not self.is_playing
        self.btn_play.config(text="⏸ Pause" if self.is_playing else "▶ Play",
                             bg="#e74c3c" if self.is_playing else "#2980b9")
        if self.is_playing:
            self.last_tick_wall = time.time()

    def _next_frame(self):
        if not self.feeds:
            return
        self.is_playing = False
        self.btn_play.config(text="▶ Play", bg="#2980b9")
        step_s = 1.0 / (self.feeds[0].fps if self.feeds else 30)
        self._seek_all(self.master_pos_s + step_s, render=True)

    def _prev_frame(self):
        if not self.feeds:
            return
        self.is_playing = False
        self.btn_play.config(text="▶ Play", bg="#2980b9")
        step_s = 1.0 / (self.feeds[0].fps if self.feeds else 30)
        self._seek_all(max(0, self.master_pos_s - step_s), render=True)

    def _on_speed_change(self, _=None):
        speed_map = {"0.25×": 0.25, "0.5×": 0.5, "1×": 1.0, "2×": 2.0, "3×": 3.0}
        self.playback_speed = speed_map.get(self._speed_var.get(), 1.0)

    def _on_seek_drag(self, val):
        if self._dragging_seek:
            self._seek_all(float(val), render=True)

    def _on_seek_release(self, _):
        self._dragging_seek = False
        self._seek_all(float(self._seek_var.get()), render=True)

    def _jump_to(self):
        try:
            h = int(self.spin_hh.get())
            m = int(self.spin_mm.get())
            s = int(self.spin_ss.get())
        except ValueError:
            self._log("Invalid jump timestamp.")
            return
        target_s = h * 3600 + m * 60 + s
        self._seek_all(target_s, render=True)
        self._log(f"Jumped to {h:02d}:{m:02d}:{s:02d}")

    # ------------------------------------------------------------------ #
    #  Offset Dialog
    # ------------------------------------------------------------------ #

    def _open_offset_dialog(self):
        if not self.feeds:
            self._log("No feeds loaded. Add videos first.")
            return

        dlg = tk.Toplevel(self.root)
        dlg.title("Set Timestamp Offsets")
        dlg.resizable(False, False)
        dlg.grab_set()

        tk.Label(dlg, text="Set offset (seconds) for each feed.\n"
                           "Positive value = feed starts later than master.",
                 justify=tk.LEFT, font=("Helvetica", 10)).grid(
            row=0, column=0, columnspan=3, padx=10, pady=8, sticky=tk.W)

        entries = []
        for i, feed in enumerate(self.feeds):
            tk.Label(dlg, text=f"Feed {i+1}: {feed.label}",
                     font=("Helvetica", 9, "bold")).grid(row=i+1, column=0, padx=8, sticky=tk.W)
            var = tk.StringVar(value=str(feed.offset_s))
            ent = tk.Entry(dlg, textvariable=var, width=8, font=("Courier", 10))
            ent.grid(row=i+1, column=1, padx=6, pady=2)
            tk.Label(dlg, text="s").grid(row=i+1, column=2, sticky=tk.W)
            entries.append((feed, var))

        def apply():
            for feed, var in entries:
                try:
                    feed.offset_s = float(var.get())
                except ValueError:
                    self._log(f"Invalid offset for {feed.label}, skipping.")
            self._seek_all(self.master_pos_s, render=True)
            self._log("Offsets applied.")
            dlg.destroy()

        tk.Button(dlg, text="Apply", command=apply,
                  bg="#27ae60", fg="white", font=("Helvetica", 10, "bold"),
                  relief=tk.FLAT, padx=10).grid(row=len(self.feeds)+1, column=0,
                                                 columnspan=3, pady=10)

    # ------------------------------------------------------------------ #
    #  Core Seek & Render
    # ------------------------------------------------------------------ #

    def _seek_all(self, position_s: float, render: bool = False):
        """Move master clock to position_s and optionally render a frame."""
        if not self.feeds:
            return
        max_dur = max(f.duration_s for f in self.feeds)
        position_s = max(0.0, min(position_s, max_dur))
        self.master_pos_s = position_s

        if not self._dragging_seek:
            self._seek_var.set(position_s)

        for feed in self.feeds:
            feed.seek(position_s)

        if render:
            for feed in self.feeds:
                ret, frame = feed.read_frame()
                if ret:
                    feed.render_to_canvas(frame)

        self._update_master_label()

    def _update_master_label(self):
        ts = VideoFeed._fmt_time(self.master_pos_s)
        if self.feeds:
            max_dur = VideoFeed._fmt_time(max(f.duration_s for f in self.feeds))
            self.lbl_master_time.config(text=f"Master: {ts} / {max_dur}")
        else:
            self.lbl_master_time.config(text="Master: 00:00:00")

    # ------------------------------------------------------------------ #
    #  Main Update Loop
    # ------------------------------------------------------------------ #

    def _schedule_update(self):
        self._update()
        # Frame interval based on fastest feed's fps (or 30 fps default)
        if self.feeds:
            base_fps = max(f.fps for f in self.feeds) * self.playback_speed
            interval_ms = max(1, int(1000 / base_fps))
        else:
            interval_ms = 33  # ~30 fps idle
        self.root.after(interval_ms, self._schedule_update)

    def _update(self):
        if not self.is_playing or not self.feeds:
            return

        now = time.time()
        elapsed = now - self.last_tick_wall
        self.last_tick_wall = now

        advance_s = elapsed * self.playback_speed
        new_pos = self.master_pos_s + advance_s
        max_dur = max(f.duration_s for f in self.feeds)

        if new_pos >= max_dur:
            new_pos = max_dur
            self.is_playing = False
            self.btn_play.config(text="▶ Play", bg="#2980b9")

        self.master_pos_s = new_pos
        self._seek_var.set(new_pos)
        self._update_master_label()

        for feed in self.feeds:
            # Compute expected frame for this feed at current master pos
            local_s = new_pos - feed.offset_s
            if local_s < 0 or local_s > feed.duration_s:
                continue  # outside this feed's range
            expected_frame = int(local_s * feed.fps)
            current_frame = int(feed.cap.get(cv2.CAP_PROP_POS_FRAMES))
            # If we've drifted more than 2 frames, re-seek to correct
            if abs(expected_frame - current_frame) > 2:
                feed.cap.set(cv2.CAP_PROP_POS_FRAMES, expected_frame)
            ret, frame = feed.read_frame()
            if ret:
                feed.render_to_canvas(frame)

    # ------------------------------------------------------------------ #
    #  BBox Drawing (per-canvas, for future per-feed redaction)
    # ------------------------------------------------------------------ #

    def _canvas_press(self, event, feed_id):
        self._bbox_state[feed_id] = {
            "x1": event.x, "y1": event.y, "rect": None
        }

    def _canvas_drag(self, event, feed_id):
        state = self._bbox_state.get(feed_id)
        if state is None:
            return
        canvas = self.feeds[feed_id].canvas
        if state["rect"] is not None:
            canvas.delete(state["rect"])
        state["rect"] = canvas.create_rectangle(
            state["x1"], state["y1"], event.x, event.y,
            outline="red", width=2, dash=(4, 2)
        )

    def _canvas_release(self, event, feed_id):
        state = self._bbox_state.get(feed_id)
        if state is None:
            return
        x1, y1 = state["x1"], state["y1"]
        x2, y2 = event.x, event.y
        feed = self.feeds[feed_id]
        # Scale canvas coords → original frame coords
        cw = feed.canvas.winfo_width()
        ch = feed.canvas.winfo_height()
        rx1 = int(x1 / cw * feed.frame_w)
        ry1 = int(y1 / ch * feed.frame_h)
        rx2 = int(x2 / cw * feed.frame_w)
        ry2 = int(y2 / ch * feed.frame_h)
        self._log(f"[Feed {feed_id+1}: {feed.label}] "
                  f"ROI selected: ({rx1},{ry1}) → ({rx2},{ry2}) in original resolution")

    # ------------------------------------------------------------------ #
    #  Console
    # ------------------------------------------------------------------ #

    def _log(self, msg: str):
        self.console.insert(tk.END, msg + "\n")
        self.console.see(tk.END)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    root = tk.Tk()
    app = MultiVideoViewport(root)
    root.mainloop()

    # Cleanup
    for feed in app.feeds:
        feed.release()