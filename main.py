"""
References
face model --> https://github.com/YapaLab/yolo-face

"""


import os
import tkinter as tk
from tkinter import filedialog
from tkinter import scrolledtext as st
from tkinter import ttk
import cv2
from PIL import Image, ImageTk
import time
import math
import shutil
from ultralytics import YOLO
import numpy as np
import subprocess


class FeedState:
    """
    Holds all state for a single video feed in the split-view viewport.

    Redaction fields (video_chunks, etc.) are intentionally kept here
    but left empty until a feed is selected for redaction in a future pass.

    Audio fields are declared now so the structure is ready for
    audio-based synchronization later — no logic implemented yet.
    """

    def __init__(self, feed_id: int, file_path: str):
        # --- identity ---
        self.feed_id = feed_id
        self.file_path = file_path
        self.label = os.path.basename(file_path)

        # --- video capture (display-only, full file) ---
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {file_path}")
        self.cap = cap
        self.fps: float = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_w: int = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h: int = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration_s: float = self.total_frames / self.fps
        self.current_frame_num: int = 1

        # --- ui widget (assigned after grid rebuild) ---
        self.canvas: tk.Canvas | None = None

        # --- sync (offset_s populated by audio sync later) ---
        self.offset_s: float = 0.0
        self.offset_source: str = "unset"   # "unset" | "manual" | "audio_sync"

        # --- audio (populated when audio sync is implemented) ---
        self.audio_path = None
        self.audio_data = None
        self.sample_rate = None

        # --- redaction (populated on demand when redaction is extended) ---
        self.is_chunked: bool = False
        self.video_chunks: list = []
        self.num_of_video_chunks = None
        self.frames_per_video_chunk = None
        self.face_video_file_path = None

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


class RedactPlayer:
    def __init__(self, root):
        self.root = root
        self.root.title("Redact Player")

        # video file path — sourced from feeds[0].file_path, kept as a
        # convenience alias so redaction methods that read it still work
        self.face_video_file_path = None

        # video
        self.video = None
        self.video_chunks = []
        self.num_of_video_chunks = None
        self.frames_per_video_chunk = None

        # video metadata
        self.frame_num = 1
        self.total_frames = 0
        self.fps = None
        self.frame_w = None
        self.frame_h = None
        self.frame_update_sleep_ms = 1
        self.total_dur = None

        # gui attributes
        self.play_pause_toggle = False
        self.fwd = False
        self.bwd = False
        self.next_frame = False
        self.prev_frame = False

        # wall-clock playback tracking (same approach as multi_video_viewport.py)
        self.master_pos_s: float = 0.0   # master clock in seconds
        self.last_tick_wall: float = 0.0 # wall time at last update tick

        # redaction log — chunks never used for display, only for export
        # each entry: {type, start_frame, end_frame, bbox} stored at Redact time
        self.redaction_log: list[dict] = []

        # cosmetic - spacing & font
        self.pad_x, self.pad_y = 3, 3
        self.font_18I = ("Helvetica", 14, "bold", "italic")

        # multi-feed split view
        self.feeds: list[FeedState] = []   # all loaded feeds (display-only)
        self.MAX_FEEDS = 4

        # widgets
        self.create_windows()

        # face detection model
        self.model = YOLO("yolov11l-face.pt")

    def create_windows(self):
        # window geometry
        self.screen_width = self.root.winfo_screenwidth()
        self.screen_height = self.root.winfo_screenheight()

        self.win_w = self.screen_width//2
        self.win_h = self.screen_height//2
        self.pos_x = self.screen_width//4
        self.pos_y = self.screen_height//4

        self.root.geometry(f"{self.win_w}x{self.win_h}+{self.pos_x}+{self.pos_y}")

        # grid expansion
        self.root.grid_columnconfigure(0, weight=1)
        # self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_columnconfigure(2, weight=1)
        self.root.grid_columnconfigure(3, weight=1)
        self.root.grid_columnconfigure(4, weight=1)
        self.root.grid_columnconfigure(5, weight=1)
        
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_rowconfigure(2, weight=1)
        self.root.grid_rowconfigure(3, weight=1)
        self.root.grid_rowconfigure(4, weight=1)
        self.root.grid_rowconfigure(5, weight=1)
        self.root.grid_rowconfigure(6, weight=1)
        self.root.grid_rowconfigure(7, weight=1)
        self.root.grid_rowconfigure(8, weight=1)
        self.root.grid_rowconfigure(9, weight=1)

        # old version title, removeable
        self.title = tk.Label(
            self.root, text="Redact Player",
            bg="cadetblue2", height=1, font=self.font_18I, fg="gray7"
        )
        self.title.grid(column=0, row=0, sticky=tk.NSEW, columnspan=4,
                                   padx=self.pad_x, pady=self.pad_y)

        # add feed button
        self.btn_add_feed = tk.Button(self.root, text="+ Add Feed", command=self.add_feed,
                                      bg="DarkOliveGreen3", font=self.font_18I)
        self.btn_add_feed.grid(column=4, row=0, sticky=tk.NSEW, columnspan=1,
                               padx=self.pad_x, pady=self.pad_y)

        # load pre-existing chunks folder (skips splitting entirely)
        self.btn_load_chunks = tk.Button(
            self.root, text="Load Chunks Folder",
            command=self.load_chunks_folder,
            bg="SteelBlue3", font=self.font_18I)
        self.btn_load_chunks.grid(column=5, row=0, sticky=tk.NSEW, columnspan=1,
                                   padx=self.pad_x, pady=self.pad_y)
        
        # frame number
        self.lbl_frame_num = tk.Label(self.root, text=f"Frame# {0}", bg="cyan3", font=self.font_18I, fg="gray7")
        self.lbl_frame_num.grid(column=5, row=1, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        # next frame button
        self.btn_next_frame = tk.Button(self.root, text="Next Frame", command=self.next_frame_fn, font=self.font_18I)
        self.btn_next_frame.grid(column=5, row=2, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        # Create a button for play/pause video
        self.btn_ply_pause = tk.Button(self.root, text="Play/Pause", command=self.play_pause, font=self.font_18I)
        self.btn_ply_pause.grid(column=5, row=3, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        # prev frame button
        self.btn_prev_frame = tk.Button(self.root, text="Prev. Frame", command=self.prev_frame_fn, font=self.font_18I)
        self.btn_prev_frame.grid(column=5, row=4, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        
        # timeline
        curr_t = f"{0:02d}:{0:02d}:{0:02d}"
        total_dur = f"{0:02d}:{0:02d}:{0:02d}"
        self.lbl_timeline = tk.Label(self.root, text=f"Timeline: {curr_t}\\{total_dur}", bg="cyan3", 
                                     font=self.font_18I, fg="gray7")
        self.lbl_timeline.grid(column=0, row=7, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        # playback speed Frame
        self.playback_frame = tk.Frame(self.root, bg="cadetblue", width=25)
        self.playback_frame.grid(column=1, row=7, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.lbl_playback = tk.Label(self.playback_frame, text="Playback", font=self.font_18I, fg="gray7", width=15)
        self.lbl_playback.grid(column=0, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        
        self.playback_speed = tk.StringVar()
        self.playback_speed_cbox = ttk.Combobox(self.playback_frame, textvariable=self.playback_speed, 
                                                values=['0.25x', '0.5x', '1x', '2x', '3x'], state="readonly", 
                                                font=self.font_18I, justify="center", width=5)
        self.playback_speed_cbox.set("1x")
        self.playback_speed_cbox.grid(column=1, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.playback_frame.grid_rowconfigure(0, weight=1)

        # Jump to a specific timestamp - spinboxes Frame
        self.jump_frame = tk.Frame(self.root, bg="cadetblue")
        self.jump_frame.grid(column=2, row=7, sticky=tk.NSEW, columnspan=3, padx=self.pad_x, pady=self.pad_y)
        
        self.spin_hh = tk.Spinbox(self.jump_frame, from_=0, to=5, font=self.font_18I, width=3)
        self.spin_hh.grid(column=0, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        self.spin_lbl_hh = tk.Label(self.jump_frame, text="hrs", font=self.font_18I, fg="gray7", width=5)
        self.spin_lbl_hh.grid(column=1, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.spin_mm = tk.Spinbox(self.jump_frame, from_=0, to=59, font=self.font_18I, width=3)
        self.spin_mm.grid(column=2, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        self.spin_lbl_mm = tk.Label(self.jump_frame, text="mins", font=self.font_18I, fg="gray7", width=5)
        self.spin_lbl_mm.grid(column=3, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.spin_ss = tk.Spinbox(self.jump_frame, from_=0, to=59, font=self.font_18I, width=3)
        self.spin_ss.grid(column=4, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        self.spin_lbl_ss = tk.Label(self.jump_frame, text="secs", font=self.font_18I, fg="gray7", width=5)
        self.spin_lbl_ss.grid(column=5, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.btn_jump = tk.Button(self.jump_frame, text="Jump", command=self.jump_fn, font=self.font_18I)
        self.btn_jump.grid(column=6, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        
        self.jump_frame.grid_rowconfigure(0, weight=1)
        self.jump_frame.grid_columnconfigure(6, weight=1)

        # viewport_frame: occupies the same grid slot as the old img_cnvs
        # _rebuild_viewport_grid() places individual feed canvases inside here
        self.viewport_frame = tk.Frame(self.root, bg="gray33")
        self.viewport_frame.grid(column=0, row=1, sticky=tk.NSEW, rowspan=6, columnspan=5,
                                  padx=self.pad_x, pady=self.pad_y)
        self.root.update_idletasks()

        # img_cnvs alias: single canvas for the original redaction flow.
        # Created inside viewport_frame; _rebuild_viewport_grid keeps it as
        # feed[0]'s canvas when only one feed is loaded.
        self.img_cnvs = tk.Canvas(self.viewport_frame, bg="gray33")
        self.img_cnvs.pack(fill=tk.BOTH, expand=True)
        self.update_frame()

        # bbox — still bound to img_cnvs so existing redaction is unaffected
        self.bbox = None
        self.bbox_x1, self.bbox_y1 = 0, 0
        self.bbox_x2, self.bbox_y2 = 0, 0
        self.img_cnvs.bind("<ButtonPress-1>", self.canvas_btn_press)
        self.img_cnvs.bind("<B1-Motion>", self.canvas_motion)
        self.img_cnvs.bind("<ButtonRelease-1>", self.canvas_btn_release)

        # Face Redaction Frame
        self.face_redact_frame = tk.Frame(self.root, bg="RoyalBlue3", width=25)
        self.face_redact_frame.grid(column=5, row=5, sticky=tk.NSEW, rowspan=1, padx=self.pad_x, pady=self.pad_y)

        self.lbl_face_redact = tk.Label(self.face_redact_frame, text="Redact Faces", font=self.font_18I, background="RosyBrown3")
        self.lbl_face_redact.grid(column=0, row=0, sticky=tk.NSEW, columnspan=3, padx=self.pad_x, pady=self.pad_y)

        self.lbl_face_conf = tk.Label(self.face_redact_frame, text="Conf.", font=self.font_18I, fg="gray7", width=10)
        self.lbl_face_conf.grid(column=0, row=1, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        
        self.conf = tk.StringVar()
        self.conf_cbox = ttk.Combobox(self.face_redact_frame, textvariable=self.conf, 
                                      values=['0.25', '0.3', '0.4', '0.5', '0.6', '0.7', '0.75', '0.8', '0.9'], state="readonly", 
                                      font=self.font_18I, justify="center", width=7)
        self.conf_cbox.set('0.5')
        self.conf_cbox.grid(column=1, row=1, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.lbl_batch_size = tk.Label(self.face_redact_frame, text="Batch size", font=self.font_18I, fg="gray7", width=15)
        self.lbl_batch_size.grid(column=0, row=2, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        
        self.batch_size = tk.StringVar()
        self.batch_size_cbox = ttk.Combobox(self.face_redact_frame, textvariable=self.batch_size, 
                                      values=['32', '64', '128', '256'], state="readonly", 
                                      font=self.font_18I, justify="center", width=7)
        self.batch_size_cbox.set('64')
        self.batch_size_cbox.grid(column=1, row=2, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        # Create a button for face redaction
        self.btn_face_redact = tk.Button(self.face_redact_frame, text="Redact", command=self.face_redaction_fn, font=self.font_18I)
        self.btn_face_redact.grid(column=2, row=1, sticky=tk.NSEW, rowspan=2, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.face_redact_frame.grid_rowconfigure(0, weight=1)
        self.face_redact_frame.grid_rowconfigure(1, weight=1)
        self.face_redact_frame.grid_rowconfigure(2, weight=1)
        self.face_redact_frame.grid_columnconfigure(0, weight=1)
        self.face_redact_frame.grid_columnconfigure(1, weight=1)
        self.face_redact_frame.grid_columnconfigure(2, weight=1)

        # Redaction Frame
        self.redact_frame = tk.Frame(self.root, bg="RoyalBlue3", width=25)
        self.redact_frame.grid(column=5, row=6, sticky=tk.NSEW, rowspan=3, padx=self.pad_x, pady=self.pad_y)

        self.lbl_redact = tk.Label(self.redact_frame, text="Redact ROI / Reset Frames", font=self.font_18I, background="RosyBrown3")
        self.lbl_redact.grid(column=0, row=0, sticky=tk.NSEW, columnspan=3, padx=self.pad_x, pady=self.pad_y)

        self.lbl_redact_type = tk.Label(self.redact_frame, text="Type", font=self.font_18I, fg="gray7", width=10)
        self.lbl_redact_type.grid(column=0, row=1, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        
        self.redact_type = tk.StringVar()
        self.redact_type_cbox = ttk.Combobox(self.redact_frame, textvariable=self.redact_type, 
                                      values=['Static', 'Tracker', 'Reset - Raw', 'Reset - Face Redact'], state="readonly", 
                                      font=self.font_18I, justify="center", width=15)
        self.redact_type_cbox.set('Static')
        self.redact_type_cbox.grid(column=1, row=1, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.lbl_start_frame_num = tk.Label(self.redact_frame, text="Start Frame#", font=self.font_18I, fg="gray7", width=15)
        self.lbl_start_frame_num.grid(column=0, row=2, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.lbl_end_frame_num = tk.Label(self.redact_frame, text="End Frame#", font=self.font_18I, fg="gray7", width=15)
        self.lbl_end_frame_num.grid(column=0, row=3, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        
        self.redact_start_frame_num = tk.StringVar()
        self.redact_end_frame_num = tk.StringVar()
        
        self.redact_start_frame_num_entry = tk.Entry(self.redact_frame, textvariable=self.redact_start_frame_num, font=self.font_18I, justify="center", width=7)
        self.redact_start_frame_num_entry.grid(column=1, row=2, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.redact_end_frame_num_entry = tk.Entry(self.redact_frame, textvariable=self.redact_end_frame_num, font=self.font_18I, justify="center", width=7)
        self.redact_end_frame_num_entry.grid(column=1, row=3, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        # Create a button for redaction
        self.btn_redact = tk.Button(self.redact_frame, text="Redact/Reset", command=self.redaction_reset_fn, font=self.font_18I)
        self.btn_redact.grid(column=2, row=1, sticky=tk.NSEW, rowspan=3, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.redact_frame.grid_rowconfigure(0, weight=1)
        self.redact_frame.grid_rowconfigure(1, weight=1)
        self.redact_frame.grid_rowconfigure(2, weight=1)
        self.redact_frame.grid_columnconfigure(0, weight=1)
        self.redact_frame.grid_columnconfigure(1, weight=1)
        self.redact_frame.grid_columnconfigure(2, weight=1)
        
        # Export final video
        self.btn_export = tk.Button(self.root, text="Export", command=self.export_fn, bg="dark olive green", font=self.font_18I, fg="gray7")
        self.btn_export.grid(column=5, row=9, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        # console widget
        self.console_win = st.ScrolledText(self.root, font=self.font_18I, height=4, wrap=tk.WORD)
        self.console_win.grid(column=0, row=8, sticky=tk.NSEW, rowspan=2, columnspan=5, padx=self.pad_x, pady=self.pad_y)
        self.root.update_idletasks()

    def canvas_btn_press(self, event):
        """
        bbox selection on image canvas - 

        """
        if self.bbox is not None:
            self.img_cnvs.delete(self.bbox)
            self.bbox_x1, self.bbox_y1 = 0, 0
            self.bbox_x2, self.bbox_y2 = 0, 0

        self.bbox_x1 = event.x
        self.bbox_y1 = event.y
        self.bbox = self.img_cnvs.create_rectangle(self.bbox_x1, self.bbox_y1, self.bbox_x1, self.bbox_y1, outline="red", width=5)
        
    def canvas_motion(self, event):
        """
        bbox selection - in progress

        """
        curr_x2 = event.x
        curr_y2 = event.y
        self.img_cnvs.coords(self.bbox, self.bbox_x1, self.bbox_y1, curr_x2, curr_y2)
        
    def canvas_btn_release(self, event):
        """
        bbox selection - end

        """
        self.bbox_x2 = event.x
        self.bbox_y2 = event.y
        self.img_cnvs.coords(self.bbox, self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2)

        # canvas dimension
        self.root.update_idletasks()
        img_c_width = self.img_cnvs.winfo_width()
        img_c_height = self.img_cnvs.winfo_height()

        self.bbox_x1 = int(((1280/2) - ((img_c_width/2) - self.bbox_x1))*(self.frame_w/1280))
        self.bbox_x2 = int(((1280/2) - ((img_c_width/2) - self.bbox_x2))*(self.frame_w/1280))

        self.bbox_y1 = int(((720/2) - ((img_c_height/2) - self.bbox_y1))*(self.frame_h/720))
        self.bbox_y2 = int(((720/2) - ((img_c_height/2) - self.bbox_y2))*(self.frame_h/720))

    # ------------------------------------------------------------------
    # Multi-feed viewport methods
    # ------------------------------------------------------------------

    def add_feed(self):
        """
        Open a file dialog and add a new feed to the split-view viewport.

        Feed 0 is the redaction target — it will be chunked when Play is first
        pressed. All subsequent feeds are display-only viewers.
        Maximum MAX_FEEDS feeds allowed.
        """
        if len(self.feeds) >= self.MAX_FEEDS:
            self.print_console_win(f"Maximum {self.MAX_FEEDS} feeds already loaded.")
            return

        path = filedialog.askopenfilename(
            title="Select video file for new feed",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")],
            initialdir="./"
        )
        if not path:
            return

        try:
            feed = FeedState(feed_id=len(self.feeds), file_path=path)
        except IOError as e:
            self.print_console_win(f"ERROR loading feed: {e}")
            return

        self.feeds.append(feed)
        role = "redaction target" if feed.feed_id == 0 else "viewer"
        self.print_console_win(
            f"Feed {feed.feed_id + 1} loaded [{role}]: {feed.label} "
            f"({feed.frame_w}x{feed.frame_h} @ {feed.fps:.2f}fps, "
            f"duration {FeedState.fmt_time(feed.duration_s)})"
        )
        self._rebuild_viewport_grid()

    def remove_feed(self, feed_id: int):
        """
        Remove the feed at feed_id, release its resources, rebuild the grid.
        If the primary feed (0) is removed, reset all playback state so a
        new feed can be loaded and played without restarting the program.
        """
        if not self.feeds:
            return
        target = next((f for f in self.feeds if f.feed_id == feed_id), None)
        if target is None:
            return

        # If removing the primary feed, reset all playback state
        if feed_id == 0:
            self.play_pause_toggle = False
            self.video = None          # will be re-opened on next Play
            self.fps = None
            self.frame_w = None
            self.frame_h = None
            self.total_frames = 0
            self.frame_num = 1
            self.master_pos_s = 0.0
            self.total_dur = None
            self.face_video_file_path = None
            # release and clear video chunks
            for vc in self.video_chunks:
                vc.release()
            self.video_chunks.clear()
            self.num_of_video_chunks = None
            self.frames_per_video_chunk = None

        target.release()
        self.feeds.remove(target)
        for idx, feed in enumerate(self.feeds):
            feed.feed_id = idx
        self.print_console_win(f"Feed {feed_id + 1} removed.")
        self._rebuild_viewport_grid()


    def _rebuild_viewport_grid(self):
        """
        Tear down and recreate canvas widgets inside viewport_frame
        to match the current number of feeds.

        Layout rules:
            0 feeds → restore original single img_cnvs (pack)
            1 feed  → 1x1
            2 feeds → 1x2
            3 feeds → 2x2  (slot 3 empty)
            4 feeds → 2x2

        img_cnvs always stays as feed[0]'s canvas so the existing
        redaction pipeline never needs to change.
        """
        # destroy all children of viewport_frame
        for widget in self.viewport_frame.winfo_children():
            widget.destroy()
        # reset cached canvas item IDs so _render_frame_to_canvas recreates them
        self._cnvs_img_id = None
        for i in range(self.MAX_FEEDS):
            setattr(self, f"_feed_img_id_{i}", None)

        # reset canvas references on all feeds
        for feed in self.feeds:
            feed.canvas = None

        n = len(self.feeds)

        if n == 0:
            # back to the original single canvas state
            self.img_cnvs = tk.Canvas(self.viewport_frame, bg="gray33")
            self.img_cnvs.pack(fill=tk.BOTH, expand=True)
            self._rebind_bbox_canvas()
            return

        # grid shape
        if n == 1:
            rows, cols = 1, 1
        elif n == 2:
            rows, cols = 1, 2
        else:
            rows, cols = 2, 2

        for r in range(rows):
            self.viewport_frame.grid_rowconfigure(r, weight=1)
        for c in range(cols):
            self.viewport_frame.grid_columnconfigure(c, weight=1)

        for idx, feed in enumerate(self.feeds):
            r, c = divmod(idx, cols)

            # thin dark border per cell
            cell = tk.Frame(self.viewport_frame, bg="#111",
                            highlightbackground="#444", highlightthickness=1)
            cell.grid(row=r, column=c, sticky=tk.NSEW, padx=1, pady=1)
            cell.grid_rowconfigure(0, weight=1)
            cell.grid_columnconfigure(0, weight=1)

            canvas = tk.Canvas(cell, bg="gray20")
            canvas.grid(row=0, column=0, sticky=tk.NSEW)
            feed.canvas = canvas

            # label overlay at the top of each cell
            tk.Label(cell, text=feed.label, bg="#111", fg="#aaa",
                     font=("Helvetica", 9), anchor=tk.W
                     ).place(x=4, y=2)

            # remove button — small X in the corner of each cell
            tk.Button(
                cell, text="✕", font=("Helvetica", 8, "bold"),
                bg="#c0392b", fg="white", relief=tk.FLAT, padx=2, pady=0,
                command=lambda fid=feed.feed_id: self.remove_feed(fid)
            ).place(relx=1.0, x=-2, y=2, anchor=tk.NE)

        # feed[0]'s canvas becomes the img_cnvs alias so redaction still works
        self.img_cnvs = self.feeds[0].canvas
        self._rebind_bbox_canvas()

    def _rebind_bbox_canvas(self):
        """Re-attach bbox mouse bindings to whatever img_cnvs currently is."""
        self.img_cnvs.bind("<ButtonPress-1>", self.canvas_btn_press)
        self.img_cnvs.bind("<B1-Motion>", self.canvas_motion)
        self.img_cnvs.bind("<ButtonRelease-1>", self.canvas_btn_release)

    def _render_feeds(self, master_frame_num: int):
        """
        Render a frame on every loaded feed canvas at the position
        corresponding to master_frame_num.

        Each feed advances its own cv2.VideoCapture independently.
        When audio-sync is added later, offset_s will shift the target
        frame per feed — the structure here already supports that.
        """
        if not self.feeds:
            return

        # Use the primary video's fps as the master clock reference
        master_fps = self.fps if self.fps else 30.0
        master_time_s = master_frame_num / master_fps

        for feed in self.feeds:
            if feed.canvas is None:
                continue

            # --- compute target frame for this feed ---
            # offset_s hook: when audio sync is implemented, offset_s will be
            # non-zero and this calculation will automatically shift the feed.
            local_time_s = master_time_s - feed.offset_s
            target_frame = int(local_time_s * feed.fps)
            target_frame = max(0, min(target_frame, feed.total_frames - 1))

            # seek only if we've drifted (avoids redundant seeks during play)
            current_pos = int(feed.cap.get(cv2.CAP_PROP_POS_FRAMES))
            if abs(current_pos - target_frame) > 1:
                feed.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

            ret, frame_bgr = feed.cap.read()
            if not ret:
                continue

            feed.current_frame_num = target_frame + 1

            # downscale to canvas size
            cw = feed.canvas.winfo_width()
            ch = feed.canvas.winfo_height()
            if cw < 2 or ch < 2:
                continue

            self._render_frame_to_canvas(frame_bgr, feed.canvas, f"_feed_img_id_{feed.feed_id}")

    # ------------------------------------------------------------------
    # End multi-feed viewport methods
    # ------------------------------------------------------------------

    def play_pause(self):
        """
        Play/Pause toggle.

        Path A (raw file via Add Feed):
            Opens the raw file for direct playback. No chunking here.
            Chunking is deferred to _ensure_chunks(), called only when a
            redaction operation actually needs it.

        Path B (chunks folder via Load Chunks Folder):
            video_chunks and metadata are already populated — just toggle.
        """
        # Path B: chunks already loaded — just toggle
        if self.video_chunks:
            self.play_pause_toggle = not self.play_pause_toggle
            return

        # Path A: raw file must be loaded
        if not self.feeds:
            self.print_console_win("No feeds loaded. Use '+ Add Feed' or 'Load Chunks Folder'.")
            return

        # Open the raw video on first Play press
        if self.video is None:
            feed0 = self.feeds[0]

            if os.path.exists("temp_dir_face/video_face.mp4"):
                in_video_path = "temp_dir_face/video_face.mp4"
            else:
                in_video_path = feed0.file_path

            self.face_video_file_path = in_video_path

            self.video = cv2.VideoCapture(in_video_path)
            self.fps = self.video.get(cv2.CAP_PROP_FPS)
            self.frame_w = int(self.video.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.frame_h = int(self.video.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.total_frames = int(self.video.get(cv2.CAP_PROP_FRAME_COUNT))
            self.frame_update_sleep_ms = 10

            feed0.fps = self.fps
            feed0.total_frames = self.total_frames
            feed0.frame_w = self.frame_w
            feed0.frame_h = self.frame_h
            feed0.duration_s = self.total_frames / self.fps

            total_dur_hr, total_dur_min, total_dur_secs = self.get_disp_timestamp(
                self.total_frames / self.fps)
            self.total_dur = f"{total_dur_hr:02d}:{total_dur_min:02d}:{total_dur_secs:02d}"

            self.print_console_win(f"Feed 1 (redaction target): {feed0.file_path}")
            self.print_console_win(f"Frame Width:  {self.frame_w}")
            self.print_console_win(f"Frame Height: {self.frame_h}")
            self.print_console_win(f"FPS:          {self.fps}")
            self.print_console_win(f"Total Frames: {self.total_frames}")
            self.print_console_win(f"Duration:     {self.total_dur}")
            self.print_console_win("Ready. Chunks will be built on first Redact action.")

        if (self.video is not None) and self.video.isOpened() and (not self.play_pause_toggle):
            self.play_pause_toggle = True
            self.last_tick_wall = time.time()  # reset wall clock on every Play press
        else:
            self.play_pause_toggle = False

    def _ensure_chunks(self):
        """
        Guarantee chunks exist before a redaction operation runs.

        Path A — raw file: splits now if not already done (first redact only).
        Path B — pre-loaded chunks: already ready, returns immediately.
        Returns True if ready, False on failure.
        """
        if self.video_chunks:
            return True  # already ready (either path)

        if not self.feeds or self.video is None:
            self.print_console_win("Load a video or a chunks folder before redacting.")
            return False

        feed0 = self.feeds[0]
        self.print_console_win("Building chunks for redaction (one-time, please wait)...")
        self.split_video(file_path=feed0.file_path, out_dir="./temp_dir/raw", res_secs=30)
        shutil.copytree("./temp_dir/raw", "./temp_dir/face")
        shutil.copytree("./temp_dir/raw", "./temp_dir/redact")

        for idx in range(1, self.num_of_video_chunks + 1):
            self.video_chunks.append(
                cv2.VideoCapture(f"./temp_dir/redact/720p/video_{idx}.mp4"))

        self.video.set(cv2.CAP_PROP_POS_FRAMES, 0)
        feed0.is_chunked = True
        self.print_console_win("Chunks ready.")
        return True

    def load_chunks_folder(self):
        """
        Path B: load a pre-existing chunks folder instead of a raw video file.

        Expected structure (same as what split_video produces):
            <folder>/
                720p/   video_1.mp4  video_2.mp4 ...
                4K/     video_1.mp4  video_2.mp4 ...

        Reads metadata from chunks, populates all player state, and links
        temp_dir/redact so the redaction pipeline works without re-splitting.
        """
        folder = filedialog.askdirectory(
            title="Select chunks folder (must contain 720p/ and 4K/ subfolders)",
            initialdir="./"
        )
        if not folder:
            return

        dir_720p = os.path.join(folder, "720p")
        dir_4K   = os.path.join(folder, "4K")

        if not os.path.isdir(dir_720p) or not os.path.isdir(dir_4K):
            self.print_console_win(
                f"ERROR: '{folder}' must contain '720p' and '4K' subfolders.")
            return

        # Discover chunk files sorted numerically: video_1.mp4, video_2.mp4 ...
        chunk_files = sorted(
            [f for f in os.listdir(dir_720p) if f.endswith(".mp4")],
            key=lambda f: int(''.join(filter(str.isdigit, f)) or 0)
        )
        if not chunk_files:
            self.print_console_win(f"ERROR: No .mp4 files found in '{dir_720p}'.")
            return

        # Read fps and frames-per-chunk from first 720p chunk
        cap0 = cv2.VideoCapture(os.path.join(dir_720p, chunk_files[0]))
        if not cap0.isOpened():
            self.print_console_win("ERROR: Cannot open first 720p chunk.")
            return
        fps              = cap0.get(cv2.CAP_PROP_FPS) or 30.0
        frames_per_chunk = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT))
        cap0.release()

        # Read 4K resolution from first 4K chunk
        cap4k = cv2.VideoCapture(os.path.join(dir_4K, chunk_files[0]))
        frame_w = int(cap4k.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap4k.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap4k.release()

        num_chunks   = len(chunk_files)
        total_frames = frames_per_chunk * num_chunks  # approximate

        # Populate player metadata
        self.fps                    = fps
        self.frame_w                = frame_w
        self.frame_h                = frame_h
        self.total_frames           = total_frames
        self.frames_per_video_chunk = frames_per_chunk
        self.num_of_video_chunks    = num_chunks
        self.frame_update_sleep_ms  = 5

        total_dur_hr, total_dur_min, total_dur_secs = self.get_disp_timestamp(
            total_frames / fps)
        self.total_dur = f"{total_dur_hr:02d}:{total_dur_min:02d}:{total_dur_secs:02d}"

        # Release any previously loaded chunks
        for vc in self.video_chunks:
            vc.release()
        self.video_chunks.clear()

        # Open all 720p chunks for playback
        for fname in chunk_files:
            self.video_chunks.append(
                cv2.VideoCapture(os.path.join(dir_720p, fname)))

        # Mirror the folder into temp_dir/redact so the redaction pipeline
        # can write modified frames back without re-splitting
        if os.path.abspath(folder) != os.path.abspath("./temp_dir/redact"):
            if os.path.exists("./temp_dir/redact"):
                shutil.rmtree("./temp_dir/redact")
            shutil.copytree(folder, "./temp_dir/redact")
        if not os.path.exists("./temp_dir/raw"):
            shutil.copytree("./temp_dir/redact", "./temp_dir/raw")
        if os.path.exists("./temp_dir/face"):
            shutil.rmtree("./temp_dir/face")
        shutil.copytree("./temp_dir/redact", "./temp_dir/face")

        self.frame_num = 1
        self.print_console_win(f"Loaded {num_chunks} chunks from '{folder}'")
        self.print_console_win(
            f"  {frame_w}x{frame_h} @ {fps:.2f}fps | "
            f"{num_chunks} chunks x {frames_per_chunk} frames | ~{self.total_dur}")
        self.print_console_win("Press Play to start.")

    def _render_frame_to_canvas(self, frame_bgr, canvas, img_id_attr):
        """
        Render a BGR frame to a Tk canvas as fast as possible.
        - cv2.resize to canvas pixel size (avoid large PIL operations)
        - Image.frombuffer instead of fromarray (zero-copy, ~2x faster)
        - itemconfig on a reused canvas image item instead of create_image
          every frame (avoids allocating a new Tk object each tick)
        """
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw < 2 or ch < 2:
            return

        frame_rgb = cv2.cvtColor(
            cv2.resize(frame_bgr, (cw, ch), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB
        )
        pil_img = Image.frombuffer("RGB", (cw, ch), frame_rgb.tobytes(), "raw", "RGB", 0, 1)
        tk_img  = ImageTk.PhotoImage(pil_img)

        item_id = getattr(self, img_id_attr, None)
        if item_id is None:
            item_id = canvas.create_image(cw // 2, ch // 2, image=tk_img, anchor=tk.CENTER)
            setattr(self, img_id_attr, item_id)
        else:
            canvas.itemconfig(item_id, image=tk_img)

        canvas.image_ref = tk_img  # prevent GC

    def update_frame(self):
        """
        Update frame — infinite loop using wall-clock time advancement.

        Mirrors the approach from multi_video_viewport.py:
          - Measure actual elapsed wall-clock time each tick
          - Advance master_pos_s by elapsed * speed
          - Derive frame_num from master_pos_s * fps
          - If cap has drifted >2 frames from expected, re-seek to correct
          - Schedule next tick at 1000/fps ms (but actual accuracy comes
            from the wall clock, not the sleep interval)
        """
        fps = self.fps if self.fps else 30.0
        speed_map = {"3x": 3.0, "2x": 2.0, "1x": 1.0, "0.5x": 0.5, "0.25x": 0.25}
        spd = speed_map.get(self.playback_speed.get(), 1.0)
        interval_ms = max(1, int(1000.0 / (fps * spd)))

        has_source = self.video is not None and self.video.isOpened()

        if has_source and self.play_pause_toggle and self.total_frames > 0:
            # ── advance master clock by actual wall-clock elapsed ──────────
            now = time.time()
            elapsed = now - self.last_tick_wall
            self.last_tick_wall = now

            # clamp to avoid huge jumps after UI freeze
            elapsed = min(elapsed, 0.5)

            self.master_pos_s += elapsed * spd
            total_dur_s = self.total_frames / fps

            if self.master_pos_s >= total_dur_s:
                self.master_pos_s = total_dur_s
                self.play_pause_toggle = False

            # derive frame number from master clock
            self.frame_num = max(1, int(self.master_pos_s * fps) + 1)

            # ── always read from raw cap — chunks are for redaction only ──
            expected = self.frame_num - 1
            current  = int(self.video.get(cv2.CAP_PROP_POS_FRAMES))
            if abs(current - expected) > 2:
                self.video.set(cv2.CAP_PROP_POS_FRAMES, expected)
            ret, frame_bgr = self.video.read()

            if ret:
                self.lbl_frame_num.configure(text=f"Frame# {self.frame_num}")
                frame_t_hr, frame_t_min, frame_t_s = self.get_disp_timestamp(self.master_pos_s)
                curr_frame_t = f"{frame_t_hr:02d}:{frame_t_min:02d}:{frame_t_s:02d}"
                self.lbl_timeline.configure(text=f"Timeline: {curr_frame_t}\\{self.total_dur}")

                self._render_frame_to_canvas(frame_bgr, self.img_cnvs, "_cnvs_img_id")

                self._render_feeds(self.frame_num)

        elif has_source and (self.next_frame or self.prev_frame):
            # ── single-frame step (Next/Prev) ──────────────────────────────
            self.next_frame = False
            self.prev_frame = False

            # always read from raw cap
            self.video.set(cv2.CAP_PROP_POS_FRAMES, self.frame_num - 1)
            ret, frame_bgr = self.video.read()

            if ret:
                self.lbl_frame_num.configure(text=f"Frame# {self.frame_num}")
                frame_t_hr, frame_t_min, frame_t_s = self.get_disp_timestamp(
                    self.frame_num / fps)
                curr_frame_t = f"{frame_t_hr:02d}:{frame_t_min:02d}:{frame_t_s:02d}"
                self.lbl_timeline.configure(text=f"Timeline: {curr_frame_t}\\{self.total_dur}")

                self._render_frame_to_canvas(frame_bgr, self.img_cnvs, "_cnvs_img_id")

                self._render_feeds(self.frame_num)

        self.root.after(interval_ms, self.update_frame)
    
    def get_disp_timestamp(self, t):
        """
        time from secs to hr, min, secs

        """
        t_hr = int(t//3600)
        rem_s = t%3600

        t_min = int(rem_s//60)
        t_secs = math.ceil(rem_s%60)

        return t_hr, t_min, t_secs

    def next_frame_fn(self):
        """
        Goto next frame

        """
        if not (self.video_chunks or (self.video is not None and self.video.isOpened())):
            return
        self.play_pause_toggle = False
        fps = self.fps if self.fps else 30.0
        self.frame_num = min(self.frame_num + 1, self.total_frames)
        self.master_pos_s = (self.frame_num - 1) / fps
        self.next_frame = True

    def prev_frame_fn(self):
        """
        Goto previous frame

        """
        if not (self.video_chunks or (self.video is not None and self.video.isOpened())):
            return
        self.play_pause_toggle = False
        fps = self.fps if self.fps else 30.0
        self.frame_num = max(1, self.frame_num - 1)
        self.master_pos_s = (self.frame_num - 1) / fps
        self.prev_frame = True

        if self.video is not None:
            self.video.set(cv2.CAP_PROP_POS_FRAMES, self.frame_num - 1)

    def jump_fn(self):
        """
        Jump to user input timestamp

        """
        try:
            hh = int(self.spin_hh.get())
            mm = int(self.spin_mm.get())
            ss = int(self.spin_ss.get())
        except Exception as e:
            self.print_console_win(f"Invalid jump timestamp.\nERROR: {e}")
            return

        if not((self.spin_hh.cget('from') <= hh <= self.spin_hh.cget('to')) and \
            (self.spin_mm.cget('from') <= mm <= self.spin_mm.cget('to')) and \
            (self.spin_ss.cget('from') <= ss <= self.spin_ss.cget('to'))):
            self.print_console_win(f"Invalid jump selection - {hh:02d}:{mm:02d}:{ss:02d}. Use scroll for selecting the timestamp.")
        else:
            # jump video idx and frame idx
            jump_frame_num = int(((hh*60*60) + (mm*60) + ss)*self.fps)
            if jump_frame_num == 0: # no zeroth frame
                jump_frame_num = 1

            if jump_frame_num <= self.total_frames:
                fps = self.fps if self.fps else 30.0
                self.print_console_win(f"Jumping to {hh:02d}:{mm:02d}:{ss:02d}")
                self.frame_num = jump_frame_num
                self.master_pos_s = (self.frame_num - 1) / fps  # keep clock in sync

                if self.video is not None:
                    self.video.set(cv2.CAP_PROP_POS_FRAMES, self.frame_num - 1)
                self.next_frame = True  # trigger a render on the next tick

            else:
                self.print_console_win(f"Selected timestamp {hh:02d}:{mm:02d}:{ss:02d} is outside the range.")

    def print_console_win(self, message):
        """
        print to gui console window

        """
        self.console_win.insert(tk.END, message+"\n")
        self.console_win.see(tk.END)
        self.console_win.update()

    def split_video(self, file_path, out_dir, res_secs=30):
        """
        split video into smaller chunks

        """
        if not os.path.exists(out_dir):
            # make temp directories
            out_dir_720p = os.path.join(out_dir, "720p")
            out_dir_4K = os.path.join(out_dir, "4K")
            os.makedirs(out_dir_720p) # 720p video chunks
            os.makedirs(out_dir_4K) # 4K video chunks

            # num of frames
            total_secs = self.total_frames/self.fps
            self.frames_per_video_chunk = math.ceil(res_secs*self.fps)
            self.num_of_video_chunks = math.ceil(total_secs/res_secs)
            self.print_console_win("\n"+f"Splitting {file_path} into {self.num_of_video_chunks} video chunks...")

            # split videos
            video_cap = cv2.VideoCapture(file_path)
            for idx in range(1, self.num_of_video_chunks+1):
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out_video_path_720p = os.path.join(out_dir_720p, f"video_{idx}.mp4")
                out_video_path_4K = os.path.join(out_dir_4K, f"video_{idx}.mp4")
                
                # out 720p and 4K videos
                self.print_console_win(f"writing {idx}/{self.num_of_video_chunks}: video_{idx}.mp4 ...")
                out_video_720p = cv2.VideoWriter(out_video_path_720p, fourcc=fourcc, fps=self.fps, frameSize=(1280, 720))
                out_video_4K = cv2.VideoWriter(out_video_path_4K, fourcc=fourcc, fps=self.fps, frameSize=(int(self.frame_w), int(self.frame_h)))
                
                f_cnt = 0
                while f_cnt < self.frames_per_video_chunk:
                    ret, frame_4K = video_cap.read()
                    if not ret:
                        break
                    f_cnt += 1

                    if f_cnt%100 == 0:
                        self.print_console_win(f"frames: {f_cnt}/{self.frames_per_video_chunk}")
                    frame_720p = cv2.resize(frame_4K, (1280, 720))
                    out_video_720p.write(frame_720p)
                    out_video_4K.write(frame_4K)
                
                # release out videos
                out_video_720p.release()
                out_video_4K.release()
            
            self.print_console_win("Finished splitting into video chunks.")
        else:
            self.print_console_win(f"'{out_dir}' already exists. Delete this folder before running the code.")

    def face_redaction_fn(self):
        """
        face redaction using YOLO object detection model

        """
        # open video
        if not self.feeds:
            self.print_console_win("No feeds loaded. Add a feed before running face redaction.")
            return

        video_file_path = self.feeds[0].file_path
        if (video_file_path is not None) and len(video_file_path):
            face_video = cv2.VideoCapture(video_file_path)
            face_fps = face_video.get(cv2.CAP_PROP_FPS)
            face_frame_w = int(face_video.get(cv2.CAP_PROP_FRAME_WIDTH))
            face_frame_h = int(face_video.get(cv2.CAP_PROP_FRAME_HEIGHT))
            face_total_frames = int(face_video.get(cv2.CAP_PROP_FRAME_COUNT))
            
            total_dur_hr, total_dur_min, total_dur_secs = self.get_disp_timestamp(face_total_frames/face_fps)
            total_dur = f"{total_dur_hr:02d}:{total_dur_min:02d}:{total_dur_secs:02d}"

            model_conf = float(self.conf.get())
            batch_size = int(self.batch_size.get())

            self.print_console_win("---"*10)
            self.print_console_win("Redacting faces...")
            self.print_console_win(f"Video: {video_file_path}")
            self.print_console_win(f"Frame Width: {face_frame_w}")
            self.print_console_win(f"Frame Height: {face_frame_h}")
            self.print_console_win(f"FPS: {face_fps}")
            self.print_console_win(f"Total Frames#: {face_total_frames}")
            self.print_console_win(f"Duration: {total_dur}")
            self.print_console_win(f"Model cut-off confidence: {model_conf}")
            self.print_console_win(f"Batch Size: {batch_size}")

            if not os.path.exists("temp_dir_face"):
                # make temp directories
                os.makedirs("temp_dir_face") # to save face redacted video
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out_face_video = cv2.VideoWriter("temp_dir_face/video_face.mp4", fourcc=fourcc, fps=face_fps, frameSize=(int(face_frame_w), int(face_frame_h)))

                f_count = 0
                disp_batch_freq = 2
                disp_f_count = 0
                t1 = time.time()
                batch_frames = []
                while True:
                    ret, frame_bgr = face_video.read()
                    if (not ret) and (len(batch_frames) == 0):
                        break
                    if ret:
                        f_count += 1
                        disp_f_count += 1
                        batch_frames.append(frame_bgr)

                    if (len(batch_frames) == batch_size) or ((not ret) and (len(batch_frames) > 0)):
                        # inference
                        results = self.model(batch_frames, verbose=False, conf=0.5)
                        
                        for f_idx in range(len(batch_frames)):
                            cls = results[f_idx].boxes.cls.cpu().numpy()
                            bboxes = results[f_idx].boxes.xyxy.cpu().numpy()

                            # mask
                            for idx in range(len(cls)):
                                if cls[idx] == 0:
                                    x1, y1, x2, y2 = bboxes[idx]
                                    batch_frames[f_idx][int(y1):int(y2), int(x1):int(x2), :] = 0
                            
                            out_face_video.write(batch_frames[f_idx])
                        
                        if (f_count%(batch_size*disp_batch_freq) == 0) or ((not ret) and (len(batch_frames) > 0)):
                            t2 = time.time()
                            self.print_console_win(f"Total processed frames={f_count}/{face_total_frames}; Inference FPS is {disp_f_count/(t2-t1):.2f} based on past {disp_f_count} frames.")
                            t1 = time.time()
                            disp_f_count = 0

                        batch_frames = []

                out_face_video.release()
                self.print_console_win("Finished face redaction!")
            else:
                self.print_console_win("'./temp_dir_face' already exists. Delete this folder before running the code.")
            
            face_video.release()

    def static_redaction(self):
        """
        static area redaction

        """
        if (self.bbox_x1 == self.bbox_x2) or (self.bbox_y1 == self.bbox_y2):
            self.print_console_win("No bounding box selected.")
            return
        
        if (self.redact_start_frame_num.get() == '') or (self.redact_end_frame_num.get() == ''):
            self.print_console_win("Start frame or end frame is not selected.")
            return

        # start frame details
        start_frame_num = int(self.redact_start_frame_num.get())
        start_video_idx = (start_frame_num-1)//self.frames_per_video_chunk
        start_frame_idx = (start_frame_num-1)%self.frames_per_video_chunk
        
        # end frame details
        end_frame_num = int(self.redact_end_frame_num.get())
        end_video_idx = (end_frame_num-1)//self.frames_per_video_chunk
        end_frame_idx = (end_frame_num-1)%self.frames_per_video_chunk
        self.print_console_win(f"Redacting frames {start_frame_num} to {end_frame_num}...")

        if not self._ensure_chunks():
            return

        # write 4K videos
        if os.path.exists("temp_dir"):
            num_of_video_chunks_redact = end_video_idx + 1 - start_video_idx
            
            count = 0
            for v_idx in range(start_video_idx, end_video_idx+1):
                count += 1
                self.print_console_win(f"Redacting {count}/{num_of_video_chunks_redact} video chunks...")

                in_video_Redact = cv2.VideoCapture(f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
                fps = in_video_Redact.get(cv2.CAP_PROP_FPS)
                frame_w = int(in_video_Redact.get(cv2.CAP_PROP_FRAME_WIDTH))
                frame_h = int(in_video_Redact.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out_video_Redact_4K = cv2.VideoWriter(f"temp_dir/redact/4K/video_{v_idx+1}-temp.mp4", fourcc=fourcc, fps=fps, frameSize=(frame_w, frame_h))
                out_video_Redact_720p = cv2.VideoWriter(f"temp_dir/redact/720p/video_{v_idx+1}-temp.mp4", fourcc=fourcc, fps=fps, frameSize=(1280, 720))
                
                while True:
                    ret, f = in_video_Redact.read()
                    if not ret:
                        break

                    if (v_idx == start_video_idx) and (v_idx == end_video_idx):  # start and end frames in the same video chunk
                        if (start_frame_idx <= in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 <= end_frame_idx):
                            f[int(self.bbox_y1):int(self.bbox_y2), int(self.bbox_x1):int(self.bbox_x2), :] = 0
                    elif (v_idx == start_video_idx): # start frame in this video chunk
                        if (in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 >= start_frame_idx):
                            f[int(self.bbox_y1):int(self.bbox_y2), int(self.bbox_x1):int(self.bbox_x2), :] = 0
                    elif (v_idx == end_video_idx): # end frame in this video chunk
                        if (in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 <= end_frame_idx):
                            f[int(self.bbox_y1):int(self.bbox_y2), int(self.bbox_x1):int(self.bbox_x2), :] = 0
                    elif (start_video_idx < v_idx < end_video_idx): # redact entire video chunk
                        f[int(self.bbox_y1):int(self.bbox_y2), int(self.bbox_x1):int(self.bbox_x2), :] = 0

                    # write frames
                    f_720p = cv2.resize(f, (1280, 720))
                    out_video_Redact_4K.write(f)
                    out_video_Redact_720p.write(f_720p)
                
                # release videos
                out_video_Redact_4K.release()
                out_video_Redact_720p.release()
                in_video_Redact.release()

                # move temp file and replace old video
                shutil.move(f"temp_dir/redact/4K/video_{v_idx+1}-temp.mp4", f"temp_dir/redact/4K/video_{v_idx+1}.mp4")

                # 720p --> release from the list, replace old, and read the new video
                self.video_chunks[v_idx].release()
                shutil.move(f"temp_dir/redact/720p/video_{v_idx+1}-temp.mp4", f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
                self.video_chunks[v_idx] = cv2.VideoCapture(f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
            
            # set frame pos to current frame view in canvas.
            video_idx = (self.frame_num-1)//self.frames_per_video_chunk
            frame_idx = (self.frame_num-1)%self.frames_per_video_chunk
            self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            self.print_console_win("Finished redacting...")
        else:
            self.print_console_win("Video chunks folder not found: ./temp_dir")

    def tracker_redaction(self):
        """
        CSRT tracker based redaction

        """
        if (self.bbox_x1 == self.bbox_x2) or (self.bbox_y1 == self.bbox_y2):
            self.print_console_win("No bounding box selected.")
            return
        
        if (self.redact_start_frame_num.get() == '') or (self.redact_end_frame_num.get() == ''):
            self.print_console_win("Start frame or end frame is not selected.")
            return

        # start frame details
        start_frame_num = int(self.redact_start_frame_num.get())
        start_video_idx = (start_frame_num-1)//self.frames_per_video_chunk
        start_frame_idx = (start_frame_num-1)%self.frames_per_video_chunk
        
        # end frame details
        end_frame_num = int(self.redact_end_frame_num.get())
        end_video_idx = (end_frame_num-1)//self.frames_per_video_chunk
        end_frame_idx = (end_frame_num-1)%self.frames_per_video_chunk

        total_redaction_frames_count = end_frame_num - start_frame_num + 1
        self.print_console_win(f"Tracker: Redacting frames {start_frame_num} to {end_frame_num}...")

        if not self._ensure_chunks():
            return

        # tracker and init bounding box
        csrt_tracker = cv2.legacy.TrackerCSRT_create()
        bbox_init = (self.bbox_x1, self.bbox_y1, self.bbox_x2-self.bbox_x1, self.bbox_y2-self.bbox_y1)

        # write 4K videos
        if os.path.exists("temp_dir"):
            num_of_video_chunks_redact = end_video_idx + 1 - start_video_idx
            
            count = 0
            redact_frame_count = 0
            end_tracker = False
            for v_idx in range(start_video_idx, end_video_idx+1):
                count += 1
                self.print_console_win(f"Redacting {count}/{num_of_video_chunks_redact} video chunks...")

                in_video_Redact = cv2.VideoCapture(f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
                fps = in_video_Redact.get(cv2.CAP_PROP_FPS)
                frame_w = int(in_video_Redact.get(cv2.CAP_PROP_FRAME_WIDTH))
                frame_h = int(in_video_Redact.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out_video_Redact_4K = cv2.VideoWriter(f"temp_dir/redact/4K/video_{v_idx+1}-temp.mp4", fourcc=fourcc, fps=fps, frameSize=(frame_w, frame_h))
                out_video_Redact_720p = cv2.VideoWriter(f"temp_dir/redact/720p/video_{v_idx+1}-temp.mp4", fourcc=fourcc, fps=fps, frameSize=(1280, 720))
                
                while True:
                    ret, f = in_video_Redact.read()
                    if not ret:
                        break
                    
                    # redaction frame count update
                    if (v_idx == start_video_idx) and (v_idx == end_video_idx):  # start and end frames in the same video chunk
                        if (start_frame_idx <= in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 <= end_frame_idx):
                            redact_frame_count += 1
                    elif (v_idx == start_video_idx): # start frame in this video chunk
                        if (in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 >= start_frame_idx):
                            redact_frame_count += 1
                    elif (v_idx == end_video_idx): # end frame in this video chunk
                        if (in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 <= end_frame_idx):
                            redact_frame_count += 1
                    elif (start_video_idx < v_idx < end_video_idx): # redact entire video chunk
                        redact_frame_count += 1

                    # tracker
                    if (count == 1) and (redact_frame_count == 1): # init tracker
                        tracker_success = csrt_tracker.init(f, bbox_init)
                        bbox = bbox_init
                    elif (redact_frame_count <= total_redaction_frames_count) and (not end_tracker): # update tracker
                        tracker_success, bbox = csrt_tracker.update(f)

                    # redact frame
                    if (1 <= redact_frame_count <= total_redaction_frames_count) and tracker_success and (not end_tracker):
                        x1 = min(max(0, int(bbox[0])), frame_w)
                        y1 = min(max(0, int(bbox[1])), frame_h)
                        x2 = min(max(0, int(x1 + bbox[2])), frame_w)
                        y2 = min(max(0, int(y1 + bbox[3])), frame_h)

                        if (v_idx == start_video_idx) and (v_idx == end_video_idx):  # start and end frames in the same video chunk
                            if (start_frame_idx <= in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 <= end_frame_idx):
                                f[y1:y2, x1:x2, :] = 0
                        elif (v_idx == start_video_idx): # start frame in this video chunk
                            if (in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 >= start_frame_idx):
                                f[y1:y2, x1:x2, :] = 0
                        elif (v_idx == end_video_idx): # end frame in this video chunk
                            if (in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 <= end_frame_idx):
                                f[y1:y2, x1:x2, :] = 0
                        elif (start_video_idx < v_idx < end_video_idx): # redact entire video chunk
                            f[y1:y2, x1:x2, :] = 0
                    
                    # end tracker
                    if redact_frame_count == total_redaction_frames_count:
                        end_tracker = True

                    # write frames
                    f_720p = cv2.resize(f, (1280, 720))
                    out_video_Redact_4K.write(f)
                    out_video_Redact_720p.write(f_720p)
                
                # release videos
                out_video_Redact_4K.release()
                out_video_Redact_720p.release()
                in_video_Redact.release()

                # move temp file and replace old video
                shutil.move(f"temp_dir/redact/4K/video_{v_idx+1}-temp.mp4", f"temp_dir/redact/4K/video_{v_idx+1}.mp4")

                # 720p --> release from the list, replace old, and read the new video
                self.video_chunks[v_idx].release()
                shutil.move(f"temp_dir/redact/720p/video_{v_idx+1}-temp.mp4", f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
                self.video_chunks[v_idx] = cv2.VideoCapture(f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
            
            # set frame pos to current frame view in canvas.
            video_idx = (self.frame_num-1)//self.frames_per_video_chunk
            frame_idx = (self.frame_num-1)%self.frames_per_video_chunk
            self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            self.print_console_win("Finished redacting...")
        else:
            self.print_console_win("Video chunks folder not found: ./temp_dir")

    def reset_with_raw(self):
        """
        reset with raw frames

        """
        if (self.redact_start_frame_num.get() == '') or (self.redact_end_frame_num.get() == ''):
            self.print_console_win("Start frame or end frame is not selected.")
            return

        # start frame details
        start_frame_num = int(self.redact_start_frame_num.get())
        start_video_idx = (start_frame_num-1)//self.frames_per_video_chunk
        start_frame_idx = (start_frame_num-1)%self.frames_per_video_chunk
        
        # end frame details
        end_frame_num = int(self.redact_end_frame_num.get())
        end_video_idx = (end_frame_num-1)//self.frames_per_video_chunk
        end_frame_idx = (end_frame_num-1)%self.frames_per_video_chunk
        self.print_console_win(f"Raw: Resetting frames {start_frame_num} to {end_frame_num}...")

        if not self._ensure_chunks():
            return

        # write 4K videos
        if os.path.exists("temp_dir"):
            num_of_video_chunks_redact = end_video_idx + 1 - start_video_idx
            
            count = 0
            for v_idx in range(start_video_idx, end_video_idx+1):
                count += 1
                self.print_console_win(f"Resetting {count}/{num_of_video_chunks_redact} video chunks...")

                in_video_Redact = cv2.VideoCapture(f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
                reset_video = cv2.VideoCapture(f"temp_dir/raw/4K/video_{v_idx+1}.mp4")
                fps = in_video_Redact.get(cv2.CAP_PROP_FPS)
                frame_w = int(in_video_Redact.get(cv2.CAP_PROP_FRAME_WIDTH))
                frame_h = int(in_video_Redact.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out_video_Redact_4K = cv2.VideoWriter(f"temp_dir/redact/4K/video_{v_idx+1}-temp.mp4", fourcc=fourcc, fps=fps, frameSize=(frame_w, frame_h))
                out_video_Redact_720p = cv2.VideoWriter(f"temp_dir/redact/720p/video_{v_idx+1}-temp.mp4", fourcc=fourcc, fps=fps, frameSize=(1280, 720))
                
                while True:
                    ret, f = in_video_Redact.read()
                    _, reset_f = reset_video.read()
                    if not ret:
                        break

                    if (v_idx == start_video_idx) and (v_idx == end_video_idx):  # start and end frames in the same video chunk
                        if (start_frame_idx <= in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 <= end_frame_idx):
                            f = reset_f
                    elif (v_idx == start_video_idx): # start frame in this video chunk
                        if (in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 >= start_frame_idx):
                            f = reset_f
                    elif (v_idx == end_video_idx): # end frame in this video chunk
                        if (in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 <= end_frame_idx):
                            f = reset_f
                    elif (start_video_idx < v_idx < end_video_idx): # reset entire video chunk
                        f = reset_f

                    # write frames
                    f_720p = cv2.resize(f, (1280, 720))
                    out_video_Redact_4K.write(f)
                    out_video_Redact_720p.write(f_720p)
                
                # release videos
                out_video_Redact_4K.release()
                out_video_Redact_720p.release()
                in_video_Redact.release()

                # move temp file and replace old video
                shutil.move(f"temp_dir/redact/4K/video_{v_idx+1}-temp.mp4", f"temp_dir/redact/4K/video_{v_idx+1}.mp4")

                # 720p --> release from the list, replace old, and read the new video
                self.video_chunks[v_idx].release()
                shutil.move(f"temp_dir/redact/720p/video_{v_idx+1}-temp.mp4", f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
                self.video_chunks[v_idx] = cv2.VideoCapture(f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
            
            # set frame pos to current frame view in canvas.
            video_idx = (self.frame_num-1)//self.frames_per_video_chunk
            frame_idx = (self.frame_num-1)%self.frames_per_video_chunk
            self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            self.print_console_win("Finished resetting...")
        else:
            self.print_console_win("Video chunks folder not found: ./temp_dir")

    def reset_with_face_redact(self):
        """
        reset with face redact frames

        """
        if (self.redact_start_frame_num.get() == '') or (self.redact_end_frame_num.get() == ''):
            self.print_console_win("Start frame or end frame is not selected.")
            return

        # start frame details
        start_frame_num = int(self.redact_start_frame_num.get())
        start_video_idx = (start_frame_num-1)//self.frames_per_video_chunk
        start_frame_idx = (start_frame_num-1)%self.frames_per_video_chunk
        
        # end frame details
        end_frame_num = int(self.redact_end_frame_num.get())
        end_video_idx = (end_frame_num-1)//self.frames_per_video_chunk
        end_frame_idx = (end_frame_num-1)%self.frames_per_video_chunk
        self.print_console_win(f"Face Redact: Resetting frames {start_frame_num} to {end_frame_num}...")

        if not self._ensure_chunks():
            return

        # write 4K videos
        if os.path.exists("temp_dir"):
            num_of_video_chunks_redact = end_video_idx + 1 - start_video_idx
            
            count = 0
            for v_idx in range(start_video_idx, end_video_idx+1):
                count += 1
                self.print_console_win(f"Resetting {count}/{num_of_video_chunks_redact} video chunks...")

                in_video_Redact = cv2.VideoCapture(f"temp_dir/redact/4K/video_{v_idx+1}.mp4")
                reset_video = cv2.VideoCapture(f"temp_dir/face/4K/video_{v_idx+1}.mp4")
                fps = in_video_Redact.get(cv2.CAP_PROP_FPS)
                frame_w = int(in_video_Redact.get(cv2.CAP_PROP_FRAME_WIDTH))
                frame_h = int(in_video_Redact.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out_video_Redact_4K = cv2.VideoWriter(f"temp_dir/redact/4K/video_{v_idx+1}-temp.mp4", fourcc=fourcc, fps=fps, frameSize=(frame_w, frame_h))
                out_video_Redact_720p = cv2.VideoWriter(f"temp_dir/redact/720p/video_{v_idx+1}-temp.mp4", fourcc=fourcc, fps=fps, frameSize=(1280, 720))
                
                while True:
                    ret, f = in_video_Redact.read()
                    _, reset_f = reset_video.read()
                    if not ret:
                        break

                    if (v_idx == start_video_idx) and (v_idx == end_video_idx):  # start and end frames in the same video chunk
                        if (start_frame_idx <= in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 <= end_frame_idx):
                            f = reset_f
                    elif (v_idx == start_video_idx): # start frame in this video chunk
                        if (in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 >= start_frame_idx):
                            f = reset_f
                    elif (v_idx == end_video_idx): # end frame in this video chunk
                        if (in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 <= end_frame_idx):
                            f = reset_f
                    elif (start_video_idx < v_idx < end_video_idx): # reset entire video chunk
                        f = reset_f

                    # write frames
                    f_720p = cv2.resize(f, (1280, 720))
                    out_video_Redact_4K.write(f)
                    out_video_Redact_720p.write(f_720p)
                
                # release videos
                out_video_Redact_4K.release()
                out_video_Redact_720p.release()
                in_video_Redact.release()

                # move temp file and replace old video
                shutil.move(f"temp_dir/redact/4K/video_{v_idx+1}-temp.mp4", f"temp_dir/redact/4K/video_{v_idx+1}.mp4")

                # 720p --> release from the list, replace old, and read the new video
                self.video_chunks[v_idx].release()
                shutil.move(f"temp_dir/redact/720p/video_{v_idx+1}-temp.mp4", f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
                self.video_chunks[v_idx] = cv2.VideoCapture(f"temp_dir/redact/720p/video_{v_idx+1}.mp4")
            
            # set frame pos to current frame view in canvas.
            video_idx = (self.frame_num-1)//self.frames_per_video_chunk
            frame_idx = (self.frame_num-1)%self.frames_per_video_chunk
            self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            self.print_console_win("Finished resetting...")
        else:
            self.print_console_win("Video chunks folder not found: ./temp_dir")

    def redaction_reset_fn(self):
        """
        Redaction features
            1. static  — logs bbox + frame range, then writes to chunks
            2. tracker — same
            3. raw reset — removes a logged entry from chunks
            4. face reset — same

        The player display always uses the raw cap — chunks are only
        written during redaction and read back only at export time.
        """
        self.play_pause_toggle = False
        redact_type = str(self.redact_type.get())

        # Log the operation so we know what was applied
        if redact_type in ("Static", "Tracker"):
            try:
                start_f = int(self.redact_start_frame_num.get())
                end_f   = int(self.redact_end_frame_num.get())
                self.redaction_log.append({
                    "type":        redact_type,
                    "start_frame": start_f,
                    "end_frame":   end_f,
                    "bbox":        (self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2),
                })
                self.print_console_win(
                    f"[Log] {redact_type} redaction: frames {start_f}–{end_f} "
                    f"bbox=({self.bbox_x1},{self.bbox_y1},{self.bbox_x2},{self.bbox_y2})")
            except (ValueError, AttributeError):
                pass

        if redact_type == "Static":
            self.static_redaction()
        elif redact_type == "Tracker":
            self.tracker_redaction()
        elif redact_type == "Reset - Raw":
            self.reset_with_raw()
        elif redact_type == "Reset - Face Redact":
            self.reset_with_face_redact()
        
    def export_fn(self):
        """
        Export redacted video

        """
        if not self.feeds:
            self.print_console_win("No feeds loaded. Nothing to export.")
            return

        out_dir = filedialog.askdirectory(initialdir="./")
        out_file_name = os.path.basename(self.feeds[0].file_path).split(".")[0] + "_redacted.mp4"
        out_file_path = os.path.join(out_dir, out_file_name)
        self.print_console_win(f"Exporting to {out_file_path}...")

        with open("./temp_dir/videos.txt", "w") as f:
            for idx in range(1, self.num_of_video_chunks+1):
                f.write(f"file 'redact/4K/video_{idx}.mp4'\n")
        
        # concat video chunks
        command = ["ffmpeg",
                   "-f", "concat",
                   "-safe", "0",
                   "-i", "./temp_dir/videos.txt",
                   "-c", "copy",
                   out_file_path]

        subprocess.run(command, check=True)
        self.print_console_win("finished exporting...")


if __name__ == "__main__":
    root = tk.Tk()
    root.minsize(width=1920, height=1080)
    redact_player = RedactPlayer(root=root)
    root.mainloop()

    # cleanup
    if os.path.exists("temp_dir"):
        shutil.rmtree("temp_dir")
    if os.path.exists("temp_dir_face"):
        shutil.rmtree("temp_dir_face")