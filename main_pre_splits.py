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
import numpy as np
import subprocess
from my_utils import get_filepaths, validate_video_sets, get_disp_timestamp, \
    mask_video, convert_h265_to_mp4, reset_frames, multi_mask_video, \
    reset_bbox_frames


class RedactPlayer:
    def __init__(self, root):
        self.root = root
        self.root.title("Redact Player")

        # video chunks
        self.videos_folder_path = None
        self.video_chunks_names = []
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
        self.lbl_video_folder_path = None
        self.lbl_video_folder_path_disp_txt = "Select folder with video splits:"
        self.play_pause_toggle = False
        self.fwd = False
        self.bwd = False
        self.next_frame = False
        self.prev_frame = False

        # static redaction hold metadata
        self.hold_static_metadata = {}

        # cosmetic - spacing & font
        self.pad_x, self.pad_y = 3, 3
        self.font_14I = ("Helvetica", 14, "bold", "italic")

        # widgets
        self.create_windows()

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

        # videos folder label
        self.lbl_video_folder_path = tk.Label(self.root, text=self.lbl_video_folder_path_disp_txt, bg="cadetblue2", height=1, font=self.font_14I, fg="gray7")
        self.lbl_video_folder_path.grid(column=0, row=0, sticky=tk.NSEW, columnspan=5, padx=self.pad_x, pady=self.pad_y)
        
        # Create a button that calls folder selection function
        self.btn_choose_folder = tk.Button(self.root, text="Choose Video Folder", command=self.choose_folder_path_fn, font=self.font_14I)
        self.btn_choose_folder.grid(column=5, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        
        # frame number
        self.lbl_frame_num = tk.Label(self.root, text=f"Frame# {0}", bg="cyan3", font=self.font_14I, fg="gray7")
        self.lbl_frame_num.grid(column=5, row=1, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        # next frame button
        self.btn_next_frame = tk.Button(self.root, text="Next Frame", command=self.next_frame_fn, font=self.font_14I)
        self.btn_next_frame.grid(column=5, row=2, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        self.root.bind("<Right>", lambda event: self.btn_next_frame.invoke())


        # Create a button for play/pause video
        self.btn_ply_pause = tk.Button(self.root, text="Play/Pause", command=self.play_pause_fn, font=self.font_14I)
        self.btn_ply_pause.grid(column=5, row=3, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        self.root.bind("<space>", lambda event: self.btn_ply_pause.invoke())

        # prev frame button
        self.btn_prev_frame = tk.Button(self.root, text="Prev. Frame", command=self.prev_frame_fn, font=self.font_14I)
        self.btn_prev_frame.grid(column=5, row=4, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        self.root.bind("<Left>", lambda event: self.btn_prev_frame.invoke())
        
        # timeline
        curr_t = f"{0:02d}:{0:02d}:{0:02d}"
        total_dur = f"{0:02d}:{0:02d}:{0:02d}"
        self.lbl_timeline = tk.Label(self.root, text=f"Timeline: {curr_t}\\{total_dur}", bg="cyan3", 
                                     font=self.font_14I, fg="gray7", width=10)
        self.lbl_timeline.grid(column=0, row=7, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        # playback speed Frame
        self.playback_frame = tk.Frame(self.root, bg="cadetblue", width=20)
        self.playback_frame.grid(column=1, row=7, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.lbl_playback = tk.Label(self.playback_frame, text="Playback", font=self.font_14I, fg="gray7", width=10)
        self.lbl_playback.grid(column=0, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        
        self.playback_speed = tk.StringVar()
        self.playback_speed_cbox = ttk.Combobox(self.playback_frame, textvariable=self.playback_speed, 
                                                values=['0.25x', '0.5x', '1x', '2x', '3x'], state="readonly", 
                                                font=self.font_14I, justify="center", width=5)
        self.playback_speed_cbox.set("1x")
        self.playback_speed_cbox.grid(column=1, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.playback_frame.grid_rowconfigure(0, weight=1)

        # Jump to a specific timestamp - spinboxes Frame
        self.jump_frame = tk.Frame(self.root, bg="cadetblue")
        self.jump_frame.grid(column=2, row=7, sticky=tk.NSEW, columnspan=3, padx=self.pad_x, pady=self.pad_y)
        
        self.spin_hh = tk.Spinbox(self.jump_frame, from_=0, to=5, font=self.font_14I, width=3)
        self.spin_hh.grid(column=0, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        self.spin_lbl_hh = tk.Label(self.jump_frame, text="hrs", font=self.font_14I, fg="gray7", width=5)
        self.spin_lbl_hh.grid(column=1, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.spin_mm = tk.Spinbox(self.jump_frame, from_=0, to=59, font=self.font_14I, width=3)
        self.spin_mm.grid(column=2, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        self.spin_lbl_mm = tk.Label(self.jump_frame, text="mins", font=self.font_14I, fg="gray7", width=5)
        self.spin_lbl_mm.grid(column=3, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.spin_ss = tk.Spinbox(self.jump_frame, from_=0, to=59, font=self.font_14I, width=3)
        self.spin_ss.grid(column=4, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        self.spin_lbl_ss = tk.Label(self.jump_frame, text="secs", font=self.font_14I, fg="gray7", width=5)
        self.spin_lbl_ss.grid(column=5, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.btn_jump = tk.Button(self.jump_frame, text="Jump", command=self.jump_fn, font=self.font_14I)
        self.btn_jump.grid(column=6, row=0, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        
        self.jump_frame.grid_rowconfigure(0, weight=1)
        self.jump_frame.grid_columnconfigure(6, weight=1)

        # canvas
        self.img_cnvs = tk.Canvas(self.root, width=1280, height=720, bg="gray33")
        self.img_cnvs.grid(column=0, row=1, sticky=tk.NSEW, rowspan=6, columnspan=5, padx=self.pad_x, pady=self.pad_y)
        self.root.update_idletasks()
        self.update_frame()

        # bbox
        self.bbox = None
        self.bbox_x1, self.bbox_y1 = 0, 0
        self.bbox_x2, self.bbox_y2 = 0, 0
        self.img_cnvs.bind("<ButtonPress-1>", self.canvas_btn_press)
        self.img_cnvs.bind("<B1-Motion>", self.canvas_motion)
        self.img_cnvs.bind("<ButtonRelease-1>", self.canvas_btn_release)

        # Redaction Frame
        self.redact_frame = tk.Frame(self.root, bg="RoyalBlue3", width=25)
        self.redact_frame.grid(column=5, row=6, sticky=tk.NSEW, rowspan=3, padx=self.pad_x, pady=self.pad_y)

        self.lbl_redact = tk.Label(self.redact_frame, text="Redact ROI / Reset Frames", font=self.font_14I, background="RosyBrown3")
        self.lbl_redact.grid(column=0, row=0, sticky=tk.NSEW, columnspan=3, padx=self.pad_x, pady=self.pad_y)

        self.lbl_redact_type = tk.Label(self.redact_frame, text="Type", font=self.font_14I, fg="gray7", width=10)
        self.lbl_redact_type.grid(column=0, row=1, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        
        self.redact_type = tk.StringVar()
        self.redact_type_cbox = ttk.Combobox(self.redact_frame, textvariable=self.redact_type, 
                                      values=['Static', 'Tracker', 'Reset-Bbox', 'Reset - Raw', 'Reset - Face Redact'], state="readonly", 
                                      font=self.font_14I, justify="center", width=15)
        self.redact_type_cbox.set('Static')
        self.redact_type_cbox.grid(column=1, row=1, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.lbl_start_frame_num = tk.Label(self.redact_frame, text="Start Frame#", font=self.font_14I, fg="gray7", width=15)
        self.lbl_start_frame_num.grid(column=0, row=2, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.lbl_end_frame_num = tk.Label(self.redact_frame, text="End Frame#", font=self.font_14I, fg="gray7", width=15)
        self.lbl_end_frame_num.grid(column=0, row=3, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        
        self.redact_start_frame_num = tk.StringVar()
        self.redact_end_frame_num = tk.StringVar()
        
        self.redact_start_frame_num_entry = tk.Entry(self.redact_frame, textvariable=self.redact_start_frame_num, font=self.font_14I, justify="center", width=7)
        self.redact_start_frame_num_entry.grid(column=1, row=2, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.redact_end_frame_num_entry = tk.Entry(self.redact_frame, textvariable=self.redact_end_frame_num, font=self.font_14I, justify="center", width=7)
        self.redact_end_frame_num_entry.grid(column=1, row=3, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        # Create a button for holding static metadata
        btn_hold_static = tk.Button(self.redact_frame, text="Hold Static", command=self.hold_static_fn, font=self.font_14I)
        btn_hold_static.grid(column=2, row=1, sticky=tk.NSEW, rowspan=1, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        self.root.bind("<s>", lambda event: btn_hold_static.invoke())

        # Create a button for holding static metadata
        btn_hold_frame_static = tk.Button(self.redact_frame, text="Hold Frame Static", command=self.hold_frame_static_fn, font=self.font_14I)
        btn_hold_frame_static.grid(column=2, row=2, sticky=tk.NSEW, rowspan=1, columnspan=1, padx=self.pad_x, pady=self.pad_y)
        self.root.bind("<f>", lambda event: btn_hold_frame_static.invoke())

        # Create a button for redaction
        btn_redact = tk.Button(self.redact_frame, text="Redact/Reset", command=self.redaction_reset_fn, font=self.font_14I)
        btn_redact.grid(column=2, row=3, sticky=tk.NSEW, rowspan=1, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        self.redact_frame.grid_rowconfigure(0, weight=1)
        self.redact_frame.grid_rowconfigure(1, weight=1)
        self.redact_frame.grid_rowconfigure(2, weight=1)
        self.redact_frame.grid_columnconfigure(0, weight=1)
        self.redact_frame.grid_columnconfigure(1, weight=1)
        self.redact_frame.grid_columnconfigure(2, weight=1)
        
        # Export final video
        self.btn_export = tk.Button(self.root, text="Export", command=self.export_fn, bg="dark olive green", font=self.font_14I, fg="gray7")
        self.btn_export.grid(column=5, row=9, sticky=tk.NSEW, columnspan=1, padx=self.pad_x, pady=self.pad_y)

        # console widget
        self.console_win = st.ScrolledText(self.root, font=self.font_14I, height=4, wrap=tk.WORD)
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

    def choose_folder_path_fn(self):
        """
        dialog tab: to choose a folder path
        """
        self.videos_folder_path = filedialog.askdirectory(initialdir="./")
        if len(self.videos_folder_path):
            self.lbl_video_folder_path.configure(text=self.videos_folder_path)
        else:
            self.lbl_video_folder_path.configure(text=self.lbl_video_folder_path_disp_txt)

    def play_pause_fn(self):
        """
        
        Play/Pause toggle
        """
        
        if not len(self.video_chunks):
            print(f"{self.videos_folder_path=}")
            files_face_redacted = get_filepaths(os.path.join(self.videos_folder_path, "face", "4K"))
            files_raw = get_filepaths(os.path.join(self.videos_folder_path, "raw", "4K"))
            videos_metadata = validate_video_sets(files1=files_face_redacted,
                                                  files2=files_raw)
            print(f"{files_face_redacted=}")
            print(f"{files_raw=}")
            print(f"{videos_metadata=}")

            # metadata
            self.fps = videos_metadata['fps']
            self.frame_w = videos_metadata['frame_w']
            self.frame_h = videos_metadata['frame_h']
            self.total_frames = videos_metadata['total_frames_count']
            self.num_of_video_chunks = videos_metadata['number_of_videos']
            self.frames_per_video_chunk = videos_metadata['frames_count'][0]
            self.frame_update_sleep_ms = 1000.0/self.fps
            
            total_dur_hr, total_dur_min, total_dur_secs = get_disp_timestamp(self.total_frames/self.fps)
            self.total_dur = f"{total_dur_hr:02d}:{total_dur_min:02d}:{total_dur_secs:02d}"

            self.print_console_win(f"Videos Folder: {self.videos_folder_path}")
            self.print_console_win(f"Frame Width: {self.frame_w}")
            self.print_console_win(f"Frame Height: {self.frame_h}")
            self.print_console_win(f"FPS: {self.fps}")
            self.print_console_win(f"Total Frames#: {self.total_frames}")
            self.print_console_win(f"Duration: {self.total_dur}")

            # duplicate to redact folder
            shutil.copytree(os.path.join(self.videos_folder_path, "face"), os.path.join(self.videos_folder_path, "redact"))

            # video files - basenames; and initialize video reader
            self.video_chunks_names = [os.path.basename(x) for x in get_filepaths(os.path.join(self.videos_folder_path, "redact", "720p"))]
            for video_chunk_name in self.video_chunks_names:
                self.video_chunks.append(cv2.VideoCapture(os.path.join(self.videos_folder_path, "redact", "720p", video_chunk_name)))

        # play/pause
        if len(self.video_chunks) and (not self.play_pause_toggle):
            self.play_pause_toggle = True
        else:
            self.play_pause_toggle = False

    def update_frame(self):
        """
        Update frame - infinte loop
            - adjust playback speed
            - goto previous frame
            - goto next frame
            - jump to timestamp: automatically will be taken care by frame_num

        """
        if self.play_pause_toggle and (self.frame_num <= self.total_frames):
            # playback speed
            playback_speed = self.playback_speed.get()
            buffer_ms = 5 # for performing other operations in the loop
            if playback_speed == "3x":
                sleep_time_ms = int(self.frame_update_sleep_ms/3) - buffer_ms
            elif playback_speed == "2x":
                sleep_time_ms = int(self.frame_update_sleep_ms/2) - buffer_ms
            elif playback_speed == "0.5x":
                sleep_time_ms = int(self.frame_update_sleep_ms*2) - buffer_ms
            elif playback_speed == "0.25x":
                sleep_time_ms = int(self.frame_update_sleep_ms*4) - buffer_ms
            else:
                sleep_time_ms = int(self.frame_update_sleep_ms) - buffer_ms
        else:
            sleep_time_ms = 500

        sleep_time_ms = max(1, sleep_time_ms)  # at least 1 ms sleep time

        if len(self.video_chunks) and \
            (self.play_pause_toggle or self.next_frame or self.prev_frame) and \
                (self.frame_num <= self.total_frames):

            # next and prev. frame flag
            self.next_frame = False
            self.prev_frame = False

            # video chuck index and frame index
            video_idx = (self.frame_num-1)//self.frames_per_video_chunk
            # frame_idx = (self.frame_num-1)%self.frames_per_video_chunk
            
            # get frame
            # self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame_bgr = self.video_chunks[video_idx].read()
            if ret:
                self.lbl_frame_num.configure(text=f"Frame# {self.frame_num}")
                frame_timestamp_s = self.frame_num/self.fps
                frame_t_hr, frame_t_min, frame_t_s = self.get_disp_timestamp(frame_timestamp_s)
                curr_frame_t = f"{frame_t_hr:02d}:{frame_t_min:02d}:{frame_t_s:02d}"
                self.lbl_timeline.configure(text=f"Timeline: {curr_frame_t}\\{self.total_dur}")

                image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image_rgb)
                tk_image = ImageTk.PhotoImage(pil_image)

                canvas_w = self.img_cnvs.winfo_width()
                canvas_h = self.img_cnvs.winfo_height()
                self.img_cnvs.create_image(canvas_w//2, canvas_h//2, image=tk_image, anchor=tk.CENTER)
                self.img_cnvs.image_ref = tk_image

                # next frame number
                self.frame_num += 1
        self.root.after(sleep_time_ms, self.update_frame)
    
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
        self.next_frame = True
        self.play_pause_toggle = False

    def prev_frame_fn(self):
        """
        Goto previous frame

        """
        self.prev_frame = True
        self.play_pause_toggle = False
        self.frame_num = max(1, self.frame_num-2)

        # video chuck index and frame index. Set pos of VideoReader
        video_idx = (self.frame_num-1)//self.frames_per_video_chunk
        frame_idx = (self.frame_num-1)%self.frames_per_video_chunk
        self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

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
                self.print_console_win(f"Jumping to {hh:02d}:{mm:02d}:{ss:02d}")

                # update variables to be used in update_frame method
                # video chuck index and frame index
                self.frame_num = jump_frame_num
                video_idx = (self.frame_num-1)//self.frames_per_video_chunk
                frame_idx = (self.frame_num-1)%self.frames_per_video_chunk

                # set frame pos in video chunks
                self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                for idx in range(video_idx+1, len(self.video_chunks)):
                    self.video_chunks[idx].set(cv2.CAP_PROP_POS_FRAMES, 0)

            else:
                self.print_console_win(f"Selected timestamp {hh:02d}:{mm:02d}:{ss:02d} is outside the range.")

    def print_console_win(self, message):
        """
        
        print to gui console window
        """
        self.console_win.insert(tk.END, message+"\n")
        self.console_win.see(tk.END)
        self.console_win.update()

    def static_redaction(self):
        """
        
        static area redaction
        """

        if len(self.hold_static_metadata) > 0:
            # mask all frames in hold
            num_of_video_chunks_redact = len(self.hold_static_metadata)
            count = 0
            for v_idx, mask_metadata in self.hold_static_metadata.items():
                count += 1
                self.print_console_win(f"Redacting {count}/{num_of_video_chunks_redact} video chunks...")
                        
                in_video_Redact_4K =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx])
                in_video_Redact_720p =  os.path.join(self.videos_folder_path, "redact", "720p", self.video_chunks_names[v_idx])
                out_video_Redact_4K_h265 =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx].split(".")[0]+"-temp.h265")
                out_video_Redact_4K =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx].split(".")[0]+"-temp.mp4")
                out_video_Redact_720p =  os.path.join(self.videos_folder_path, "redact", "720p", self.video_chunks_names[v_idx].split(".")[0]+"-temp.mp4")

                # mask
                multi_mask_video(in_video_Redact_4K, out_video_Redact_4K_h265, mask_metadata, batch_size=32)
                convert_h265_to_mp4(out_video_Redact_4K_h265, self.fps, out_video_Redact_4K, out_video_Redact_720p)
                os.remove(out_video_Redact_4K_h265)

                # move temp file and replace old video
                shutil.move(out_video_Redact_4K, in_video_Redact_4K)

                # 720p --> release from the list, replace old, and read the new video
                self.video_chunks[v_idx].release()
                shutil.move(out_video_Redact_720p, in_video_Redact_720p)
                self.video_chunks[v_idx] = cv2.VideoCapture(in_video_Redact_720p)
                
            # set frame pos to current frame view in canvas.
            video_idx = (self.frame_num-1)//self.frames_per_video_chunk
            frame_idx = (self.frame_num-1)%self.frames_per_video_chunk
            self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            self.print_console_win("Finished redacting...")


            self.hold_static_metadata = {}
            return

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

        # mask
        mask_bbox = [self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2]

        # write 4K videos
        num_of_video_chunks_redact = end_video_idx + 1 - start_video_idx
        count = 0
        for v_idx in range(start_video_idx, end_video_idx+1):
            count += 1
            self.print_console_win(f"Redacting {count}/{num_of_video_chunks_redact} video chunks...")
            
            in_video_Redact_4K =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx])
            in_video_Redact_720p =  os.path.join(self.videos_folder_path, "redact", "720p", self.video_chunks_names[v_idx])
            out_video_Redact_4K_h265 =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx].split(".")[0]+"-temp.h265")
            out_video_Redact_4K =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx].split(".")[0]+"-temp.mp4")
            out_video_Redact_720p =  os.path.join(self.videos_folder_path, "redact", "720p", self.video_chunks_names[v_idx].split(".")[0]+"-temp.mp4")

            if (v_idx == start_video_idx) and (v_idx == end_video_idx):  # start and end frames in the same video chunk
                mask_video(in_video_Redact_4K, out_video_Redact_4K_h265, mask_bbox, start_frame_idx, end_frame_idx, batch_size=32)
            elif (v_idx == start_video_idx): # start frame in this video chunk
                mask_video(in_video_Redact_4K, out_video_Redact_4K_h265, mask_bbox, start_frame_idx, None, batch_size=32)
            elif (v_idx == end_video_idx): # end frame in this video chunk
                mask_video(in_video_Redact_4K, out_video_Redact_4K_h265, mask_bbox, None, end_frame_idx, batch_size=32)
            elif (start_video_idx < v_idx < end_video_idx): # redact entire video chunk
                mask_video(in_video_Redact_4K, out_video_Redact_4K_h265, mask_bbox, None, None, batch_size=32)
            
            convert_h265_to_mp4(out_video_Redact_4K_h265, self.fps, out_video_Redact_4K, out_video_Redact_720p)
            os.remove(out_video_Redact_4K_h265)

            # move temp file and replace old video
            shutil.move(out_video_Redact_4K, in_video_Redact_4K)
        
            # 720p --> release from the list, replace old, and read the new video
            self.video_chunks[v_idx].release()
            shutil.move(out_video_Redact_720p, in_video_Redact_720p)
            self.video_chunks[v_idx] = cv2.VideoCapture(in_video_Redact_720p)
        
        # set frame pos to current frame view in canvas.
        video_idx = (self.frame_num-1)//self.frames_per_video_chunk
        frame_idx = (self.frame_num-1)%self.frames_per_video_chunk
        self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        self.print_console_win("Finished redacting...")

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
                                f[y1:y2, x1:x2, :] = 128
                        elif (v_idx == start_video_idx): # start frame in this video chunk
                            if (in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 >= start_frame_idx):
                                f[y1:y2, x1:x2, :] = 128
                        elif (v_idx == end_video_idx): # end frame in this video chunk
                            if (in_video_Redact.get(cv2.CAP_PROP_POS_FRAMES)-1 <= end_frame_idx):
                                f[y1:y2, x1:x2, :] = 128
                        elif (start_video_idx < v_idx < end_video_idx): # redact entire video chunk
                            f[y1:y2, x1:x2, :] = 128
                    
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

    def reset_bbox_with_raw(self):
        """
        reset seleceted bbox area with raw frames
        """
        if (self.bbox_x1 == self.bbox_x2) or (self.bbox_y1 == self.bbox_y2):
            self.print_console_win("No bounding box selected.")
            return

        if (self.redact_start_frame_num.get() == '') or (self.redact_end_frame_num.get() == ''):
            self.print_console_win("Start frame or end frame is not selected.")
            return
        
        # bbox
        bbox = [self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2]

        # start frame details
        start_frame_num = int(self.redact_start_frame_num.get())
        start_video_idx = (start_frame_num-1)//self.frames_per_video_chunk
        start_frame_idx = (start_frame_num-1)%self.frames_per_video_chunk
        
        # end frame details
        end_frame_num = int(self.redact_end_frame_num.get())
        end_video_idx = (end_frame_num-1)//self.frames_per_video_chunk
        end_frame_idx = (end_frame_num-1)%self.frames_per_video_chunk
        self.print_console_win(f"Raw Bbox: Resetting frames {start_frame_num} to {end_frame_num}...")

        # write 4K videos
        num_of_video_chunks_redact = end_video_idx + 1 - start_video_idx
        
        count = 0
        for v_idx in range(start_video_idx, end_video_idx+1):
            count += 1
            self.print_console_win(f"Resetting {count}/{num_of_video_chunks_redact} video chunks...")

            in_video_Redact_4K =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx])
            reset_video_Redact_4K =  os.path.join(self.videos_folder_path, "raw", "4K", self.video_chunks_names[v_idx])
            in_video_Redact_720p =  os.path.join(self.videos_folder_path, "redact", "720p", self.video_chunks_names[v_idx])
            out_video_Redact_4K_h265 =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx].split(".")[0]+"-temp.h265")
            out_video_Redact_4K =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx].split(".")[0]+"-temp.mp4")
            out_video_Redact_720p =  os.path.join(self.videos_folder_path, "redact", "720p", self.video_chunks_names[v_idx].split(".")[0]+"-temp.mp4")

            if (v_idx == start_video_idx) and (v_idx == end_video_idx):  # start and end frames in the same video chunk
                reset_bbox_frames(in_video_Redact_4K, reset_video_Redact_4K, out_video_Redact_4K_h265, start_frame_idx, end_frame_idx, bbox, batch_size=32)
            elif (v_idx == start_video_idx): # start frame in this video chunk
                reset_bbox_frames(in_video_Redact_4K, reset_video_Redact_4K, out_video_Redact_4K_h265, start_frame_idx, None, bbox, batch_size=32)
            elif (v_idx == end_video_idx): # end frame in this video chunk
                reset_bbox_frames(in_video_Redact_4K, reset_video_Redact_4K, out_video_Redact_4K_h265, None, end_frame_idx, bbox, batch_size=32)
            elif (start_video_idx < v_idx < end_video_idx): # redact entire video chunk
                reset_bbox_frames(in_video_Redact_4K, reset_video_Redact_4K, out_video_Redact_4K_h265, None, None, bbox, batch_size=32)
            
            convert_h265_to_mp4(out_video_Redact_4K_h265, self.fps, out_video_Redact_4K, out_video_Redact_720p)
            os.remove(out_video_Redact_4K_h265)

            # move temp file and replace old video
            shutil.move(out_video_Redact_4K, in_video_Redact_4K)
        
            # 720p --> release from the list, replace old, and read the new video
            self.video_chunks[v_idx].release()
            shutil.move(out_video_Redact_720p, in_video_Redact_720p)
            self.video_chunks[v_idx] = cv2.VideoCapture(in_video_Redact_720p)
        
        # set frame pos to current frame view in canvas.
        video_idx = (self.frame_num-1)//self.frames_per_video_chunk
        frame_idx = (self.frame_num-1)%self.frames_per_video_chunk
        self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        self.print_console_win("Finished resetting...")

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

        # write 4K videos
        num_of_video_chunks_redact = end_video_idx + 1 - start_video_idx
        
        count = 0
        for v_idx in range(start_video_idx, end_video_idx+1):
            count += 1
            self.print_console_win(f"Resetting {count}/{num_of_video_chunks_redact} video chunks...")

            in_video_Redact_4K =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx])
            reset_video_Redact_4K =  os.path.join(self.videos_folder_path, "raw", "4K", self.video_chunks_names[v_idx])
            in_video_Redact_720p =  os.path.join(self.videos_folder_path, "redact", "720p", self.video_chunks_names[v_idx])
            out_video_Redact_4K_h265 =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx].split(".")[0]+"-temp.h265")
            out_video_Redact_4K =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx].split(".")[0]+"-temp.mp4")
            out_video_Redact_720p =  os.path.join(self.videos_folder_path, "redact", "720p", self.video_chunks_names[v_idx].split(".")[0]+"-temp.mp4")

            if (v_idx == start_video_idx) and (v_idx == end_video_idx):  # start and end frames in the same video chunk
                reset_frames(in_video_Redact_4K, reset_video_Redact_4K, out_video_Redact_4K_h265, start_frame_idx, end_frame_idx, batch_size=32)
            elif (v_idx == start_video_idx): # start frame in this video chunk
                reset_frames(in_video_Redact_4K, reset_video_Redact_4K, out_video_Redact_4K_h265, start_frame_idx, None, batch_size=32)
            elif (v_idx == end_video_idx): # end frame in this video chunk
                reset_frames(in_video_Redact_4K, reset_video_Redact_4K, out_video_Redact_4K_h265, None, end_frame_idx, batch_size=32)
            elif (start_video_idx < v_idx < end_video_idx): # redact entire video chunk
                reset_frames(in_video_Redact_4K, reset_video_Redact_4K, out_video_Redact_4K_h265, None, None, batch_size=32)
            
            convert_h265_to_mp4(out_video_Redact_4K_h265, self.fps, out_video_Redact_4K, out_video_Redact_720p)
            os.remove(out_video_Redact_4K_h265)

            # move temp file and replace old video
            shutil.move(out_video_Redact_4K, in_video_Redact_4K)
        
            # 720p --> release from the list, replace old, and read the new video
            self.video_chunks[v_idx].release()
            shutil.move(out_video_Redact_720p, in_video_Redact_720p)
            self.video_chunks[v_idx] = cv2.VideoCapture(in_video_Redact_720p)
        
        # set frame pos to current frame view in canvas.
        video_idx = (self.frame_num-1)//self.frames_per_video_chunk
        frame_idx = (self.frame_num-1)%self.frames_per_video_chunk
        self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        self.print_console_win("Finished resetting...")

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

        # write 4K videos
        num_of_video_chunks_redact = end_video_idx + 1 - start_video_idx
        count = 0
        for v_idx in range(start_video_idx, end_video_idx+1):
            count += 1
            self.print_console_win(f"Resetting {count}/{num_of_video_chunks_redact} video chunks...")

            in_video_Redact_4K =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx])
            reset_video_Redact_4K =  os.path.join(self.videos_folder_path, "face", "4K", self.video_chunks_names[v_idx])
            in_video_Redact_720p =  os.path.join(self.videos_folder_path, "redact", "720p", self.video_chunks_names[v_idx])
            out_video_Redact_4K_h265 =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx].split(".")[0]+"-temp.h265")
            out_video_Redact_4K =  os.path.join(self.videos_folder_path, "redact", "4K", self.video_chunks_names[v_idx].split(".")[0]+"-temp.mp4")
            out_video_Redact_720p =  os.path.join(self.videos_folder_path, "redact", "720p", self.video_chunks_names[v_idx].split(".")[0]+"-temp.mp4")

            if (v_idx == start_video_idx) and (v_idx == end_video_idx):  # start and end frames in the same video chunk
                reset_frames(in_video_Redact_4K, reset_video_Redact_4K, out_video_Redact_4K_h265, start_frame_idx, end_frame_idx, batch_size=32)
            elif (v_idx == start_video_idx): # start frame in this video chunk
                reset_frames(in_video_Redact_4K, reset_video_Redact_4K, out_video_Redact_4K_h265, start_frame_idx, None, batch_size=32)
            elif (v_idx == end_video_idx): # end frame in this video chunk
                reset_frames(in_video_Redact_4K, reset_video_Redact_4K, out_video_Redact_4K_h265, None, end_frame_idx, batch_size=32)
            elif (start_video_idx < v_idx < end_video_idx): # redact entire video chunk
                reset_frames(in_video_Redact_4K, reset_video_Redact_4K, out_video_Redact_4K_h265, None, None, batch_size=32)
            
            convert_h265_to_mp4(out_video_Redact_4K_h265, self.fps, out_video_Redact_4K, out_video_Redact_720p)
            os.remove(out_video_Redact_4K_h265)

            # move temp file and replace old video
            shutil.move(out_video_Redact_4K, in_video_Redact_4K)
        
            # 720p --> release from the list, replace old, and read the new video
            self.video_chunks[v_idx].release()
            shutil.move(out_video_Redact_720p, in_video_Redact_720p)
            self.video_chunks[v_idx] = cv2.VideoCapture(in_video_Redact_720p)
        
        # set frame pos to current frame view in canvas.
        video_idx = (self.frame_num-1)//self.frames_per_video_chunk
        frame_idx = (self.frame_num-1)%self.frames_per_video_chunk
        self.video_chunks[video_idx].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        self.print_console_win("Finished resetting...")

    def hold_frame_static_fn(self):
        if (self.bbox_x1 == self.bbox_x2) or (self.bbox_y1 == self.bbox_y2):
            self.print_console_win("No bounding box selected.")
            return

        # start frame details
        start_frame_num = int(self.frame_num-1)
        start_video_idx = (start_frame_num-1)//self.frames_per_video_chunk
        start_frame_idx = (start_frame_num-1)%self.frames_per_video_chunk

        # end frame details
        end_frame_num = int(self.frame_num-1)
        end_video_idx = (end_frame_num-1)//self.frames_per_video_chunk
        end_frame_idx = (end_frame_num-1)%self.frames_per_video_chunk
        self.print_console_win(f"Holding frame to redact #{self.frame_num-1}...")

        # mask
        mask_bbox = [self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2]

        for v_idx in range(start_video_idx, end_video_idx+1):
            if v_idx not in self.hold_static_metadata.keys():
                    self.hold_static_metadata[v_idx] = []
            if (v_idx == start_video_idx) and (v_idx == end_video_idx):  # start and end frames in the same video chunk       
                self.hold_static_metadata[v_idx].append({'mask': mask_bbox, 'frame_range': [start_frame_idx, end_frame_idx+1]})
            elif (v_idx == start_video_idx): # start frame in this video chunk
                self.hold_static_metadata[v_idx].append({'mask': mask_bbox, 'frame_range': [start_frame_idx, self.frames_per_video_chunk]})
            elif (v_idx == end_video_idx): # end frame in this video chunk
                self.hold_static_metadata[v_idx].append({'mask': mask_bbox, 'frame_range': [0, end_frame_idx+1]})
            elif (start_video_idx < v_idx < end_video_idx): # redact entire video chunk
                self.hold_static_metadata[v_idx].append({'mask': mask_bbox, 'frame_range': [0, self.frames_per_video_chunk]})

    def hold_static_fn(self):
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
        self.print_console_win(f"Holding frames to redact from {start_frame_num} to {end_frame_num}...")

        # mask
        mask_bbox = [self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2]

        for v_idx in range(start_video_idx, end_video_idx+1):
            if v_idx not in self.hold_static_metadata.keys():
                    self.hold_static_metadata[v_idx] = []
            if (v_idx == start_video_idx) and (v_idx == end_video_idx):  # start and end frames in the same video chunk       
                self.hold_static_metadata[v_idx].append({'mask': mask_bbox, 'frame_range': [start_frame_idx, end_frame_idx+1]})
            elif (v_idx == start_video_idx): # start frame in this video chunk
                self.hold_static_metadata[v_idx].append({'mask': mask_bbox, 'frame_range': [start_frame_idx, self.frames_per_video_chunk]})
            elif (v_idx == end_video_idx): # end frame in this video chunk
                self.hold_static_metadata[v_idx].append({'mask': mask_bbox, 'frame_range': [0, end_frame_idx+1]})
            elif (start_video_idx < v_idx < end_video_idx): # redact entire video chunk
                self.hold_static_metadata[v_idx].append({'mask': mask_bbox, 'frame_range': [0, self.frames_per_video_chunk]})

    def redaction_reset_fn(self):
        """
        Redaction features
            1. static
            2. tracker
            3. raw reset
            4. face reset

        """
        self.play_pause_toggle = False

        if str(self.redact_type.get()) == "Static":
            self.static_redaction()
        elif str(self.redact_type.get()) == "Tracker":
            self.tracker_redaction()
        elif str(self.redact_type.get()) == "Reset - Raw":
            self.reset_with_raw()
        elif str(self.redact_type.get()) == "Reset - Face Redact":
            self.reset_with_face_redact()
        elif str(self.redact_type.get()) == "Reset-Bbox":
            self.reset_bbox_with_raw()
        
    def export_fn(self):
        """
        
        Export redacted video
        """
        out_dir = filedialog.askdirectory(initialdir="./")
        out_file_name = "output_redacted_video.mp4"
        out_file_path = os.path.join(out_dir, out_file_name)
        out_no_audio_file_path = os.path.join(out_dir, "output_redacted_video_no_audio.mp4")
        out_audio_file = os.path.join(out_dir, "output_audio.m4a")
        self.print_console_win(f"Exporting to {out_file_path}...")

        # copy audio file
        shutil.copy2(os.path.join(self.videos_folder_path, "output_audio.m4a"), out_audio_file)

        os.makedirs(os.path.join(out_dir, "temp_out_dir"))
        videos_txt_file_path = os.path.join(out_dir, "temp_out_dir", "videos.txt")
        with open(videos_txt_file_path, "w") as f:
            for video_chunk_name in self.video_chunks_names:
                video_chunk_path = os.path.join(self.videos_folder_path, "redact", "4K", video_chunk_name)
                f.write(f"file '{video_chunk_path}'\n")
        
        # concat video chunks
        command = ["ffmpeg",
                   "-f", "concat",
                   "-safe", "0",
                   "-i", videos_txt_file_path,
                   "-c", "copy",
                   out_no_audio_file_path]
        subprocess.run(command, check=True)

        # attach audio
        command = ["ffmpeg",
                   "-y",
                   "-i", out_no_audio_file_path,
                   "-i", out_audio_file,
                   "-map", "0:v:0",
                   "-map", "1:a:0",
                   "-c:v", "copy",
                   "-c:a", "copy",
                   out_file_path]
        subprocess.run(command, check=True)
        
        shutil.rmtree(os.path.join(out_dir, "temp_out_dir")) #cleanup
        self.print_console_win("finished exporting...")

    def cleanup(self):
        if os.path.exists(os.path.join(self.videos_folder_path, "redact")):
            shutil.rmtree(os.path.join(self.videos_folder_path, "redact"))


if __name__ == "__main__":
    root = tk.Tk()
    root.minsize(width=1920, height=1080)
    redact_player = RedactPlayer(root=root)
    root.mainloop()
    redact_player.cleanup()
