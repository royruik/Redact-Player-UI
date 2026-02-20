"""
References
face model --> https://github.com/YapaLab/yolo-face

"""


import cv2
import time
import numpy as np
import math
from ultralytics import YOLO
import sys
from my_utils import get_disp_timestamp


if __name__=="__main__":
    # user inputs
    input_video_path = "materials\in\\66598-518836673.mp4"
    output_video_path = "materials\out\\66598-518836673_redacted.mp4"
    model_conf = 0.5
    batch_size = 128
    disp_batch_freq = 2

    # load model
    model = YOLO("yolov11l-face.pt")

    # read video and its metadata
    face_video = cv2.VideoCapture(input_video_path)
    if not face_video.isOpened():
        print(f"Error: Could not open video - {input_video_path}")
        sys.exit()
    face_fps = face_video.get(cv2.CAP_PROP_FPS)
    face_frame_w = int(face_video.get(cv2.CAP_PROP_FRAME_WIDTH))
    face_frame_h = int(face_video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    face_total_frames = int(face_video.get(cv2.CAP_PROP_FRAME_COUNT))

    total_dur_hr, total_dur_min, total_dur_secs = get_disp_timestamp(face_total_frames/face_fps)
    total_dur = f"{total_dur_hr:02d}:{total_dur_min:02d}:{total_dur_secs:02d}"

    # output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_face_video = cv2.VideoWriter(output_video_path, fourcc=fourcc, fps=face_fps, frameSize=(int(face_frame_w), int(face_frame_h)))

    print("Redacting faces...")
    print(f"Video: {input_video_path}")
    print(f"Frame Width: {face_frame_w}")
    print(f"Frame Height: {face_frame_h}")
    print(f"FPS: {face_fps}")
    print(f"Total Frames#: {face_total_frames}")
    print(f"Duration: {total_dur}")
    print(f"Model cut-off confidence: {model_conf}")
    print(f"Batch Size: {batch_size}")
    print(f"Output video: {output_video_path}")
                
    f_count = 0
    disp_f_count = 0
    t1 = time.time()
    batch_frames = []
    loop_start_t = time.time()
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
            results = model(batch_frames, verbose=False, conf=model_conf)
            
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
                p_dur_hr, p_dur_min, p_dur_secs = get_disp_timestamp(f_count/face_fps)
                dur_hr, dur_min, dur_secs = get_disp_timestamp(time.time()-loop_start_t)
                proccessed_video_dur = f"{p_dur_hr:02d}:{p_dur_min:02d}:{p_dur_secs:02d}"
                process_dur = f"{dur_hr:02d}:{dur_min:02d}:{dur_secs:02d}"
                print(f"Total processed frames={f_count}/{face_total_frames}; "
                      f"Current inference FPS is {disp_f_count/(t2-t1):.2f} based on past {disp_f_count} frames; "
                      f"Processed video duration - {proccessed_video_dur}; Processed time - {process_dur}")
                t1 = time.time()
                disp_f_count = 0

            batch_frames = []

    out_face_video.release()
    face_video.release()
    print("Finished face redaction!")
