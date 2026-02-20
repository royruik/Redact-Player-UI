import time
import numpy as np
import torch
import PyNvVideoCodec as nvc
from my_utils import rgb_to_yuv444_gpu, convert_h265_to_mp4, rgb_to_yuv420_nv12_gpu
from my_utils import StreamTee, get_iso_timestamp, get_disp_timestamp
import gc
from YoloFace import YoloFace
from ocsort_tracker.ocsort import OCSort
from kornia.utils import draw_rectangle
import numpy as np
import os
import sys
from enum import Enum
import cv2


def patch_dim(bbox_w, bbox_h, min_w_pix=100, max_w_pix=150, min_h_pix=25, max_h_pix=75):
    patch_w = int(min(max(0.95*bbox_w, min_w_pix), max_w_pix))
    patch_h = int(min(max(0.15*bbox_h, min_h_pix), max_h_pix))
    return patch_h, patch_w

def draw_bbox(frame_chw, bbox_xyxy, width, color, text=None, loc="LeftTop", min_text_size=20):
    # bbox
    x1, y1, x2, y2 = bbox_xyxy
    color = torch.tensor(color, device=frame_chw.device, dtype=frame_chw.dtype).view(3, 1, 1)
    frame_chw[:, y1:y1+width, x1:x2] = color
    frame_chw[:, y1:y2, x2-width:x2] = color
    frame_chw[:, y2-width:y2, x1:x2] = color
    frame_chw[:, y1:y2, x1:x1+width] = color

    # text
    if text is not None:
        patch_h, patch_w = patch_dim(x2-x1, y2-y1)

        # adjust patch dim based on frame dim
        _, _, frame_w = frame_chw.shape
        if loc == "LeftTop":
            if y1-patch_h < 0:
                patch_h = patch_h - abs(y1-patch_h)
            if x1+patch_w >= frame_w:
                patch_w = patch_w - ((x1+patch_w) - (frame_w-1))

        if loc == "BotRight":
            if y2-patch_h < 0:
                patch_h = patch_h - abs(y2-patch_h)
            if x2-patch_w < 0:
                patch_w = patch_w - abs(x2-patch_w)

        # add text only if patch is of min dimensions
        if (patch_h > min_text_size) and (patch_w > min_text_size):
            patch_img = np.zeros((patch_h, patch_w, 3), dtype=np.uint8)
            patch_img = cv2.putText(patch_img, f"{text}", (5, patch_h-5), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

            patch_img = np.transpose(patch_img, (2, 0, 1))
            patch_img = torch.as_tensor(patch_img, dtype=frame_chw.dtype, device=frame_chw.device)
            
            if loc == "BotRight":
                frame_chw[:, y2-patch_h:y2, x2-patch_w:x2] = patch_img
            elif loc == "LeftTop":
                frame_chw[:, y1-patch_h:y1, x1:x1+patch_w] = patch_img
    
    return frame_chw


class RUN_MODE(Enum):
    Redact = 1
    Info = 2


if __name__=="__main__":
    # user inputs
    input_video_path = "/workspace/materials/raw/FEVAR_001/RightCam/Concatenated/FEVAR_001_RightCam.mp4"
    input_video_path = "/workspace/materials/raw/FEVAR_001/RightCam/VideoChunks/FEVAR_001_RightCam_001.mp4"
    output_dir = f"/workspace/materials/FaceRedacted/FEVAR_001/RightCam/"
    mode = RUN_MODE.Redact
    model_path = "/workspace/yolov11l-face-torch-cuda.pt"
    model_conf = 0.2
    tracker_conf = 0.2
    bbox_expand_pixels = 0.1  # expand detected bbox each side by the provided value
    iou = 0.5
    batch_size = 64
    disp_batch_freq = 25
    preset = "P4"
    rc = "constqp"
    qp = 22
    out_file_base = os.path.basename(input_video_path).split(".")[0]

    # logs
    log_file_path = os.path.join(output_dir, f"Face_Redacted_{get_iso_timestamp()}.log")
    log_file = open(log_file_path, "w")
    sys.stdout = StreamTee(sys.__stdout__, log_file)
    sys.stderr = StreamTee(sys.__stderr__, log_file) 

    print(f"Start Timestamp: {get_iso_timestamp()}\n\n")
    print(f"Input video: {input_video_path}")
    print(f"output dir: {output_dir}")
    print(f"{model_path=}")
    print(f"{model_conf=}")
    print(f"{tracker_conf=}")
    print(f"{bbox_expand_pixels=}")
    print(f"{iou=}")
    print(f"{batch_size=}")
    print(f"{disp_batch_freq=}")
    print(f"{preset=}")
    print(f"{rc=}")
    print(f"{qp=}")

    # decoder
    decoder = nvc.SimpleDecoder(input_video_path, use_device_memory=True, output_color_type=nvc.OutputColorType.RGB)
    video_metadata = decoder.get_stream_metadata()
    frame_w = video_metadata.width
    frame_h = video_metadata.height
    fps = round(video_metadata.num_frames/video_metadata.duration)
    total_frames = video_metadata.num_frames
    t_hr, t_min, t_secs = get_disp_timestamp(video_metadata.duration) 
    print(f"{frame_w=} {frame_h=} {fps=} {total_frames=} video_duration={t_hr:02d}:{t_min:02d}:{t_secs:02d}")

    # encoder for face redacted
    face_hevc = open(os.path.join(output_dir, "temp_face.h265"), "wb")
    face_encoder = nvc.CreateEncoder(width=frame_w, height=frame_h, fmt="YUV444", usecpuinputbuffer=False, 
                                     **{"fps": str(fps), "codec":"hevc", "preset": preset, "rc": rc, "constqp": str(qp)})
    
    # yolo face model
    print(f"Loading: {model_path}")
    yolo_face = YoloFace(model_path=model_path,
                         conf=model_conf,
                         iou=iou,
                         stream_dim_hwc=(frame_h, frame_w, 3))

    # tracker
    ocsort_tracker = OCSort(det_thresh=tracker_conf, max_age=10, min_hits=3, use_byte=False)

    # decode a batch
    batch_count = 0
    frame_count = 0
    decoding_time = 0
    detection_time = 0
    tracker_time = 0
    batch_tracker_time = 0
    write_time = 0
    run_time = 0
    main_time = time.time()
    while True:
        # get batch of frames
        t1 = time.time()
        decoder_batch = decoder.get_batch_frames(batch_size=batch_size)
        if not decoder_batch:
            break

        frames_batch = torch.stack([torch.from_dlpack(f) for f in decoder_batch if f is not None])
        batch_count += 1
        frames_batch = frames_batch.permute(0, 3, 1, 2).contiguous()  # B, C, H, W
        frames_batch_raw = frames_batch.clone()
        frame_count += len(frames_batch)
        t2 = time.time()

        # inference
        results = yolo_face.inference(frames_batch.float())
        t3 = time.time()

        # redact faces
        for idx in range(len(results)):
            bboxes = results[idx]['bbox_xyxy']
            scores = results[idx]['score']

            if len(scores) > 0:
                s = np.expand_dims(scores, axis=1)
                dets = np.hstack((bboxes, s))
            else:
                dets = np.empty((0, 5))

            trk_t1 = time.time()
            trk_results = ocsort_tracker.update(output_results=dets, img_info=(frame_h, frame_w), img_size=(frame_h, frame_w))
            batch_tracker_time += (time.time() - trk_t1)

            # detections
            s_idx = -1
            for bbox in results[idx]['bbox_xyxy']:
                s_idx += 1
                x1, y1, x2, y2 = bbox
                wx = int((x2-x1)*bbox_expand_pixels)
                hx = int((y2-y1)*bbox_expand_pixels)
                # expand bbox
                x1 = (x1 - wx) if (x1 - wx) > 0 else 0
                y1 = (y1 - hx) if (y1 - hx) > 0 else 0
                x2 = (x2 + wx) if (x2 + wx) < frame_w else frame_w
                y2 = (y2 + hx) if (y2 + hx) < frame_h else frame_h
                
                if mode == RUN_MODE.Redact:
                    frames_batch[idx, :, int(y1):int(y2), int(x1):int(x2)] = 128

                if mode == RUN_MODE.Info:
                    frames_batch[idx,:, :, :] = draw_bbox(frame_chw=frames_batch[idx,:, :, :], 
                                                          bbox_xyxy=[int(x1), int(y1), int(x2), int(y2)], 
                                                          width=10,
                                                          color=[255, 255, 0],
                                                          text=f"{scores[s_idx]:.2f}")
            
            # trackers
            for trk_info in trk_results:
                x1, y1, x2, y2, trk_id = trk_info
                wx = int((x2-x1)*bbox_expand_pixels)
                hx = int((y2-y1)*bbox_expand_pixels)
                # expand bbox
                x1 = (x1 - wx) if (x1 - wx) > 0 else 0
                y1 = (y1 - hx) if (y1 - hx) > 0 else 0
                x2 = (x2 + wx) if (x2 + wx) < frame_w else frame_w
                y2 = (y2 + hx) if (y2 + hx) < frame_h else frame_h
                
                if mode == RUN_MODE.Redact:
                    frames_batch[idx, :, int(y1):int(y2), int(x1):int(x2)] = 128

                if mode == RUN_MODE.Info:
                    frames_batch[idx,:, :, :] = draw_bbox(frame_chw=frames_batch[idx,:, :, :], 
                                                          bbox_xyxy=[int(x1), int(y1), int(x2), int(y2)], 
                                                          width=10,
                                                          color=[0, 0, 255],
                                                          text=f"{int(trk_id)}",
                                                          loc="BotRight")

            # encoding - face redacted
            frame_torch_chw = frames_batch[idx].float() # C, H, W
            yuv_packed = rgb_to_yuv444_gpu(frame_torch_chw)
            encoded_frame = face_encoder.Encode(yuv_packed)
            if encoded_frame:
                face_hevc.write(bytearray(encoded_frame))    
        t4 = time.time()

        # disp metrics
        decoding_time += (t2-t1)
        detection_time += (t3-t2)
        tracker_time += batch_tracker_time
        write_time += ((t4-t3) - batch_tracker_time)
        run_time += (t4-t1)
        batch_tracker_time = 0
        t_hr, t_min, t_secs = get_disp_timestamp(time.time()-main_time)  # time elapsed

        if frame_count % (disp_batch_freq*batch_size) == 0:
            print(f"Avg: decoding_time={(decoding_time/(disp_batch_freq*batch_size))*1000:.2f} "
                  f"detection_time={(detection_time/(disp_batch_freq*batch_size))*1000:.2f} "
                  f"tracker_time={(tracker_time/(disp_batch_freq*batch_size))*1000:.2f} "
                  f"write_time={(write_time/(disp_batch_freq*batch_size))*1000:.2f} "
                  f"fps={(disp_batch_freq*batch_size)/run_time:.2f} "
                  f"frame_count={frame_count}/{total_frames} "
                  f"time_elapsed={t_hr:02d}:{t_min:02d}:{t_secs:02d}")
            
            decoding_time = 0
            detection_time = 0
            tracker_time = 0
            write_time = 0
            run_time = 0

    # Flush encoder - face and save temp video
    face_bitstream = face_encoder.EndEncode()
    while face_bitstream:
        face_hevc.write(bytearray(face_bitstream))
        face_bitstream = face_encoder.EndEncode()
    face_hevc.close()
        
    # cleanup
    del face_encoder
    del decoder
    del yolo_face
    gc.collect()
    torch.cuda.empty_cache()

    # convert h265 to mp4
    t1 = time.time()
    convert_h265_to_mp4(in_h265=os.path.join(output_dir, "temp_face.h265"),
                        fps=fps, 
                        out_mp4=os.path.join(output_dir, f"{out_file_base}_FaceRedacted.mp4"),
                        out_720p_mp4=None, 
                        preset=preset, rc=rc, qp=qp)
    t2 = time.time()
    t_hr, t_min, t_secs = get_disp_timestamp(t2-t1) 
    print(f"finished converting face redacted video h265 to mp4 in {t_hr:02d}:{t_min:02d}:{t_secs:02d}")

    # cleanup
    os.remove(os.path.join(output_dir, "temp_face.h265"))
    gc.collect()
    torch.cuda.empty_cache()

    print(f"End Timestamp: {get_iso_timestamp()}\n")
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_file.close()
