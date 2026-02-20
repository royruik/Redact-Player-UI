import cv2
import time
import numpy as np
import torch
import PyNvVideoCodec as nvc
import gc
from YoloFace import YoloFace
import pickle
import os


if __name__=="__main__":
    # user inputs
    input_video_path = "materials/in/input.mp4"
    output_dir = "materials/out"
    out_file_base = os.path.basename(input_video_path).split(".")[0]
    model_conf = 0.5
    iou = 0.5
    batch_size = 32
    disp_batch_freq = 10
    save_out_data_batch_freq = None

    # decoder
    decoder = nvc.SimpleDecoder(input_video_path, use_device_memory=True, output_color_type=nvc.OutputColorType.RGB)
    video_metadata = decoder.get_stream_metadata()
    frame_w = video_metadata.width
    frame_h = video_metadata.height
    fps = video_metadata.average_fps
    total_frames = video_metadata.num_frames

    yolo_face = YoloFace(model_path="yolov11l-face-torch-cuda.pt",
                         conf=model_conf,
                         iou=iou,
                         stream_dim_hwc=(frame_h, frame_w, 3))

    # decode a batch
    batch_count = 0
    frame_count = 0
    decoding_time = 0
    detection_time = 0
    write_time = 0
    run_time = 0
    out_data = []
    main_time = time.time()

    while True:
        t1 = time.time()
        decoder_batch = decoder.get_batch_frames(batch_size=batch_size)
        if not decoder_batch:
            break

        frames_batch = torch.stack([torch.from_dlpack(f) for f in decoder_batch if f is not None])
        batch_count += 1
        frames_batch = frames_batch.permute(0, 3, 1, 2)  # B, C, H, W
        
        frame_count += len(frames_batch)
        
        t2 = time.time()
        results = yolo_face.inference(frames_batch.float())
        t3 = time.time()

        # save outputs
        out_data.append(results)
        if save_out_data_batch_freq is not None:
            if frame_count % (save_out_data_batch_freq*batch_size) == 0:
                with open(f"{output_dir}/{out_file_base}_bboxes_frame_{frame_count}.pkl", "wb") as f:
                    pickle.dump(out_data, f)
                out_data = []
        t4 = time.time()

        decoding_time += (t2-t1)
        detection_time += (t3-t2)
        write_time += (t4-t3)
        run_time += (t4-t1)

        if frame_count % (disp_batch_freq*batch_size) == 0:
            print(f"Avg: decoding_time={(decoding_time/(disp_batch_freq*batch_size))*1000:.2f} "
                f"detection_time={(detection_time/(disp_batch_freq*batch_size))*1000:.2f} "
                f"write_time={(write_time/(disp_batch_freq*batch_size))*1000:.2f} "
                f"fps={(disp_batch_freq*batch_size)/run_time:.2f} "
                f"frame_count={frame_count}/{total_frames} "
                f"time_elapsed={(time.time()-main_time):.2f}")
            
            decoding_time = 0
            detection_time = 0
            write_time = 0
            run_time = 0

    # finish
    with open(f"{output_dir}/{out_file_base}_bboxes_frame_{frame_count}.pkl", "wb") as f:
        pickle.dump(out_data, f)

    del decoder
    gc.collect()
    torch.cuda.empty_cache()
