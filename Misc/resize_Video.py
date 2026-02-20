"""
code to split 4K video into 4K and 720p chunks

"""
import sys
sys.path.insert(0, "/workspace")

from my_utils import rgb_to_yuv444_gpu, convert_h265_to_mp4
from my_utils import StreamTee, get_iso_timestamp, get_disp_timestamp
import os
import time
import torch
import PyNvVideoCodec as nvc
import gc
import argparse
import torch.nn.functional as F


if __name__=="__main__":
    # user configurations from args
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_video_path", "-i", required=True, help="input video path")  
    parser.add_argument("--output_dir", "-o", required=True, help="output dir path")
    parser.add_argument("--out_frame_width", "-resize_w", required=True, help="output video width")
    parser.add_argument("--out_frame_height", "-resize_h", required=True, help="output video height")
    args = parser.parse_args()

    input_video_path = args.input_video_path
    output_dir = args.output_dir
    resize_w = int(args.out_frame_width)
    resize_h = int(args.out_frame_height)
    
    # video metadata
    frame_w = 3840
    frame_h = 2160
    fps = 10

    # decoding params
    batch_size = 64

    # ffmpeg parameters
    preset = "P4"
    rc = "constqp"
    qp = 22

    # display params
    disp_batch_freq = 10

    video_base_name = os.path.basename(input_video_path).split(".")[0]
    out_video_path = os.path.join(output_dir, f"{video_base_name}_720p.mp4")
    out_temp_h265_path = os.path.join(output_dir, "temp_720p.h265")

    # logs
    log_file_path = os.path.join(output_dir, f"video_resize_{get_iso_timestamp()}.log")
    log_file = open(log_file_path, "w")
    sys.stdout = StreamTee(sys.__stdout__, log_file)
    sys.stderr = StreamTee(sys.__stderr__, log_file) 

    print(f"Start Timestamp: {get_iso_timestamp()}\n\n")
    print(f"Input video: {input_video_path}")
    print(f"output dir: {output_dir}")
    print(f"Configured Params:")
    print(f"{frame_w=}")
    print(f"{frame_h=}")
    print(f"{resize_w=}")
    print(f"{resize_h=}")
    print(f"{fps=}")
    print(f"{batch_size=}")
    print(f"{preset=}")
    print(f"{rc=}")
    print(f"{qp=}")

    # decoder
    decoder = nvc.SimpleDecoder(input_video_path, use_device_memory=True, output_color_type=nvc.OutputColorType.RGB)
    video_metadata = decoder.get_stream_metadata()
    v_frame_width = video_metadata.width
    v_frame_height = video_metadata.height
    v_fps = round(video_metadata.num_frames/video_metadata.duration)
    v_total_frames = video_metadata.num_frames

    # validate video metadata
    assert (frame_w==v_frame_width), f"Frame width is NOT equal to {frame_w}"
    assert (frame_h==v_frame_height), f"Frame height is NOT equal to {frame_h}"
    assert (fps==v_fps), f"FPS is NOT equal to {fps}"

    # encoder 720p
    out_720p_h265_video = open(out_temp_h265_path, "wb")
    encoder_720p = nvc.CreateEncoder(width=resize_w, height=resize_h, fmt="YUV444", usecpuinputbuffer=False, 
                                     **{"fps": str(fps), "codec":"hevc", "preset": preset, "rc": rc, "constqp": str(qp)})
        
    # decode frames
    batch_count = 0
    frame_count = 0
    decoding_time = 0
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
        resized_frames_batch = F.interpolate(frames_batch.float(), size=(resize_h, resize_w), mode="bilinear")
        t2 = time.time()

        # write
        for resized_frame in resized_frames_batch:
            frame_count += 1
            # 720p encoding
            yuv444_720p_packed = rgb_to_yuv444_gpu(resized_frame.contiguous())
            encoded_720p_frame = encoder_720p.Encode(yuv444_720p_packed)
            if encoded_720p_frame:
                out_720p_h265_video.write(bytearray(encoded_720p_frame))
            torch.cuda.synchronize()

        t3 = time.time()
        # disp metrics
        decoding_time += (t2-t1)
        run_time += (t3-t1)
        
        if frame_count % (disp_batch_freq*batch_size) == 0:
            t_hr, t_min, t_secs = get_disp_timestamp(time.time()-main_time)  # time elapsed
            print(f"Avg: decoding_time={(decoding_time/(disp_batch_freq*batch_size))*1000:.2f} "
                f"fps={(disp_batch_freq*batch_size)/run_time:.2f} "
                f"frame_count={frame_count}/{v_total_frames} "
                f"time_elapsed={t_hr:02d}:{t_min:02d}:{t_secs:02d}")
            
            decoding_time = 0
            run_time = 0
                
    # Flush 720p encoder - save temp video
    encoder_720p_bitstream = encoder_720p.EndEncode()
    while encoder_720p_bitstream:
        out_720p_h265_video.write(bytearray(encoder_720p_bitstream))
        encoder_720p_bitstream = encoder_720p.EndEncode()
    out_720p_h265_video.close()
    
    # delete encoders
    torch.cuda.synchronize()
    del encoder_720p
    
    print("Converting 720p h265 to mp4...")
    convert_h265_to_mp4(in_h265=out_temp_h265_path, fps=fps, out_mp4=out_video_path, 
                        preset=preset, rc=rc, qp=qp)
    os.remove(out_temp_h265_path)  # cleanup

    t_hr, t_min, t_secs = get_disp_timestamp(time.time()-main_time)  # time elapsed
    print(f"Finished in {t_hr:02d}:{t_min:02d}:{t_secs:02d}\n")
    
    # finished video
    del decoder
    gc.collect()
    torch.cuda.empty_cache()
    
    print(f"End Timestamp: {get_iso_timestamp()}\n")
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_file.close()
