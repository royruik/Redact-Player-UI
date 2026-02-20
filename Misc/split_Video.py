"""
code to split video into small chunks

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


if __name__=="__main__":
    # user configurations from args
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_video_path", "-i", required=True, help="input video path")  
    parser.add_argument("--output_dir", "-o", required=True, help="output dir path")
    parser.add_argument("--chunck_size_secs", "-seg", required=True, help="segment size in seconds")
    args = parser.parse_args()
    
    # user inputs
    # input_video_path = "/workspace/materials/raw/FEVAR_001/RightCam/Concatenated/FEVAR_001_RightCam.mp4"
    # output_dir = "/workspace/materials/raw/FEVAR_001/RightCam/VideoChunks/"

    # input_video_path = "/workspace/materials/FaceRedacted/FEVAR_001/RightCam/FEVAR_001_RightCam_FaceRedacted.mp4"
    # output_dir = "/workspace/materials/FaceRedacted/FEVAR_001/RightCam/VideoChunks/"

    input_video_path = args.input_video_path
    output_dir = args.output_dir
    chunk_size_secs = int(args.chunck_size_secs)

    # chunk_size_secs: int = 900
    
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
    disp_batch_freq = 25

    # logs
    log_file_path = os.path.join(output_dir, f"video_splits_{get_iso_timestamp()}.log")
    log_file = open(log_file_path, "w")
    sys.stdout = StreamTee(sys.__stdout__, log_file)
    sys.stderr = StreamTee(sys.__stderr__, log_file) 

    print(f"Start Timestamp: {get_iso_timestamp()}\n\n")
    print(f"Input video: {input_video_path}")
    print(f"output dir: {output_dir}")
    
    print(f"Configured Params:")
    print(f"{frame_w=}")
    print(f"{frame_h=}")
    print(f"{fps=}")
    print(f"{chunk_size_secs=}")
    print(f"{batch_size=}")
    print(f"{preset=}")
    print(f"{rc=}")
    print(f"{qp=}")

    video_base_name = os.path.basename(input_video_path).split(".")[0]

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

    # split into chunks
    # encoder
    temp_out_video_path = os.path.join(output_dir, "temp.h265")
    out_h265_video = open(temp_out_video_path, "wb")
    encoder = nvc.CreateEncoder(width=frame_w, height=frame_h, fmt="YUV444", usecpuinputbuffer=False, 
                                **{"fps": str(fps), "codec":"hevc", "preset": preset, "rc": rc, "constqp": str(qp)})
    
    # decode frames
    batch_count = 0
    frame_count = 0
    decoding_time = 0
    run_time = 0
    chunk_count = 0
    main_time = time.time()
    chunk_time_t1 = time.time()
    while True:
        # get batch of frames
        t1 = time.time()
        decoder_batch = decoder.get_batch_frames(batch_size=batch_size)
        if not decoder_batch:
            break

        frames_batch = torch.stack([torch.from_dlpack(f) for f in decoder_batch if f is not None])
        batch_count += 1
        frames_batch = frames_batch.permute(0, 3, 1, 2)  # B, C, H, W
        t2 = time.time()
        # write
        for frame in frames_batch:
            frame_count += 1
            # frame = torch.from_dlpack(f).permute(2, 0, 1)  # C,H,W
            yuv444_packed = rgb_to_yuv444_gpu(frame.contiguous())
            encoded_frame = encoder.Encode(yuv444_packed)
            if encoded_frame:
                out_h265_video.write(bytearray(encoded_frame))
            torch.cuda.synchronize()

            if frame_count % int(fps*chunk_size_secs) == 0:
                # save chunk
                # Flush encoder - save temp video
                encoder_bitstream = encoder.EndEncode()
                while encoder_bitstream:
                    out_h265_video.write(bytearray(encoder_bitstream))
                    encoder_bitstream = encoder.EndEncode()
                out_h265_video.close()
                
                # delete encoder
                torch.cuda.synchronize()
                del encoder
                encoder = None
                gc.collect()
                torch.cuda.synchronize()

                # convert to mp4
                print("Converting h265 to mp4...")
                chunk_count += 1
                out_video_path = os.path.join(output_dir, f"{video_base_name}_{chunk_count:03d}.mp4")
                convert_h265_to_mp4(in_h265=temp_out_video_path, fps=fps, out_mp4=out_video_path, 
                                    preset=preset, rc=rc, qp=qp)
                os.remove(temp_out_video_path)  # cleanup
                chunk_time_t2 = time.time()
                t_hr, t_min, t_secs = get_disp_timestamp(chunk_time_t2-chunk_time_t1)  # time elapsed
                print(f"Finished chunk#{chunk_count} in {t_hr:02d}:{t_min:02d}:{t_secs:02d}\n")
                chunk_time_t1 = chunk_time_t2

                # create new out h265 video
                out_h265_video = open(temp_out_video_path, "wb")
                encoder = nvc.CreateEncoder(width=frame_w, height=frame_h, fmt="YUV444", usecpuinputbuffer=False, 
                                **{"fps": str(fps), "codec":"hevc", "preset": preset, "rc": rc, "constqp": str(qp)})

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
                
    # final chunk
    # Flush encoder - save temp video
    encoder_bitstream = encoder.EndEncode()
    while encoder_bitstream:
        out_h265_video.write(bytearray(encoder_bitstream))
        encoder_bitstream = encoder.EndEncode()
    out_h265_video.close()
    del encoder # cleanup
    torch.cuda.synchronize()

    # convert to mp4
    print("Converting h265 to mp4...")
    chunk_count += 1
    out_video_path = os.path.join(output_dir, f"{video_base_name}_{chunk_count:03d}.mp4")
    convert_h265_to_mp4(in_h265=temp_out_video_path, fps=fps, out_mp4=out_video_path, 
                        preset=preset, rc=rc, qp=qp)
    os.remove(temp_out_video_path)  # cleanup
    chunk_time_t2 = time.time()
    t_hr, t_min, t_secs = get_disp_timestamp(chunk_time_t2-chunk_time_t1)  # time elapsed
    print(f"Finished chunk#{chunk_count} in {t_hr:02d}:{t_min:02d}:{t_secs:02d}\n")
    
    # finished video
    del decoder
    gc.collect()
    torch.cuda.empty_cache()
    
    print(f"End Timestamp: {get_iso_timestamp()}\n")
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_file.close()
