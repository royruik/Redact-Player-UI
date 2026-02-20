"""
code to split 4K video into 4K and 720p chunks

"""
from my_utils import rgb_to_yuv444_gpu, convert_h265_to_mp4
from my_utils import StreamTee, get_iso_timestamp, get_disp_timestamp
import os
import time
import torch
import PyNvVideoCodec as nvc
import gc
import sys
import argparse
import torch.nn.functional as F


if __name__=="__main__":
    # python3 video_cuda_resize_and_chunks.py -c_id FEVAR_001 -c RightCam -v_id 001
    # user inputs
    # user configurations from args
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", "-c_id", required=True, help="case id")  # EVAR_001
    parser.add_argument("--cam", "-c", required=True, help="camera name")  # BoomCam
    parser.add_argument("--video_id", "-v_id", required=True, help="video id")  # 001
    args = parser.parse_args()
    
    case_id = args.case_id
    cam = args.cam
    video_id = args.video_id

    # case_id = "FEVAR_001"
    # cam = "RightCam"
    # video_id = "000"

    input_video_path1 = f"/workspace/materials/raw/{case_id}/{cam}/VideoChunks/{case_id}_{cam}_{video_id}.mp4"
    output_dir1 = f"/workspace/materials/Redacted/{case_id}/{cam}/temp_{case_id}_{cam}_{video_id}/raw"

    input_video_path2 = f"/workspace/materials/FaceRedacted/{case_id}/{cam}/VideoChunks/{case_id}_{cam}_FaceRedacted_{video_id}.mp4"
    output_dir2 = f"/workspace/materials/Redacted/{case_id}/{cam}/temp_{case_id}_{cam}_{video_id}/face"

    input_paths = [input_video_path1, input_video_path2]
    out_dirs = [output_dir1, output_dir2]

    chunk_size_secs: int = 120
    
    # video metadata
    frame_w = 3840
    frame_h = 2160
    fps = 10

    # resize
    resize_w = 1280
    resize_h = 720

    # decoding params
    batch_size = 64

    # ffmpeg parameters
    preset = "P4"
    rc = "constqp"
    qp = 22

    # display params
    disp_batch_freq = 10

    for input_video_path, output_dir in zip(input_paths, out_dirs):
        # create outdir
        out_4K_path = os.path.join(output_dir, "4K")
        out_720p_path = os.path.join(output_dir, "720p")
        if os.path.exists(out_4K_path):
            print(f"Exiting because {out_4K_path=} alreday exists.")
            sys.exit()
        os.makedirs(out_4K_path)

        if os.path.exists(out_720p_path):
            print(f"Exiting because {out_720p_path=} already exists.")
            sys.exit()
        os.makedirs(out_720p_path)

        # logs
        log_file_path = os.path.join(output_dir, f"video_pre_splits_{get_iso_timestamp()}.log")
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
        # encoder 4K
        temp_out_4K_video_path = os.path.join(out_4K_path, "temp_4K.h265")
        out_4K_h265_video = open(temp_out_4K_video_path, "wb")
        encoder_4K = nvc.CreateEncoder(width=frame_w, height=frame_h, fmt="YUV444", usecpuinputbuffer=False, 
                                       **{"fps": str(fps), "codec":"hevc", "preset": preset, "rc": rc, "constqp": str(qp)})
        
        # encoder 720p
        temp_out_720p_video_path = os.path.join(out_720p_path, "temp_720p.h265")
        out_720p_h265_video = open(temp_out_720p_video_path, "wb")
        encoder_720p = nvc.CreateEncoder(width=resize_w, height=resize_h, fmt="YUV444", usecpuinputbuffer=False, 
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
            frames_batch = frames_batch.permute(0, 3, 1, 2).contiguous()  # B, C, H, W
            resized_frames_batch = F.interpolate(frames_batch.float(), size=(resize_h, resize_w), mode="bilinear")
            t2 = time.time()

            # write
            for frame, resized_frame in zip(frames_batch, resized_frames_batch):
                frame = frame.contiguous()
                frame_count += 1
                # 4K encoding
                yuv444_4K_packed = rgb_to_yuv444_gpu(frame)
                encoded_4K_frame = encoder_4K.Encode(yuv444_4K_packed)
                if encoded_4K_frame:
                    out_4K_h265_video.write(bytearray(encoded_4K_frame))
            
                # 720p encoding - hard-coded for 4K to 720p
                yuv444_720p_packed = rgb_to_yuv444_gpu(resized_frame.contiguous())
                encoded_720p_frame = encoder_720p.Encode(yuv444_720p_packed)
                if encoded_720p_frame:
                    out_720p_h265_video.write(bytearray(encoded_720p_frame))
                torch.cuda.synchronize()

                # save video chunk
                if frame_count % int(fps*chunk_size_secs) == 0:
                    # Flush 4K encoder - save temp video
                    encoder_4K_bitstream = encoder_4K.EndEncode()
                    while encoder_4K_bitstream:
                        out_4K_h265_video.write(bytearray(encoder_4K_bitstream))
                        encoder_4K_bitstream = encoder_4K.EndEncode()
                    out_4K_h265_video.close()

                    # Flush 720p encoder - save temp video
                    encoder_720p_bitstream = encoder_720p.EndEncode()
                    while encoder_720p_bitstream:
                        out_720p_h265_video.write(bytearray(encoder_720p_bitstream))
                        encoder_720p_bitstream = encoder_720p.EndEncode()
                    out_720p_h265_video.close()
                    
                    # delete encoders
                    torch.cuda.synchronize()
                    del encoder_4K
                    del encoder_720p
                    encoder_4K = None
                    encoder_720p = None
                    gc.collect()
                    torch.cuda.synchronize()

                    # convert to mp4
                    chunk_count += 1
                    print("Converting 4K h265 to mp4...")
                    out_4K_mp4_video_path = os.path.join(out_4K_path, f"video_{chunk_count:03d}.mp4")
                    convert_h265_to_mp4(in_h265=temp_out_4K_video_path, fps=fps, out_mp4=out_4K_mp4_video_path, 
                                        preset=preset, rc=rc, qp=qp)
                    os.remove(temp_out_4K_video_path)  # cleanup

                    print("Converting 720p h265 to mp4...")
                    out_720p_mp4_video_path = os.path.join(out_720p_path, f"video_{chunk_count:03d}.mp4")
                    convert_h265_to_mp4(in_h265=temp_out_720p_video_path, fps=fps, out_mp4=out_720p_mp4_video_path, 
                                        preset=preset, rc=rc, qp=qp)
                    os.remove(temp_out_720p_video_path)  # cleanup

                    chunk_time_t2 = time.time()
                    t_hr, t_min, t_secs = get_disp_timestamp(chunk_time_t2-chunk_time_t1)  # time elapsed
                    print(f"Finished 4K and 720p chunk#{chunk_count} in {t_hr:02d}:{t_min:02d}:{t_secs:02d}\n")
                    chunk_time_t1 = chunk_time_t2

                    # create new 4K encoder and out video
                    out_4K_h265_video = open(temp_out_4K_video_path, "wb")
                    encoder_4K = nvc.CreateEncoder(width=frame_w, height=frame_h, fmt="YUV444", usecpuinputbuffer=False, 
                                    **{"fps": str(fps), "codec":"hevc", "preset": preset, "rc": rc, "constqp": str(qp)})
                    
                    # create new encoder 720p and out video
                    out_720p_h265_video = open(temp_out_720p_video_path, "wb")
                    encoder_720p = nvc.CreateEncoder(width=resize_w, height=resize_h, fmt="YUV444", usecpuinputbuffer=False, 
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
        # Flush 4K encoder - save temp video
        encoder_4K_bitstream = encoder_4K.EndEncode()
        while encoder_4K_bitstream:
            out_4K_h265_video.write(bytearray(encoder_4K_bitstream))
            encoder_4K_bitstream = encoder_4K.EndEncode()
        out_4K_h265_video.close()

        # Flush 720p encoder - save temp video
        encoder_720p_bitstream = encoder_720p.EndEncode()
        while encoder_720p_bitstream:
            out_720p_h265_video.write(bytearray(encoder_720p_bitstream))
            encoder_720p_bitstream = encoder_720p.EndEncode()
        out_720p_h265_video.close()
        
        # delete encoders
        torch.cuda.synchronize()
        del encoder_4K
        del encoder_720p
        encoder_4K = None
        encoder_720p = None
        gc.collect()
        torch.cuda.synchronize()

        # convert to mp4
        chunk_count += 1
        print("Converting 4K h265 to mp4...")
        out_4K_mp4_video_path = os.path.join(out_4K_path, f"video_{chunk_count:03d}.mp4")
        convert_h265_to_mp4(in_h265=temp_out_4K_video_path, fps=fps, out_mp4=out_4K_mp4_video_path, 
                            preset=preset, rc=rc, qp=qp)
        os.remove(temp_out_4K_video_path)  # cleanup

        print("Converting 720p h265 to mp4...")
        out_720p_mp4_video_path = os.path.join(out_720p_path, f"video_{chunk_count:03d}.mp4")
        convert_h265_to_mp4(in_h265=temp_out_720p_video_path, fps=fps, out_mp4=out_720p_mp4_video_path, 
                            preset=preset, rc=rc, qp=qp)
        os.remove(temp_out_720p_video_path)  # cleanup

        chunk_time_t2 = time.time()
        t_hr, t_min, t_secs = get_disp_timestamp(chunk_time_t2-chunk_time_t1)  # time elapsed
        print(f"Finished 4K and 720p chunk#{chunk_count} in {t_hr:02d}:{t_min:02d}:{t_secs:02d}\n")
        
        # finished video
        del decoder
        gc.collect()
        torch.cuda.empty_cache()
    
        print(f"End Timestamp: {get_iso_timestamp()}\n")
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        log_file.close()
