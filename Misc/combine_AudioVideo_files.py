import sys
sys.path.insert(0, "/workspace")

from my_utils import get_filepaths, rgb_to_yuv444_gpu, convert_h265_to_mp4
from my_utils import StreamTee, get_iso_timestamp, get_disp_timestamp
import os
import time
import torch
import PyNvVideoCodec as nvc
import gc
import librosa
import numpy as np
import soundfile as sf
import argparse


def combine_AV_files(in_videos_dir, out_video_path, out_audio_path=None):
    out_dir = os.path.dirname(out_video_path)

    if out_audio_path is None:
        audio = 0
    else:
        audio = 1
    
    in_video_paths = get_filepaths(in_videos_dir, ext=".mp4")
    temp_out_video_path = os.path.join(out_dir, "temp.h265")

    # create out dir
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    else:
        print(f"Output dir already exists - {out_dir}")
        sys.exit()

    # logs
    log_file_path = os.path.join(out_dir, f"videos_concatenate_{get_iso_timestamp()}.log")
    log_file = open(log_file_path, "w")
    sys.stdout = StreamTee(sys.__stdout__, log_file)
    sys.stderr = StreamTee(sys.__stderr__, log_file) 

    print(f"Start Timestamp: {get_iso_timestamp()}\n\n")
    print(f"{in_videos_dir=}")
    print(f"{out_video_path=}")
    print(f"Found {len(in_video_paths)} videos...")

    if not audio:
        print("Ignoring audio data...")

    # video metadata
    frame_w = 3840
    frame_h = 2160
    fps = 10

    # decoding params
    batch_size = 128

    # ffmpeg parameters
    preset = "P4"
    rc = "constqp"
    qp = 22

    # audio params
    sr = 16000

    # display params
    disp_batch_freq = 50

    print(f"Configured Params:")
    print(f"{frame_w=}")
    print(f"{frame_h=}")
    print(f"{fps=}")
    print(f"{batch_size=}")
    print(f"{sr=}")
    print(f"{preset=}")
    print(f"{rc=}")
    print(f"{qp=}")

    # encoder
    out_h265_video = open(temp_out_video_path, "wb")
    encoder = nvc.CreateEncoder(width=frame_w, height=frame_h, fmt="YUV444", usecpuinputbuffer=False, 
                                **{"fps": str(fps), "codec":"hevc", "preset": preset, "rc": rc, "constqp": str(qp)})
    
    # audio data
    concat_audio_data = []
    
    # combine videos
    for v_idx, v_path in enumerate(in_video_paths):
        # decoder
        decoder = nvc.SimpleDecoder(v_path, use_device_memory=True, output_color_type=nvc.OutputColorType.RGB)
        video_metadata = decoder.get_stream_metadata()
        v_frame_width = video_metadata.width
        v_frame_height = video_metadata.height
        v_fps = round(video_metadata.num_frames/video_metadata.duration)
        v_total_frames = video_metadata.num_frames

        print(f"Video-{v_idx+1}/{len(in_video_paths)}: {v_path}")
        t_hr, t_min, t_secs = get_disp_timestamp(video_metadata.duration) 
        print(f"frame_w={v_frame_width} frame_h={v_frame_height} fps={v_fps} total_frames={v_total_frames} video_duration={t_hr:02d}:{t_min:02d}:{t_secs:02d}")

        # validate video metadata
        assert (frame_w==v_frame_width), f"Frame width is NOT equal to {frame_w}"
        assert (frame_h==v_frame_height), f"Frame height is NOT equal to {frame_h}"
        assert (fps==v_fps), f"FPS is NOT equal to {fps}"

        # audio
        if audio:
            audio_data, samplerate = librosa.load(v_path, sr=None, mono=True)
            assert (sr==int(samplerate)), f"Audio samplerate is NOT equal to {sr}"
            audio_dur_s = audio_data.shape[0]/samplerate
            t_hr, t_min, t_secs = get_disp_timestamp(audio_dur_s)
            print(f"{audio_data.shape=} {samplerate=} audio_duration={t_hr:02d}:{t_min:02d}:{t_secs:02d}")

            # clip audio
            new_audio_samples_len = int((v_total_frames/fps)*samplerate)
            concat_audio_data.append(audio_data[0:new_audio_samples_len])
            new_audio_dur = new_audio_samples_len/samplerate
            t_hr, t_min, t_secs = get_disp_timestamp(new_audio_dur)
            print(f"{new_audio_samples_len=} {samplerate=} NEW_audio_duration={t_hr:02d}:{t_min:02d}:{t_secs:02d}")

        # decode a batch
        batch_count = 0
        frame_count = 0
        decoding_time = 0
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
            frames_batch = frames_batch.permute(0, 3, 1, 2)  # B, C, H, W
            frame_count += len(frames_batch)
            t2 = time.time()

            # write
            for frame in frames_batch:
                yuv444_packed = rgb_to_yuv444_gpu(frame.contiguous())
                encoded_frame = encoder.Encode(yuv444_packed)
                if encoded_frame:
                    out_h265_video.write(bytearray(encoded_frame))
                torch.cuda.synchronize()
            t3 = time.time()
                
            # disp metrics
            decoding_time += (t2-t1)
            write_time += (t3-t2)
            run_time += (t3-t1)
            
            if frame_count % (disp_batch_freq*batch_size) == 0:
                t_hr, t_min, t_secs = get_disp_timestamp(time.time()-main_time)  # time elapsed
                print(f"Avg: decoding_time={(decoding_time/(disp_batch_freq*batch_size))*1000:.2f} "
                    f"write_time={(write_time/(disp_batch_freq*batch_size))*1000:.2f} "
                    f"fps={(disp_batch_freq*batch_size)/run_time:.2f} "
                    f"frame_count={frame_count}/{v_total_frames} "
                    f"time_elapsed={t_hr:02d}:{t_min:02d}:{t_secs:02d}")
                
                decoding_time = 0
                write_time = 0
                run_time = 0

            
        # finished video
        del decoder
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        t_hr, t_min, t_secs = get_disp_timestamp(time.time()-main_time)  # time elapsed
        print(f"Finished encoding {frame_count}/{v_total_frames} frames in {t_hr:02d}:{t_min:02d}:{t_secs:02d}\n")   

    # Flush encoder - save temp video
    encoder_bitstream = encoder.EndEncode()
    while encoder_bitstream:
        out_h265_video.write(bytearray(encoder_bitstream))
        encoder_bitstream = encoder.EndEncode()
    out_h265_video.close()
        
    # cleanup
    del encoder
    torch.cuda.synchronize()

    # convert h265 to mp4
    t1 = time.time()
    print("Converting h265 to mp4...")
    convert_h265_to_mp4(in_h265=temp_out_video_path, fps=fps, out_mp4=out_video_path, 
                    preset=preset, rc=rc, qp=qp)
    os.remove(temp_out_video_path)  # cleanup
    t2 = time.time()
    t_hr, t_min, t_secs = get_disp_timestamp(t2-t1)  # time elapsed
    print(f"Finished in {t_hr:02d}:{t_min:02d}:{t_secs:02d}\n")

    # save audio
    if audio:
        t1 = time.time()
        print("Saving audio file...")
        audio_data_final = np.concatenate(concat_audio_data)
        print(f"Audio abs max. amplitude = {np.max(audio_data_final)}")

        norm_max = max(1, abs(np.max(audio_data_final)))
        if norm_max > 1:
            print(f"Normalizing audio with {norm_max}...")
            audio_data_final = audio_data_final/norm_max

        sf.write(out_audio_path, audio_data_final, samplerate=sr)
        t2 = time.time()
        t_hr, t_min, t_secs = get_disp_timestamp(t2-t1)  # time elapsed
        print(f"Finished in {t_hr:02d}:{t_min:02d}:{t_secs:02d}\n")

    print(f"End Timestamp: {get_iso_timestamp()}\n")
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_file.close()


if __name__ == "__main__":
    # user configurations from args
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir_path", "-i", required=False, default=None, help="input dir path")  
    parser.add_argument("--output_video_path", "-ov", required=False, default=None,  help="output video path")
    parser.add_argument("--output_audio_path", "-oa", required=False, default=None, help="output audio path")
    args = parser.parse_args()

    case_id = "FEVAR_001"
    cam = "RightCam"
    file_type = "raw"
    audio = 1  # 0 = no audio; 1= audio present

    # file paths
    in_videos_dir = f"/workspace/materials/{file_type}/{case_id}/{cam}/"
    out_dir = f"/workspace/materials/{file_type}/{case_id}/{cam}/Concatenated"
    out_video_path = os.path.join(out_dir, f"{case_id}_{cam}.mp4")
    out_audio_path = None
    if audio:
        out_audio_path = os.path.join(out_dir, f"{case_id}_{cam}.wav")

    # use args if provided
    if args.input_dir_path is not None:
        in_videos_dir = args.input_dir_path
        out_dir = os.path.dirname(args.output_video_path)
        out_video_path = args.output_video_path
        out_audio_path = args.output_audio_path

    # combine AV files
    combine_AV_files(in_videos_dir=in_videos_dir,
                     out_video_path=out_video_path,
                     out_audio_path=out_audio_path)

        
