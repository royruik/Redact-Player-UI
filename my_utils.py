import math
import subprocess
import os
import cv2
import torch
import PyNvVideoCodec as nvc
import kornia
import gc
import shutil
import time
import sys
from datetime import datetime
from zoneinfo import ZoneInfo


def get_iso_timestamp():
    return datetime.now(ZoneInfo("America/Toronto")).isoformat()


class StreamTee:
    def __init__(self, *files) -> None:
        self.files = files
    
    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


def get_filepaths(root_dir, ext=".mp4"):
    """
    get list with file paths ending with 'ext' in 'root_dir' folder
    """
    out_f = []
    for f in os.listdir(root_dir):
        if f.endswith(ext):
            out_f.append(os.path.join(root_dir, f))
    out_f.sort()  # sort
    
    return out_f


def get_video_metadata(video_filepath):
    """
    
    get video metadata such as frame width, frame height, fps, frame count
    """
    out = {}
    cap = cv2.VideoCapture(video_filepath)
    
    # metadata
    out['frame_w'] = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    out['frame_h'] = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    out['frame_count'] = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    out['fps'] = cap.get(cv2.CAP_PROP_FPS)

    cap.release()
    return out


def validate_video_sets(files1, files2):
    """
    
    validate two sets of videos based on metadata from "get_video_metadata"
    """
    assert len(files1) == len(files2), "input lists are of not same size"
    frame_count = []
    total_frames = 0
    frame_w = 0
    frame_h = 0
    fps = 0
    for f1, f2 in zip(files1, files2):
        m1 = get_video_metadata(f1)
        m2 = get_video_metadata(f2)
        
        assert m1 == m2, f"metadata mismatched bet'n {f1} and {f2}\n{m1=}\n{m2=}"
        frame_count.append(int(m1['frame_count']))
        total_frames += m1['frame_count']

        frame_w = int(m1['frame_w'])
        frame_h = int(m1['frame_h'])
        fps = m1['fps']

    out_metadata = {}
    out_metadata['frame_w'] = frame_w
    out_metadata['frame_h'] = frame_h
    out_metadata['frames_count'] = frame_count
    out_metadata['fps'] = fps
    out_metadata['number_of_videos'] = len(frame_count)
    out_metadata['total_frames_count'] = int(total_frames)
    return out_metadata


def get_disp_timestamp(t):
    """
    
    time from secs to hr, min, secs
    """
    t_hr = int(t//3600)
    rem_s = t%3600

    t_min = int(rem_s//60)
    t_secs = math.ceil(rem_s%60)

    return t_hr, t_min, t_secs


def compress_h265(in_video_path, out_video_path, crf=28):
    """
    compress mp4 file using medium h265 codec
        - crf: 0-51 range (low value = high quality = bigger files)
        - crf=28: medium

    """
    command = ['ffmpeg',
                '-i', in_video_path,
                '-c:v', 'hevc_nvenc',
                '-preset', 'medium',
                '-rc', 'vbr',
                '-cq', str(crf),
                '-c:a', 'aac',  # Encode audio to AAC
                '-b:a', '128k', # Set audio bitrate to 128kbps
                out_video_path]
    subprocess.run(command, check=True)


def rgb_to_yuv444_gpu(frame):
    """
    Convert RGB frame to yuv444 packed 3HxW

    :param frame: torch frame RGB; data range [0, 255]
    """
    frame_yuv = kornia.color.rgb_to_yuv(frame.float()/255.0)
    Y = frame_yuv[0]*255.0
    U = ((frame_yuv[1]/0.436)*127.5) + 127.5
    V = ((frame_yuv[2]/0.615)*127.5) + 127.5

    Y_bytes = Y.clamp(0, 255).to(torch.uint8).contiguous()
    U_bytes = U.clamp(0, 255).to(torch.uint8).contiguous()
    V_bytes = V.clamp(0, 255).to(torch.uint8).contiguous()
    yuv444_packed = torch.cat([Y_bytes, U_bytes, V_bytes], dim=0).contiguous()
    return yuv444_packed


def rgb_to_yuv420_nv12_gpu(frame):
    """
    Docstring for rgb_to_yuv420_nv12_gpu
    
    :param frame: torch frame RGB; data range [0, 255]
    :returns NV12: (H+H//2, W), uint8
    """
    # frame_yuv[0]: Y (1,H,W); frame_yuv[1]: U/V (2,H/2,W/2)
    frame_yuv = kornia.color.rgb_to_yuv420(frame/255.0) 
    Y = (frame_yuv[0].squeeze(0))*255.0             # (H,W)
    U = ((frame_yuv[1][0]/0.436)*127.5) + 127.5     # (H/2,W/2)
    V = ((frame_yuv[1][1]/0.615)*127.5) + 127.5     # (H/2,W/2)

    Y_nv12 = Y.clamp(0,255).to(torch.uint8).contiguous()
    U_nv12 = U.clamp(0,255).to(torch.uint8).contiguous()
    V_nv12 = V.clamp(0,255).to(torch.uint8).contiguous()
    
    # Interleave UV horizontally
    Hc, Wc = U_nv12.shape
    UV = torch.zeros(Hc, Wc*2, dtype=torch.uint8, device=Y.device)
    UV[:,0::2] = U_nv12
    UV[:,1::2] = V_nv12
    # UV = torch.stack((U_nv12, V_nv12), dim=-1).contiguous()
    # UV = UV.reshape(Y_nv12.shape[0] // 2, Y_nv12.shape[1])

    # Concatenate Y + UV vertically
    # nv12 = torch.cat([Y_nv12, UV], dim=0).contiguous()
    nv12 = torch.cat([Y_nv12, UV], dim=0).contiguous()  # (H + H/2, W)
    return nv12


def mask_video(in_video_path, out_h265_video_path, mask_bbox, start_frame_idx, end_frame_idx, batch_size=32,
               preset="P4", rc="constqp", qp=22):
    decoder = nvc.SimpleDecoder(in_video_path, use_device_memory=True, output_color_type=nvc.OutputColorType.RGB)
    video_metadata = decoder.get_stream_metadata()
    frame_w = video_metadata.width
    frame_h = video_metadata.height
    fps = video_metadata.average_fps
    x1, y1, x2, y2 = mask_bbox
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2) 
    # total_frames = video_metadata.num_frames
    # print(f"{frame_w=} {frame_h=} {fps=} {total_frames=}")

    # encoder
    raw_hevc = open(out_h265_video_path, "wb")
    encoder = nvc.CreateEncoder(width=frame_w, height=frame_h, fmt="NV12", usecpuinputbuffer=False, 
                                **{"fps": str(fps), "codec":"hevc", "preset": preset, "rc": rc, "constqp": str(qp)})

    # decode a batch   
    frame_count = 0
    while True:
        # get batch of frames
        decoder_batch = decoder.get_batch_frames(batch_size=batch_size)
        if not decoder_batch:
            break
        
        frames_batch = torch.stack([torch.from_dlpack(f) for f in decoder_batch if f is not None])
        frames_batch = frames_batch.permute(0, 3, 1, 2)  # B, C, H, W
        for frame in frames_batch:
            frame_count += 1

            # mask
            if (start_frame_idx is not None) and (end_frame_idx is not None): # start and end frames in the same video chunk
                if (start_frame_idx <= frame_count-1 <= end_frame_idx):
                    frame[:, y1:y2, x1:x2] = 128
            elif (start_frame_idx is not None): # start frame in this video chunk
                if (frame_count-1 >= start_frame_idx):
                    frame[:, y1:y2, x1:x2] = 128
            elif (end_frame_idx is not None): # end frame in this video chunk
                if (frame_count-1 <= end_frame_idx):
                    frame[:, y1:y2, x1:x2] = 128
            else: # redact entire video chunk
                frame[:, y1:y2, x1:x2] = 128

            # encoding
            yuv420_packed = rgb_to_yuv420_nv12_gpu(frame=frame)
            encoded_frame = encoder.Encode(yuv420_packed)
            if encoded_frame:
                raw_hevc.write(bytearray(encoded_frame))
            
    # Flush encoder and save temp video
    bitstream = encoder.EndEncode()
    while bitstream:
        raw_hevc.write(bytearray(bitstream))
        bitstream = encoder.EndEncode()
    raw_hevc.close()
        
    # cleanup
    del encoder
    del decoder
    gc.collect()
    torch.cuda.empty_cache()


def multi_mask_video(in_video_path, out_h265_video_path, mask_metadata, batch_size=32,
                     preset="P4", rc="constqp", qp=22):
    decoder = nvc.SimpleDecoder(in_video_path, use_device_memory=True, output_color_type=nvc.OutputColorType.RGB)
    video_metadata = decoder.get_stream_metadata()
    frame_w = video_metadata.width
    frame_h = video_metadata.height
    fps = video_metadata.average_fps
    # total_frames = video_metadata.num_frames
    # print(f"{frame_w=} {frame_h=} {fps=} {total_frames=}")

    # encoder
    raw_hevc = open(out_h265_video_path, "wb")
    encoder = nvc.CreateEncoder(width=frame_w, height=frame_h, fmt="NV12", usecpuinputbuffer=False, 
                                **{"fps": str(fps), "codec":"hevc", "preset": preset, "rc": rc, "constqp": str(qp)})

    # decode a batch   
    frame_count = 0
    while True:
        # get batch of frames
        decoder_batch = decoder.get_batch_frames(batch_size=batch_size)
        if not decoder_batch:
            break
        
        frames_batch = torch.stack([torch.from_dlpack(f) for f in decoder_batch if f is not None])
        frames_batch = frames_batch.permute(0, 3, 1, 2)  # B, C, H, W
        for frame in frames_batch:
            for mask in mask_metadata:
                if frame_count in list(range(mask['frame_range'][0], mask['frame_range'][1])):
                    x1, y1, x2, y2 = mask['mask']
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2) 
                    frame[:, y1:y2, x1:x2] = 128

            frame_count += 1

            # encoding
            yuv420_packed = rgb_to_yuv420_nv12_gpu(frame=frame)
            encoded_frame = encoder.Encode(yuv420_packed)
            if encoded_frame:
                raw_hevc.write(bytearray(encoded_frame))
            
    # Flush encoder and save temp video
    bitstream = encoder.EndEncode()
    while bitstream:
        raw_hevc.write(bytearray(bitstream))
        bitstream = encoder.EndEncode()
    raw_hevc.close()
        
    # cleanup
    del encoder
    del decoder
    gc.collect()
    torch.cuda.empty_cache()


def convert_h265_to_mp4(in_h265, fps, out_mp4, out_720p_mp4=None, preset="P4", rc="constqp", qp=22):
    if out_720p_mp4 is None:
        # convert h265 to mp4 
        command = ['ffmpeg',
                    '-y',
                    '-r', str(fps),
                    '-hwaccel', 'cuda',
                    '-hwaccel_output_format', 'cuda',
                    '-i', in_h265,
                    '-c:v', 'hevc_nvenc',
                    '-preset', preset.lower(),
                    '-rc', rc,
                    '-qp', str(qp),
                    out_mp4]
    else:
        # convert h265 to mp4 and resize to 720p
        command = ['ffmpeg',
                    '-y',
                    '-r', str(fps),
                    '-hwaccel', 'cuda',
                    '-hwaccel_output_format', 'cuda',
                    '-i', in_h265,
                    '-c:v', 'hevc_nvenc',
                    '-preset', preset.lower(),
                    '-rc', rc,
                    '-qp', str(qp),
                    out_mp4,
                    '-vf', 'scale_cuda=1280:720',
                    '-c:v', 'hevc_nvenc', 
                    '-preset', preset.lower(), 
                    '-rc', rc, 
                    '-qp', str(qp),
                    '-map', '0:v', 
                    '-map', '0:a?',
                    out_720p_mp4]

    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    for line in proc.stdout:
        print(line, end="")
    proc.wait()


def reset_bbox_frames(in_video_path, reset_video_path, out_h265_video_path, start_frame_idx, end_frame_idx,
                      bbox, batch_size=32, preset="P4", rc="constqp", qp=22):
    # bbox
    x1, y1, x2, y2 = bbox

    # input video
    decoder = nvc.SimpleDecoder(in_video_path, use_device_memory=True, output_color_type=nvc.OutputColorType.RGB)
    video_metadata = decoder.get_stream_metadata()
    frame_w = video_metadata.width
    frame_h = video_metadata.height
    fps = video_metadata.average_fps

    # reset video
    reset_decoder = nvc.SimpleDecoder(reset_video_path, use_device_memory=True, output_color_type=nvc.OutputColorType.RGB)

    # encoder
    raw_hevc = open(out_h265_video_path, "wb")
    encoder = nvc.CreateEncoder(width=frame_w, height=frame_h, fmt="YUV444", usecpuinputbuffer=False, 
                                **{"fps": str(fps), "codec":"hevc", "preset": preset, "rc": rc, "constqp": str(qp)})

    # decode a batch   
    frame_count = 0
    while True:
        # get batch of frames
        decoder_batch = decoder.get_batch_frames(batch_size=batch_size)
        reset_decoder_batch = reset_decoder.get_batch_frames(batch_size=batch_size)
        if not decoder_batch:
            break
        
        frames_batch = torch.stack([torch.from_dlpack(f) for f in decoder_batch if f is not None])
        frames_batch = frames_batch.permute(0, 3, 1, 2).contiguous()  # B, C, H, W

        reset_frames_batch = torch.stack([torch.from_dlpack(f) for f in reset_decoder_batch if f is not None])
        reset_frames_batch = reset_frames_batch.permute(0, 3, 1, 2).contiguous()  # B, C, H, W

        for idx, frame in enumerate(frames_batch):
            frame_count += 1
            reset_frame = reset_frames_batch[idx]

            # reset
            if (start_frame_idx is not None) and (end_frame_idx is not None): # start and end frames in the same video chunk
                if (start_frame_idx <= frame_count-1 <= end_frame_idx):
                    frame[:, y1:y2, x1:x2] = reset_frame[:, y1:y2, x1:x2]
            elif (start_frame_idx is not None): # start frame in this video chunk
                if (frame_count-1 >= start_frame_idx):
                    frame[:, y1:y2, x1:x2] = reset_frame[:, y1:y2, x1:x2]
            elif (end_frame_idx is not None): # end frame in this video chunk
                if (frame_count-1 <= end_frame_idx):
                    frame[:, y1:y2, x1:x2] = reset_frame[:, y1:y2, x1:x2]
            else: # redact entire video chunk
                frame[:, y1:y2, x1:x2] = reset_frame[:, y1:y2, x1:x2]

            # encoding
            yuv444_packed = rgb_to_yuv444_gpu(frame=frame)
            encoded_frame = encoder.Encode(yuv444_packed)
            if encoded_frame:
                raw_hevc.write(bytearray(encoded_frame))
            
    # Flush encoder and save temp video
    bitstream = encoder.EndEncode()
    while bitstream:
        raw_hevc.write(bytearray(bitstream))
        bitstream = encoder.EndEncode()
    torch.cuda.synchronize()
    raw_hevc.close()
        
    # cleanup
    del encoder
    del decoder
    del reset_decoder
    gc.collect()
    torch.cuda.empty_cache()

def reset_frames(in_video_path, reset_video_path, out_h265_video_path, start_frame_idx, end_frame_idx, batch_size=32,
                 preset="P4", rc="constqp", qp=22):
    # input video
    decoder = nvc.SimpleDecoder(in_video_path, use_device_memory=True, output_color_type=nvc.OutputColorType.RGB)
    video_metadata = decoder.get_stream_metadata()
    frame_w = video_metadata.width
    frame_h = video_metadata.height
    fps = video_metadata.average_fps

    # reset video
    reset_decoder = nvc.SimpleDecoder(reset_video_path, use_device_memory=True, output_color_type=nvc.OutputColorType.RGB)

    # encoder
    raw_hevc = open(out_h265_video_path, "wb")
    encoder = nvc.CreateEncoder(width=frame_w, height=frame_h, fmt="NV12", usecpuinputbuffer=False, 
                                **{"fps": str(fps), "codec":"hevc", "preset": preset, "rc": rc, "constqp": str(qp)})

    # decode a batch   
    frame_count = 0
    while True:
        # get batch of frames
        decoder_batch = decoder.get_batch_frames(batch_size=batch_size)
        reset_decoder_batch = reset_decoder.get_batch_frames(batch_size=batch_size)
        if not decoder_batch:
            break
        
        frames_batch = torch.stack([torch.from_dlpack(f) for f in decoder_batch if f is not None])
        frames_batch = frames_batch.permute(0, 3, 1, 2)  # B, C, H, W

        reset_frames_batch = torch.stack([torch.from_dlpack(f) for f in reset_decoder_batch if f is not None])
        reset_frames_batch = reset_frames_batch.permute(0, 3, 1, 2)  # B, C, H, W

        for idx, frame in enumerate(frames_batch):
            frame_count += 1
            reset_frame = reset_frames_batch[idx]

            # reset
            if (start_frame_idx is not None) and (end_frame_idx is not None): # start and end frames in the same video chunk
                if (start_frame_idx <= frame_count-1 <= end_frame_idx):
                    frame = reset_frame
            elif (start_frame_idx is not None): # start frame in this video chunk
                if (frame_count-1 >= start_frame_idx):
                    frame = reset_frame
            elif (end_frame_idx is not None): # end frame in this video chunk
                if (frame_count-1 <= end_frame_idx):
                    frame = reset_frame
            else: # redact entire video chunk
                frame = reset_frame

            # encoding
            yuv420_packed = rgb_to_yuv420_nv12_gpu(frame=frame)
            encoded_frame = encoder.Encode(yuv420_packed)
            if encoded_frame:
                raw_hevc.write(bytearray(encoded_frame))
            
    # Flush encoder and save temp video
    bitstream = encoder.EndEncode()
    while bitstream:
        raw_hevc.write(bytearray(bitstream))
        bitstream = encoder.EndEncode()
    raw_hevc.close()
        
    # cleanup
    del encoder
    del decoder
    del reset_decoder
    gc.collect()
    torch.cuda.empty_cache()


def combine_videos(in_videos_dir, out_video_path, fps=10, preset="P4", rc="constqp", qp=22):
    # get video paths
    in_videos_dir = os.path.abspath(in_videos_dir)
    video_paths = get_filepaths(in_videos_dir, ext=".mp4")
    
    # save video paths in a txt file
    videos_txt_file_path = os.path.join(in_videos_dir, "videos.txt")
    with open(videos_txt_file_path, "w") as f:
        for video_p in video_paths:
            f.write(f"file '{video_p}'\n")
    
    command = [
                "ffmpeg",
                "-y",
                "-fflags", "+genpts",  # Clean timestamps
                "-f", "concat", # Concat demuxer
                "-safe", "0",
                "-i", videos_txt_file_path,
                "-vf", f"fps={fps}:round=down", # for exact fps without dup frames
                "-c:v", "hevc_nvenc",
                "-preset", preset.lower(),
                "-rc", rc,
                "-qp", str(qp),
                "-bf", "0",      #  no B-frames
                "-g", "100",  # full frame every 100
                "-c:a", "aac",
                "-b:a", "96k",
                "-af", "aresample=async=0",
                "-vsync", "passthrough",  # no duplicate or drop frames for matching audio
                "-video_track_timescale", str(fps), # Clean integer timebase
                out_video_path]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="")
    proc.wait()

    # cleanup
    os.remove(os.path.join(in_videos_dir, "videos.txt"))
    print(f"finished concating {len(video_paths)} videos...")


def re_encode_video_gpu(in_video_path, out_video_path, fps=10, preset="P4", rc="constqp", qp=22):
    command = ["ffmpeg", "-y",
               "-fflags", "+genpts",
               "-hwaccel", "cuda",
               "-hwaccel_output_format", "cuda",
               "-i", in_video_path,
               "-vf", f"fps={fps}:round=down", # for exact fps without dup frames
               "-c:v", "hevc_nvenc",
               "-preset", preset.lower(),
               "-rc", rc,
               "-qp", str(qp),
               "-bf", "0",      #  no B-frames
               "-g", "100",  # full frame every 100
               "-c:a", "aac",
               "-b:a", "96k",
               "-af", "aresample=async=0",
               "-vsync", "passthrough",  # no duplicate or drop frames for matching audio
               "-video_track_timescale", str(fps), # Clean integer timebase 
               out_video_path]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    for line in proc.stdout:
        print(line, end="")
    proc.wait()


def strip_audio(in_video_path, out_audio_path):
    command = ['ffmpeg', 
               '-y', 
               '-i', in_video_path, 
               '-map', '0:a:0', 
               '-c:a', 'copy', 
               out_audio_path]
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    for line in proc.stdout:
        print(line, end="")
    proc.wait()
    