# Redact-Player
Video player for redacting faces and selected regions

## Prerequisites
- This project is developed using vscode and devcontainers
- Dependencies are provided as Docker env under `.devcontainer`
- Yolo weight are obtained from "https://github.com/YapaLab/yolo-face"
- For option 2 (pre-prep), yolo model was exported using torch at model.model sub-level (not ultralytics model level).
- For windows - run VcXsrv (Xlaunch) with "multiple windows" --> "Start no client" --> "Disable access control" options to display GUI from docker container.

## Features
- Input: 4K video mp4 file
- Splits into small video chunks both in 4K and 720p
- Video player (720p) - with speed control, jump in timeline, next and previous frames, and displaying frame number.
- Face redaction - face detection + mask the bboxes with zero value pixels
- Static redaction - custom user selected bbox masked from the selected start and end frames
- Reset Raw - reset the selected frames with raw frames
- Reset face redacted - reset the selected frames with face redacted frames
- Tracker - OpenCV CSRT tracker applied on selected frames. Need to select a bbox on the starting frame. This is super slow as the tracker applied to 4K resolution on CPU.
- Export edited video (4K resolution)

## Option 1 - Videos under 5 mins
- [main.py](main.py) use this for smaller videos under 5 mins
- Use Option 2, if you video file encoded with audio data as well 
- Video encoding and decoding happens in cpu using OpenCV
<img width="1276" height="763" alt="Screenshot 2025-11-24 182959" src="https://github.com/user-attachments/assets/5a328f3a-24de-4b12-b06b-daf688637547" />

## Option 2 - Use this for longer duration videos
- Video encoding and decoding offloaded to the gpu
- This option also produces output redacted with audio and separated audio as output
- Only 720p video decoding happens on cpu (OpenCV) for display purposes
- step 1: [video_cuda_face_redaction.py](video_cuda_face_redaction.py) - apply face detection + redaction on a video
- step 2: [video_cuda_resize_and_chunks.py](video_cuda_resize_and_chunks.py) - splits video into small chunks. Use face redacted video from step 1 as input, and repeat with raw video file as well.
- step 3: [main_pre_splits.py](main_pre_splits.py) - main gui for video editing. Use output folder from step 2 as input.
<img width="1279" height="764" alt="Screenshot 2025-11-24 191850" src="https://github.com/user-attachments/assets/e73914cb-1979-4140-a7a2-64b90706a66a" />

## Internal
- Yolo models are present in research drive at Projects\RedactPlayer\Yolo-Models

## Future Work
- Faster Tracker - potentially that works on GPU
- Retrain yolo model for face detection based on custom dataset


