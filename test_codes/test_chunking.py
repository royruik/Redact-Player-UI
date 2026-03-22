"""
test_chunking.py
----------------
Standalone test for the split_video chunking logic.
Run:  python test_chunking.py "C:/path/to/your/video.mp4"
"""

import os
import sys
import math
import shutil
import cv2

# ── config ────────────────────────────────────────────────────────────────────
TEST_OUT_DIR = "./test_chunks"
RES_SECS     = 30          # same value used in the app

# ── helpers ───────────────────────────────────────────────────────────────────
def log(msg): print(msg, flush=True)

def fail(msg):
    print(f"\n  FAIL: {msg}")
    sys.exit(1)

def check(condition, msg):
    if condition:
        print(f"  PASS: {msg}")
    else:
        fail(msg)

# ── main test ─────────────────────────────────────────────────────────────────
def run(file_path):
    # ── 1. open source video ──────────────────────────────────────────────────
    log(f"\n[1] Opening source: {file_path}")
    cap = cv2.VideoCapture(file_path)
    check(cap.isOpened(), "source video opens with OpenCV")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_secs   = total_frames / fps
    cap.release()

    frames_per_chunk  = math.ceil(RES_SECS * fps)
    num_chunks        = math.ceil(total_secs / RES_SECS)

    log(f"     {frame_w}x{frame_h} @ {fps:.2f}fps  |  "
        f"{total_frames} frames  |  {total_secs:.1f}s  |  {num_chunks} chunks expected")

    # ── 3. clean output dir ───────────────────────────────────────────────────
    log(f"\n[2] Preparing output dir: {TEST_OUT_DIR}")
    if os.path.exists(TEST_OUT_DIR):
        shutil.rmtree(TEST_OUT_DIR)
    out_4K  = os.path.join(TEST_OUT_DIR, "4K")
    out_720 = os.path.join(TEST_OUT_DIR, "720p")
    os.makedirs(out_4K)
    os.makedirs(out_720)
    log("     done")

    # ── 3. run OpenCV chunking ────────────────────────────────────────────────
    log(f"\n[3] Splitting into {num_chunks} chunk(s) ({RES_SECS}s each)...")

    cap    = cv2.VideoCapture(file_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for idx in range(1, num_chunks + 1):
        path_4K  = os.path.join(out_4K,  f"video_{idx}.mp4")
        path_720 = os.path.join(out_720, f"video_{idx}.mp4")

        log(f"     chunk {idx}/{num_chunks}...")

        writer_4K  = cv2.VideoWriter(path_4K,  fourcc, fps, (frame_w, frame_h))
        writer_720 = cv2.VideoWriter(path_720, fourcc, fps, (1280, 720))

        f_cnt = 0
        while f_cnt < frames_per_chunk:
            ret, frame = cap.read()
            if not ret:
                break
            f_cnt += 1
            writer_4K.write(frame)
            writer_720.write(cv2.resize(frame, (1280, 720)))

        writer_4K.release()
        writer_720.release()

    cap.release()
    log("     OpenCV splitting finished")

    # ── 4. verify file count ──────────────────────────────────────────────────
    log(f"\n[4] Checking file counts...")
    files_4K  = sorted(os.listdir(out_4K))
    files_720 = sorted(os.listdir(out_720))
    check(len(files_4K)  == num_chunks, f"4K  folder has {num_chunks} files (got {len(files_4K)})")
    check(len(files_720) == num_chunks, f"720p folder has {num_chunks} files (got {len(files_720)})")

    # ── 5. verify each chunk opens and has frames ─────────────────────────────
    log(f"\n[5] Verifying each chunk with OpenCV...")
    total_4K_frames  = 0
    total_720_frames = 0

    for i in range(1, num_chunks + 1):
        # 4K
        c = cv2.VideoCapture(os.path.join(out_4K, f"video_{i}.mp4"))
        check(c.isOpened(), f"4K  chunk {i} opens")
        nf = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        w  = int(c.get(cv2.CAP_PROP_FRAME_WIDTH))
        h  = int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
        check(nf > 0,        f"4K  chunk {i} has {nf} frames")
        check(w == frame_w and h == frame_h,
              f"4K  chunk {i} resolution {w}x{h} matches source {frame_w}x{frame_h}")
        # actually read the first frame
        ret, _ = c.read()
        check(ret,           f"4K  chunk {i} first frame is readable")
        total_4K_frames += nf
        c.release()

        # 720p
        c = cv2.VideoCapture(os.path.join(out_720, f"video_{i}.mp4"))
        check(c.isOpened(), f"720p chunk {i} opens")
        nf = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        w  = int(c.get(cv2.CAP_PROP_FRAME_WIDTH))
        h  = int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
        check(nf > 0,        f"720p chunk {i} has {nf} frames")
        check(w == 1280 and h == 720,
              f"720p chunk {i} resolution {w}x{h} == 1280x720")
        ret, _ = c.read()
        check(ret,           f"720p chunk {i} first frame is readable")
        total_720_frames += nf
        c.release()

    # ── 6. frame count sanity ─────────────────────────────────────────────────
    log(f"\n[6] Frame count sanity...")
    tolerance = fps * 2   # allow 2 seconds of drift (keyframe alignment)
    check(
        abs(total_4K_frames - total_frames) <= tolerance,
        f"4K  total frames {total_4K_frames} within ±{int(tolerance)} of source {total_frames}"
    )
    check(
        abs(total_720_frames - total_frames) <= tolerance,
        f"720p total frames {total_720_frames} within ±{int(tolerance)} of source {total_frames}"
    )

    # ── 7. cleanup ────────────────────────────────────────────────────────────
    log(f"\n[7] Cleaning up {TEST_OUT_DIR}...")
    shutil.rmtree(TEST_OUT_DIR)
    log("     done")

    log("\n========================================")
    log("  ALL CHECKS PASSED — chunking works OK")
    log("========================================\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_chunking.py <path_to_video>")
        sys.exit(1)
    run(sys.argv[1])