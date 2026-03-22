"""
benchmark_fps.py  —  Display pipeline speed test
Usage: python benchmark_fps.py path/to/your_video.mp4
       (quotes not needed even if path has spaces or CJK characters)
"""
import sys, os, time, tempfile, shutil, cv2, numpy as np

def open_cap(path: str):
    """Open a VideoCapture, handling Unicode paths by symlinking to ASCII temp."""
    backend = cv2.CAP_MSMF if sys.platform == "win32" else (
              cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY)

    cap = cv2.VideoCapture(path, backend)
    if cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_WIDTH) > 0:
        return cap, None   # opened fine

    # MSMF failed (Unicode/space in path) — copy to ASCII temp file
    ext     = os.path.splitext(path)[1] or ".mp4"
    tmpdir  = tempfile.mkdtemp(prefix="rp_bench_")
    tmpfile = os.path.join(tmpdir, "video" + ext)
    print(f"  [info] MSMF can't open path directly (Unicode/spaces). Copying to temp…")
    shutil.copy2(path, tmpfile)
    cap = cv2.VideoCapture(tmpfile, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(tmpfile)
    return cap, tmpdir   # caller must rmtree tmpdir when done

def benchmark(video_path: str, n_frames: int = 300):
    print(f"\nBenchmarking: {video_path}")
    print(f"Frames to test: {n_frames}\n")

    cap, tmpdir = open_cap(video_path)
    if not cap.isOpened():
        print("ERROR: Could not open video."); return

    fps_native = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video:  {w}x{h}  @  {fps_native:.2f} fps")
    print(f"Frame:  {w*h*3/1024/1024:.1f} MB per frame\n")

    # Stage 1: cap.read() decode speed
    t0 = time.perf_counter()
    frames_read = 0
    last_frame  = None
    for _ in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        if ret:
            last_frame = frame
            frames_read += 1
    t1 = time.perf_counter()
    decode_ms  = (t1 - t0) / max(frames_read, 1) * 1000
    decode_fps = 1000.0 / decode_ms if decode_ms > 0 else 0
    print(f"Stage 1 — cap.read() decode:      {decode_fps:>7.0f} fps  ({decode_ms:.2f} ms/frame)")

    if last_frame is None:
        print("ERROR: could not read any frames."); return

    # Stage 2: np.ascontiguousarray (what paintGL does before GL upload)
    t0 = time.perf_counter()
    for _ in range(n_frames):
        fc = np.ascontiguousarray(last_frame)
    t1 = time.perf_counter()
    cont_ms  = (t1 - t0) / n_frames * 1000
    cont_fps = 1000.0 / cont_ms
    print(f"Stage 2 — np.ascontiguousarray:   {cont_fps:>7.0f} fps  ({cont_ms:.3f} ms/frame)")

    # Stage 3: GL upload estimate (memory bandwidth)
    frame_bytes  = w * h * 3
    pcie_bw      = 16 * 1024 * 1024 * 1024   # PCIe 3.0 x16 bytes/s
    gl_ms        = frame_bytes / pcie_bw * 1000
    gl_fps       = 1000.0 / gl_ms if gl_ms > 0 else 99999
    print(f"Stage 3 — GL upload (PCIe est.):  {gl_fps:>7.0f} fps  ({gl_ms:.2f} ms/frame)")

    # Qt/Python loop minimum overhead
    qt_ms = 2.0

    # Total ceiling
    total_ms  = decode_ms + cont_ms + gl_ms + qt_ms
    total_fps = 1000.0 / total_ms

    print(f"\n── Ceiling estimate ─────────────────────────────────────")
    print(f"  decode:        {decode_ms:.2f} ms")
    print(f"  ascontiguous:  {cont_ms:.3f} ms")
    print(f"  GL upload:     {gl_ms:.2f} ms")
    print(f"  Qt overhead:   {qt_ms:.2f} ms")
    print(f"  ─────────────────────")
    print(f"  Total:         {total_ms:.2f} ms  →  {total_fps:.0f} fps max")
    print(f"\n  Native video:  {fps_native:.2f} fps")
    print(f"  Can keep up?   {'✓ YES' if total_fps >= fps_native else f'✗ NO  (drops ~{fps_native - total_fps:.0f} fps)'}")

    cap.release()
    if tmpdir:
        shutil.rmtree(tmpdir, ignore_errors=True)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python benchmark_fps.py path/to/video.mp4")
        sys.exit(1)
    # Join all args to handle paths with spaces (no need for quotes in shell)
    path = " ".join(sys.argv[1:])
    benchmark(path)