import time
import cv2

from common import match

FRAMES_PER_SCAN = 5
FRAME_GAP = 3
MIN_DET_SCORE = 0.5


def open_source(src=0):
    """A webcam index, a video file path or a phone stream URL all work here"""
    cam = cv2.VideoCapture(src)
    if not cam.isOpened():
        raise SystemExit(f"Could not open video source: {src}")
    return cam


def read_latest(cam, flush=4):
    """Webcams keep a few old frames in a buffer. Skip them and return a fresh one."""
    for _ in range(flush):
        cam.grab()
    ok, frame = cam.retrieve()
    return frame if ok else None


def grab_burst(cam, n=FRAMES_PER_SCAN, gap=FRAME_GAP):
    frames = []
    for _ in range(n):
        frame = read_latest(cam)
        if frame is not None:
            frames.append(frame)
        time.sleep(gap)
    return frames


def recognise_frame(app, gallery, frame):
    """Return {name: best_score} for the enrolled students found in one frame"""
    seen = {}
    for face in app.get(frame):
        if face.det_score < MIN_DET_SCORE:
            continue
        name, score = match(face.normed_embedding, gallery)
        if name != "unknown":
            seen[name] = max(seen.get(name, -1.0), score)
    return seen


def run_scan(app, gallery, cam):
    start = time.perf_counter()
    frames = grab_burst(cam)
    if not frames:
        frames = grab_burst(cam)
    if not frames:
        return {"status": "failed", "seen": {}, "frames": 0, "seconds": 0.0}
    seen = {}
    for frame in frames:
        for name, score in recognise_frame(app, gallery, frame).items():
            seen[name] = max(seen.get(name, -1.0), score)

    return {
        "status": "completed",
        "seen": seen,
        "frames": len(frames),
        "seconds": time.perf_counter() - start,
    }
