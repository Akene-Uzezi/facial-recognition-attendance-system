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
