import sys
import cv2
from common import load_app, load_gallery, save_gallery

if len(sys.argv) < 2:
    raise SystemError("Usage: python enroll_rec/enroll.py <name>")
name = sys.argv[1]
TARGET = 8

app = load_app()
gallery = load_gallery()
