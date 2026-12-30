import pickle
from pathlib import Path

import numpy as np
from insightface.app import FaceAnalysis

GALLERY_FILE = Path("data/gallery.pk1")


def load_app():
    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


def load_gallery():
    if GALLERY_FILE.exists():
        with open(GALLERY_FILE, "rb") as f:
            return pickle.load(f)
    return {}


def save_gallery(gallery):
    GALLERY_FILE.parent.mkdir(exist_ok=True)
    with open(GALLERY_FILE, "wb") as f:
        pickle.dump(gallery, f)
