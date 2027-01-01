import pickle
import numpy as np
from pathlib import Path

from insightface.app import FaceAnalysis


GALLERY_FILE = Path("data/gallery.pkl")

THRESHOLD = 0.4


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


def match(emb, gallery):
    best_name, best_score = "unknown", -1.0
    for name, embs in gallery.items():
        score = float(np.max(np.stack(embs) @ emb))
        if score > THRESHOLD:
            best_name, best_score = name, score
    if best_score < THRESHOLD:
        return "unknown", best_score
    return best_name, best_score
