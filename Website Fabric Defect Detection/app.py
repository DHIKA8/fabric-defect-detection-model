"""API deteksi cacat kain (Hatali = cacat, Hatasiz = normal) dengan EfficientNetV2-B0."""
import io
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # oneDNN membuat EfficientNetV2 jauh lebih lambat di CPU

import keras
import numpy as np
import tensorflow as tf
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "efficientnetv2b0_s123_deploy.keras"
INFO_PATH = BASE_DIR / "model" / "efficientnetv2b0_s123_info.json"
MODEL_NAME = "EfficientNetV2-B0"
IMG_SIZE = 224

with open(INFO_PATH, encoding="utf-8") as f:
    INFO = json.load(f)
THRESHOLD = float(INFO["threshold"])
LABELS = {str(k): v for k, v in INFO["labels"].items()}

_state = {"model": None}
_lock = threading.Lock()


def decode_image(data: bytes) -> tf.Tensor:
    """Decode ke tensor (H, W, 3). Cadangan: Pillow + exif_transpose (mis. WebP)."""
    try:
        return tf.io.decode_image(data, channels=3, expand_animations=False)
    except Exception:
        try:
            with Image.open(io.BytesIO(data)) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                arr = np.asarray(im, dtype=np.uint8)
            return tf.constant(arr, dtype=tf.uint8)
        except Exception as exc:
            raise ValueError("bukan gambar valid") from exc


def preprocess(data: bytes) -> np.ndarray:
    """Pra-pemrosesan identik dengan training. Mengembalikan (1, 224, 224, 3) float32 0..255."""
    img = decode_image(data)
    h, w = int(img.shape[0]), int(img.shape[1])
    if h < 1 or w < 1:
        raise ValueError("gambar kosong")
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    img = img[top:top + side, left:left + side, :]  # potong persegi dari tengah
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE), antialias=True)
    img = tf.round(img)
    img = tf.clip_by_value(img, 0.0, 255.0)
    img = tf.cast(img, tf.uint8)
    img = tf.cast(img, tf.float32)
    return tf.expand_dims(img, 0).numpy()


def run_model(x: np.ndarray) -> float:
    with _lock:
        out = _state["model"](x, training=False)
    return float(np.asarray(out).reshape(-1)[0])


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    _state["model"] = model
    run_model(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32))  # warm-up
    yield
    _state["model"] = None


app = FastAPI(title="Fabric Defect Detection API", lifespan=lifespan)

origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "ok", "model": MODEL_NAME}


@app.get("/api/info")
def info():
    return {"model": MODEL_NAME, "threshold": THRESHOLD, "labels": LABELS}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="File kosong atau bukan gambar yang valid.")
    t0 = time.perf_counter()
    try:
        x = preprocess(data)
    except Exception:
        raise HTTPException(status_code=400, detail="File bukan gambar yang valid.")
    prob = run_model(x)
    ms = (time.perf_counter() - t0) * 1000.0
    label = LABELS["1"] if prob >= THRESHOLD else LABELS["0"]
    return {"prob_hatali": prob, "threshold": THRESHOLD, "label": label, "ms": round(ms, 2)}


# Frontend statis di /ui (tidak mengubah kontrak GET / dan /api/*).
UI_DIR = BASE_DIR / "frontend"
if UI_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=str(UI_DIR), html=True), name="ui")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
