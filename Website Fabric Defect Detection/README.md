---
title: Fabric Defect Detection API
emoji: 🧵
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Fabric Defect Detection API

Backend FastAPI untuk klasifikasi biner cacat kain (**Hatali** = cacat, **Hatasiz** = normal)
memakai EfficientNetV2-B0 (Keras 3). Ambang keputusan dibaca dari `model/efficientnetv2b0_s123_info.json`.

## Tim

- Leonasta Mahardhika Santoso
- Kevin Kristianto
- Jansen Evan Sunjaya
- Vianca Angelique Santosa
- Veronika

## Endpoint

| Method | Path           | Keterangan |
|--------|----------------|------------|
| GET    | `/`            | `{"status":"ok","model":"EfficientNetV2-B0"}` |
| GET    | `/api/info`    | model, threshold, label |
| POST   | `/api/predict` | multipart/form-data, field `file` -> `{prob_hatali, threshold, label, ms}`. 400 jika bukan gambar. |

```bash
curl -F "file=@kain.jpg" http://localhost:7860/api/predict
```

## Frontend

Halaman web statis ada di `frontend/index.html` dan dilayani FastAPI di **`/ui/`**
(mis. `http://localhost:7860/ui/` atau `https://<user>-<space>.hf.space/ui/`).
Fitur: kamera (pilih perangkat, ambil & periksa, mode live), unggah foto, bar probabilitas,
dan slider ambang untuk melihat efeknya (hanya tampilan; API tetap memakai ambang dari model).

Kamera di browser hanya jalan lewat `https://` atau `localhost`. Untuk memakai frontend dari
tempat lain (mis. GitHub Pages), buka `index.html?api=https://<user>-<space>.hf.space`
atau isi kolom "API" di bagian bawah halaman, dan atur `ALLOWED_ORIGINS` di server.

## Variabel lingkungan

- `PORT` (bawaan `7860`)
- `ALLOWED_ORIGINS` asal CORS dipisah koma (bawaan `*`), mis. `https://situs-saya.com,http://localhost:3000`

## Menjalankan lokal

```bash
python -m venv .venv && .venv/Scripts/activate   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Deploy ke Hugging Face Spaces (SDK Docker)

1. Buat Space baru di huggingface.co, pilih SDK **Docker** (template Blank).
2. Clone repo Space, lalu salin semua isi folder ini ke dalamnya (`app.py`, `Dockerfile`, `requirements.txt`, `README.md`, folder `model/`).
3. File model (25 MB) harus lewat Git LFS:
   ```bash
   git lfs install
   git lfs track "*.keras"
   git add .gitattributes
   git add .
   git commit -m "Deploy API deteksi cacat kain"
   git push
   ```
   (File `.gitattributes` di folder ini sudah memuat aturan LFS untuk `*.keras`.)
4. Tunggu build selesai. API tersedia di `https://<user>-<space>.hf.space`.
5. Untuk membatasi CORS, set `ALLOWED_ORIGINS` di Settings -> Variables and secrets.
