# 🎥 CCTV Anomaly Detection System

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?style=flat-square&logo=pytorch)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?style=flat-square&logo=streamlit)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

> Real-time anomaly detection in CCTV surveillance footage using deep
> learning. Automatically flags suspicious activity frame-by-frame with
> confidence scores, powered by a CNN trained on the UCSD Pedestrian Dataset.

---

## 🧠 How It Works

```text
📹 Video Input
↓
🖼️ Frame Extraction (OpenCV)
↓
🔲 Preprocessing → Resize (64×64) → Grayscale → Normalize → Tensor
↓
🧠 Convolutional Autoencoder (trained on UCSD Ped2 Dataset)
↓
📊 Reconstruction Error per Frame
↓
⚡ Threshold Check (trained threshold: 0.005069)
↓
🚨 Result → Dashboard + JSON Report
```

**Low reconstruction error** → ✅ Normal Activity
**High reconstruction error** → 🚨 Anomalous Activity

The model learns to reconstruct *normal* frames. When it encounters something unusual (cyclist, skater, vehicle in a pedestrian zone), the reconstruction is poor — and the high error flags it as anomalous.

---

## ✨ Features

- 🔍 **Frame-level anomaly scoring** — every frame gets a confidence score
- ⚡ **Real-time REST API** — FastAPI backend with `/analyze-video`, `/health`, `/metrics` endpoints
- 📊 **Live dashboard** — Streamlit UI with interactive anomaly timeline, threshold slider, and frame viewer
- 🎬 **UCSD Ped2 support** — converts raw `.tif` sequences to `.mp4` for testing
- 🧪 **Synthetic demo videos** — auto-generates normal + anomalous test videos
- 📈 **Prometheus metrics** — production-grade monitoring with request latency, frame counts
- 🔄 **Async job queue** — background video processing for long videos
- 🎚️ **Dynamic threshold** — adjust sensitivity in real-time without re-inference

---

## 🗂️ Project Structure

```
cctv-anomaly-detection/
├── app.py                     # FastAPI backend (REST API)
├── dashboard.py               # Streamlit frontend (Web UI)
├── config.py                  # Training configuration
├── settings.py                # Runtime settings (pydantic-settings)
├── main.py                    # Model training script
├── generate_demo_videos.py    # Creates synthetic test videos
├── run_inference.py           # CLI inference + results JSON
├── convert_ucsd_to_mp4.py     # Converts UCSD .tif dataset to .mp4
├── export_model.py            # ONNX model export
├── models/
│   ├── autoencoder.py         # Convolutional Autoencoder architecture
│   └── detector.py            # Anomaly detection pipeline
├── data/
│   ├── preprocessing.py       # Video frame preprocessing
│   ├── dataset.py             # Dataset loaders
│   └── synthetic_data.py      # Synthetic data generation
├── utils/
│   ├── logging_utils.py       # Structured JSON logging
│   ├── file_utils.py          # File management utilities
│   └── gpu_utils.py           # GPU monitoring
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── Dockerfile                 # Container deployment
├── docker-compose.yml         # Multi-service deployment
├── EVALUATOR_DEMO_GUIDE.md    # Demo walkthrough
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/nithinveeranki/cctv-anomaly-detection.git
cd cctv-anomaly-detection
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure
```bash
cp .env.example .env
# Edit .env if needed — defaults work out of the box
```

### 3. Train or Download Model
```bash
# Option A: Train from scratch
python main.py

# Option B: Place a pre-trained model at outputs/trained_model.pth
```

### 4. Run
```bash
# Terminal 1 — Start API
uvicorn app:app --host 0.0.0.0 --port 8000

# Terminal 2 — Start Dashboard
streamlit run dashboard.py
```

Open **http://localhost:8501** → upload a video → see results live.

---

## 🧪 Test with Demo Videos

```bash
# Generate synthetic normal + anomaly videos
python generate_demo_videos.py

# Run inference and get JSON report
python run_inference.py
```

### Convert UCSD Dataset for Testing
```bash
# Convert UCSD Ped2 .tif image sequences to .mp4
python convert_ucsd_to_mp4.py
```

This creates 28 test videos (16 normal + 12 anomalous) in `demo_videos/ucsd/`.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit Dashboard                   │
│              http://localhost:8501                       │
└──────────────────────┬──────────────────────────────────┘
                       │ HTTP (upload video)
                       ▼
┌─────────────────────────────────────────────────────────┐
│                  FastAPI Backend                         │
│              http://localhost:8000                       │
│                                                         │
│  /analyze-video  /health  /metrics  /jobs/submit        │
│                                                         │
│  ┌─────────────────────────────────────────────────┐    │
│  │         Convolutional Autoencoder               │    │
│  │    Encoder: 64→32→16→8→4 → 256-dim latent      │    │
│  │    Decoder: 256-dim → 4→8→16→32→64              │    │
│  │         trained_model.pth (13.3 MB)             │    │
│  └─────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────┘
```

---

## 🏗️ Tech Stack

| Technology | Version | Purpose |
|---|---|---|
| Python | 3.10+ | Core language |
| PyTorch | 2.0+ | Deep learning framework |
| OpenCV | 4.8+ | Video frame extraction |
| FastAPI | 0.100+ | REST API backend |
| Streamlit | 1.28+ | Interactive dashboard |
| Uvicorn | 0.23+ | ASGI server |
| Plotly | 5.0+ | Interactive anomaly charts |
| Prometheus | 0.17+ | Production metrics |
| Pydantic | 2.0+ | Settings & validation |

---

## 📊 Dataset

Trained on the **UCSD Pedestrian Dataset (Ped2)**:
- 16 normal training clips (pedestrians walking)
- 12 anomalous test clips (cyclists, skaters, vehicles in pedestrian zones)
- Frame resolution: 240×360
- [Dataset info](http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm)

---

## 🐳 Docker

```bash
docker-compose up --build
```

This starts both the FastAPI backend and Streamlit dashboard.

---

## 📄 License

MIT License © 2026 Nithin_Veeranki
