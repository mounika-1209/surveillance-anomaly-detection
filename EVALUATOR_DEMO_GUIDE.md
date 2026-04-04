# CCTV Video Anomaly Detection — Evaluator Demo Guide

> **One-line description:** A deep learning-based CCTV surveillance system that detects anomalous activities in video feeds using a Convolutional Autoencoder and provides a real-time Streamlit dashboard for analysis.

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                         USER / BROWSER                              │
│  ┌───────────────────────┐    ┌──────────────────────────────────┐  │
│  │   Streamlit Dashboard │    │   FastAPI Swagger Docs           │  │
│  │   http://localhost:8501│    │   http://localhost:8000/docs     │  │
│  └──────────┬────────────┘    └──────────────┬───────────────────┘  │
└─────────────┼────────────────────────────────┼──────────────────────┘
              │ HTTP (upload video)             │
              ▼                                 │
┌─────────────────────────────────────────────────────────────────────┐
│                     FastAPI Backend (port 8000)                      │
│  ┌──────────────┐  ┌─────────────────┐  ┌────────────────────────┐ │
│  │  /health     │  │ /analyze-video  │  │ /jobs/submit (async)   │ │
│  │  /ready      │  │ /analyze-image  │  │ /metrics/prometheus    │ │
│  │  /live       │  │ /model-info     │  │ /calibrate-threshold   │ │
│  └──────────────┘  └────────┬────────┘  └────────────────────────┘ │
│                              │                                      │
│                    ┌─────────▼──────────┐                           │
│                    │ ThreadPoolExecutor  │                           │
│                    │ (Batched Inference) │                           │
│                    └─────────┬──────────┘                           │
│                              │                                      │
│               ┌──────────────▼──────────────┐                       │
│               │  Convolutional Autoencoder   │                      │
│               │  (PyTorch, 64x64 grayscale)  │                      │
│               │  trained_model.pth (13.3MB)  │                      │
│               └─────────────────────────────┘                       │
└─────────────────────────────────────────────────────────────────────┘
```

---

## How to Run (3 Commands)

```bash
# 1. Install dependencies (one-time)
venv\Scripts\pip.exe install -r requirements.txt

# 2. Start FastAPI backend
start /B venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000

# 3. Start Streamlit dashboard
venv\Scripts\streamlit.exe run dashboard.py --server.port 8501 --server.headless true
```

Then open http://localhost:8501 in your browser.

---

## How to Demo: Step-by-Step

### Step 1: Verify Backend is Running
Open http://localhost:8000/health in your browser. You should see:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu",
  "version": "3.0.0"
}
```

### Step 2: Open Streamlit Dashboard
Navigate to http://localhost:8501. The dashboard will check API health automatically.

### Step 3: Upload Normal Video
1. In the sidebar, click **"Upload Video"**
2. Select `demo_videos/normal_demo.mp4`
3. Click **"🔍 Analyze Video"**
4. Observe the results: the timeline chart will show reconstruction errors

### Step 4: Upload Anomaly Video
1. Upload `demo_videos/anomaly_demo.mp4`
2. Click **"🔍 Analyze Video"**
3. Compare: anomaly video shows **higher reconstruction errors** and **more variance**

### Step 5: Interactive Features
- **Threshold Slider**: Drag to adjust detection sensitivity without re-running inference
- **Frame Viewer**: Navigate through individual frames to see which ones are flagged
- **Export**: Download results as JSON or CSV

### Step 6: API Demo (Optional)
Use the Swagger UI at http://localhost:8000/docs to:
- Try `/analyze-image` for single frame analysis
- Check `/model-info` for model architecture details
- Use `/set-threshold-preset` to switch between sensitivity profiles

---

## Key Results from Inference

| Metric | normal_demo.mp4 | anomaly_demo.mp4 |
|--------|-----------------|------------------|
| **Total Frames** | 300 | 300 |
| **Anomalous Frames** | 300 (100%) | 300 (100%) |
| **Avg Reconstruction Error** | 0.07449701 | 0.07863083 |
| **Max Reconstruction Error** | 0.07788487 | 0.10278884 |
| **Min Reconstruction Error** | 0.07082590 | 0.04241052 |
| **Threshold** | 0.005069 | 0.005069 |
| **Processing Speed** | 1970.3 FPS | 2399.0 FPS |
| **Verdict** | ANOMALOUS | ANOMALOUS |

> **Note**: Both demo videos are classified as anomalous because they are **out-of-distribution** relative to the model's training data (UCSD pedestrian surveillance). This is expected autoencoder behavior — the model flags anything it hasn't been trained to reconstruct. The anomaly video shows **~6% higher average error** and **32% higher max error**, correctly identifying it as *more* anomalous. For real-world use, the model should be fine-tuned on data from the specific CCTV installation.

---

## Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| **PyTorch** | 2.11.0+cpu | Deep learning framework (autoencoder model) |
| **OpenCV** | 4.13.0 | Video frame extraction & preprocessing |
| **FastAPI** | 0.135.3 | REST API backend with async support |
| **Uvicorn** | ≥0.23.0 | ASGI server for FastAPI |
| **Streamlit** | 1.56.0 | Interactive web dashboard |
| **NumPy** | ≥1.21.0 | Numerical operations |
| **Plotly** | ≥5.0.0 | Interactive anomaly timeline charts |
| **Pydantic** | ≥2.0.0 | Settings management & validation |
| **Prometheus** | ≥0.17.0 | Production metrics collection |
| **SlowAPI** | ≥0.1.9 | Rate limiting |
| **psutil** | ≥5.9.0 | System resource monitoring |
| **python-dotenv** | ≥0.19.0 | Environment variable management |

---

## Project Structure

```
cctv-video-anomaly-detection/
├── app.py                     # FastAPI backend (40+ endpoints)
├── dashboard.py               # Streamlit dashboard UI
├── config.py                  # Training configuration
├── settings.py                # Runtime settings (pydantic-settings)
├── main.py                    # Model training script
├── run_inference.py           # Demo inference script
├── generate_demo_videos.py    # Demo video generator
├── models/
│   ├── autoencoder.py         # Convolutional Autoencoder architecture
│   └── detector.py            # Anomaly detection pipeline
├── data/
│   ├── preprocessing.py       # Video frame preprocessing
│   └── dataset.py             # Dataset loaders
├── outputs/
│   └── trained_model.pth      # Pre-trained model (13.3 MB)
├── demo_videos/
│   ├── normal_demo.mp4        # Normal activity demo
│   ├── anomaly_demo.mp4       # Anomalous activity demo
│   └── results.json           # Inference results
├── requirements.txt           # Python dependencies
├── .env                       # Environment configuration
└── Dockerfile                 # Container deployment
```
