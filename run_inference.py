"""
Run inference on demo videos using the trained anomaly detection model.

Loads model from .env MODEL_PATH, runs inference on both demo videos,
and saves results to demo_videos/results.json.
"""

import os
import sys
import json
import time
import numpy as np
import cv2
import torch
from dotenv import load_dotenv

# Load environment
load_dotenv()

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.autoencoder import ConvolutionalAutoencoder


def load_model(model_path, device, latent_dim=256):
    """Load trained model from checkpoint."""
    print(f"  Loading model from: {model_path}")
    
    if not os.path.exists(model_path):
        print(f"  ERROR: Model file not found at {model_path}")
        sys.exit(1)
    
    model = ConvolutionalAutoencoder(input_channels=1, latent_dim=latent_dim)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    threshold = checkpoint.get("threshold") or 0.005069
    if isinstance(threshold, torch.Tensor):
        threshold = threshold.item()
    threshold = float(threshold)
    
    print(f"  Model loaded successfully")
    print(f"  Threshold: {threshold:.6f}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model, threshold


def process_video(video_path, model, device, threshold, frame_size=(64, 64), batch_size=32):
    """Run inference on a video and return per-frame results."""
    print(f"\n  Processing: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ERROR: Cannot open video {video_path}")
        return None
    
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"  Video: {total_video_frames} frames, {fps:.0f} FPS, {total_video_frames/fps:.1f}s duration")
    
    # Extract and preprocess frames
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, frame_size)
        normalized = resized.astype(np.float32) / 255.0
        frames.append(normalized)
    cap.release()
    
    if not frames:
        print("  ERROR: No frames extracted")
        return None
    
    # Convert to tensor
    frames_array = np.stack(frames)
    frames_tensor = torch.from_numpy(frames_array).unsqueeze(1).to(device)
    
    # Batched inference
    reconstruction_errors = []
    start_time = time.perf_counter()
    
    with torch.no_grad():
        for i in range(0, len(frames_tensor), batch_size):
            batch = frames_tensor[i:i + batch_size]
            reconstructed = model(batch)
            errors = ((batch - reconstructed) ** 2).mean(dim=[1, 2, 3])
            reconstruction_errors.extend(errors.cpu().tolist())
    
    inference_time = time.perf_counter() - start_time
    
    # Classify each frame
    anomaly_flags = [err > threshold for err in reconstruction_errors]
    anomaly_count = sum(anomaly_flags)
    anomaly_rate = anomaly_count / len(frames) if frames else 0
    avg_score = sum(reconstruction_errors) / len(reconstruction_errors) if reconstruction_errors else 0
    max_score = max(reconstruction_errors) if reconstruction_errors else 0
    min_score = min(reconstruction_errors) if reconstruction_errors else 0
    
    # Determine verdict
    verdict = "ANOMALOUS" if anomaly_rate > 0.3 else "NORMAL"
    
    result = {
        "video_path": video_path,
        "total_frames": len(frames),
        "anomalous_frames": anomaly_count,
        "normal_frames": len(frames) - anomaly_count,
        "anomaly_rate": round(anomaly_rate, 4),
        "anomaly_percentage": round(anomaly_rate * 100, 2),
        "avg_anomaly_score": round(avg_score, 8),
        "max_anomaly_score": round(max_score, 8),
        "min_anomaly_score": round(min_score, 8),
        "threshold_used": threshold,
        "inference_time_sec": round(inference_time, 3),
        "fps_processed": round(len(frames) / inference_time, 1),
        "verdict": verdict,
    }
    
    # Print results
    print(f"\n  {'='*50}")
    print(f"  RESULTS: {os.path.basename(video_path)}")
    print(f"  {'='*50}")
    print(f"  Total frames analyzed:    {result['total_frames']}")
    print(f"  Anomalous frames:         {result['anomalous_frames']} ({result['anomaly_percentage']}%)")
    print(f"  Normal frames:            {result['normal_frames']}")
    print(f"  Avg anomaly score:        {result['avg_anomaly_score']:.8f}")
    print(f"  Max anomaly score:        {result['max_anomaly_score']:.8f}")
    print(f"  Threshold:                {result['threshold_used']:.6f}")
    print(f"  Inference time:           {result['inference_time_sec']:.3f}s")
    print(f"  Processing speed:         {result['fps_processed']:.1f} FPS")
    print(f"  ┌──────────────────────────────────────────────┐")
    print(f"  │  VERDICT: {result['verdict']:>10}                       │")
    print(f"  └──────────────────────────────────────────────┘")
    
    return result


if __name__ == "__main__":
    print("=" * 60)
    print("ANOMALY DETECTION INFERENCE")
    print("=" * 60)
    
    # Configuration from environment
    model_path = os.getenv("APP_MODEL_PATH", "outputs/trained_model.pth")
    latent_dim = int(os.getenv("APP_LATENT_DIM", "256"))
    batch_size = int(os.getenv("APP_BATCH_SIZE", "32"))
    frame_size = int(os.getenv("APP_FRAME_SIZE", "64"))
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")
    print(f"  Model: {model_path}")
    
    # Load model
    model, threshold = load_model(model_path, device, latent_dim)
    
    # Process demo videos
    demo_videos = [
        os.path.join("demo_videos", "normal_demo.mp4"),
        os.path.join("demo_videos", "anomaly_demo.mp4"),
    ]
    
    all_results = {}
    
    for video_path in demo_videos:
        if not os.path.exists(video_path):
            print(f"\n  SKIPPING: {video_path} (not found)")
            continue
        
        result = process_video(video_path, model, device, threshold, 
                               frame_size=(frame_size, frame_size), batch_size=batch_size)
        if result:
            all_results[os.path.basename(video_path)] = result
    
    # Save results
    results_path = os.path.join("demo_videos", "results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"RESULTS SAVED: {results_path}")
    print(f"{'='*60}")
    
    # Summary table
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"{'Video':<25} {'Frames':<8} {'Anomalies':<12} {'Rate':<10} {'Verdict':<10}")
    print(f"{'-'*65}")
    for name, r in all_results.items():
        print(f"{name:<25} {r['total_frames']:<8} {r['anomalous_frames']:<12} {r['anomaly_percentage']:.1f}%{'':<5} {r['verdict']:<10}")
    print(f"{'='*60}")
