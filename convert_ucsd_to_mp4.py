"""
Convert UCSD Ped2 .tif image sequences into .mp4 videos.

Scans all Train and Test folders, reads .tif images in order,
and writes each sequence as an MP4 video into demo_videos/ucsd/.

Usage:
    python convert_ucsd_to_mp4.py
"""

import os
import glob
import cv2
import numpy as np

# === CONFIGURATION ===
UCSD_ROOT = r"d:\PROjects all\A-detection\dataset\UCSD_Anomaly_Dataset\UCSDped2"
OUTPUT_DIR = os.path.join("demo_videos", "ucsd")
FPS = 10  # UCSD Ped2 was recorded at ~10 FPS


def convert_sequence_to_mp4(image_folder, output_path, fps=10):
    """Convert a folder of .tif images into an MP4 video."""
    
    # Get all .tif files sorted numerically
    tif_files = sorted(glob.glob(os.path.join(image_folder, "*.tif")))
    
    if not tif_files:
        print(f"  SKIP: No .tif files in {image_folder}")
        return False
    
    # Read first frame to get dimensions
    first_frame = cv2.imread(tif_files[0])
    if first_frame is None:
        print(f"  SKIP: Cannot read {tif_files[0]}")
        return False
    
    height, width = first_frame.shape[:2]
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    for tif_path in tif_files:
        frame = cv2.imread(tif_path)
        if frame is not None:
            writer.write(frame)
            frame_count += 1
    
    writer.release()
    
    file_size_kb = os.path.getsize(output_path) / 1024
    print(f"  OK: {os.path.basename(output_path):30s} | {frame_count:4d} frames | {width}x{height} | {file_size_kb:.0f} KB")
    return True


def main():
    print("=" * 70)
    print("UCSD Ped2 → MP4 Converter")
    print("=" * 70)
    print(f"Source: {UCSD_ROOT}")
    print(f"Output: {OUTPUT_DIR}")
    print()
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    converted = 0
    failed = 0
    
    # Convert Train sequences
    train_dir = os.path.join(UCSD_ROOT, "Train")
    if os.path.isdir(train_dir):
        print("--- TRAIN (Normal pedestrian footage) ---")
        folders = sorted([f for f in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, f))])
        for folder in folders:
            input_path = os.path.join(train_dir, folder)
            output_path = os.path.join(OUTPUT_DIR, f"{folder}_normal.mp4")
            if convert_sequence_to_mp4(input_path, output_path, FPS):
                converted += 1
            else:
                failed += 1
    
    print()
    
    # Convert Test sequences (skip _gt ground truth folders)
    test_dir = os.path.join(UCSD_ROOT, "Test")
    if os.path.isdir(test_dir):
        print("--- TEST (Contains anomalies: bikers, skaters, carts, etc.) ---")
        folders = sorted([f for f in os.listdir(test_dir) 
                         if os.path.isdir(os.path.join(test_dir, f)) and "_gt" not in f])
        for folder in folders:
            input_path = os.path.join(test_dir, folder)
            output_path = os.path.join(OUTPUT_DIR, f"{folder}_anomaly.mp4")
            if convert_sequence_to_mp4(input_path, output_path, FPS):
                converted += 1
            else:
                failed += 1
    
    print()
    print("=" * 70)
    print(f"DONE: {converted} videos created, {failed} failed")
    print(f"Videos saved to: {os.path.abspath(OUTPUT_DIR)}")
    print()
    print("Recommended test files:")
    print(f"  NORMAL  → {OUTPUT_DIR}\\Train001_normal.mp4")
    print(f"  ANOMALY → {OUTPUT_DIR}\\Test001_anomaly.mp4")
    print()
    print("Upload these to the dashboard at http://localhost:8501")
    print("=" * 70)


if __name__ == "__main__":
    main()
