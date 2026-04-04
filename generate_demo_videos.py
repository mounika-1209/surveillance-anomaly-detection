"""
Generate demo videos for anomaly detection testing.

Creates:
1. normal_demo.mp4 - Person walking in a straight path (low motion)
2. anomaly_demo.mp4 - Erratic fast-moving objects (high motion)
"""

import os
import math
import random
import numpy as np
import cv2

# Video parameters
WIDTH, HEIGHT = 640, 480
FPS = 30
DURATION = 10  # seconds
TOTAL_FRAMES = FPS * DURATION
OUTPUT_DIR = "demo_videos"


def draw_text_overlay(frame, text, position=(20, 40)):
    """Draw text with background for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    color = (255, 255, 255)
    bg_color = (0, 0, 0)

    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = position
    cv2.rectangle(frame, (x - 5, y - text_h - 10), (x + text_w + 5, y + baseline + 5), bg_color, -1)
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def generate_normal_video(output_path):
    """
    Generate a NORMAL activity video.
    
    Simulates a person walking in a straight path across the frame.
    Low, consistent motion between frames.
    """
    print(f"  Generating NORMAL video: {output_path}")
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, FPS, (WIDTH, HEIGHT))
    
    # Person properties
    person_w, person_h = 40, 80
    person_x = 0.0
    person_y = HEIGHT // 2 - person_h // 2
    speed_x = (WIDTH + person_w) / TOTAL_FRAMES  # Walk across in exactly 10s
    
    # Background: calm scene (dark gray with some structure)
    bg = np.full((HEIGHT, WIDTH, 3), (40, 45, 50), dtype=np.uint8)
    # Draw floor line
    cv2.line(bg, (0, HEIGHT // 2 + person_h // 2 + 10), (WIDTH, HEIGHT // 2 + person_h // 2 + 10), (60, 65, 70), 2)
    # Draw horizon elements (buildings)
    for bx in range(0, WIDTH, 120):
        bh = random.randint(80, 180)
        cv2.rectangle(bg, (bx, HEIGHT // 2 - bh), (bx + 80, HEIGHT // 2 + person_h // 2 + 10), (50, 55, 60), -1)
        cv2.rectangle(bg, (bx, HEIGHT // 2 - bh), (bx + 80, HEIGHT // 2 + person_h // 2 + 10), (65, 70, 75), 1)
    
    for frame_idx in range(TOTAL_FRAMES):
        frame = bg.copy()
        
        # Draw walking person (green rectangle)
        px = int(person_x)
        py = int(person_y + 3 * math.sin(frame_idx * 0.3))  # Slight bob
        
        # Body
        cv2.rectangle(frame, (px, py), (px + person_w, py + person_h), (0, 200, 0), -1)
        cv2.rectangle(frame, (px, py), (px + person_w, py + person_h), (0, 255, 0), 2)
        # Head
        head_cx = px + person_w // 2
        head_cy = py - 12
        cv2.circle(frame, (head_cx, head_cy), 12, (0, 200, 0), -1)
        cv2.circle(frame, (head_cx, head_cy), 12, (0, 255, 0), 2)
        
        # Legs (simple walking animation)
        leg_offset = int(10 * math.sin(frame_idx * 0.5))
        cv2.line(frame, (px + 12, py + person_h), (px + 12 + leg_offset, py + person_h + 20), (0, 180, 0), 3)
        cv2.line(frame, (px + 28, py + person_h), (px + 28 - leg_offset, py + person_h + 20), (0, 180, 0), 3)
        
        # Move person
        person_x += speed_x
        
        # Text overlay
        draw_text_overlay(frame, "NORMAL ACTIVITY - Person Walking", (20, 40))
        draw_text_overlay(frame, f"Frame: {frame_idx}/{TOTAL_FRAMES}", (20, HEIGHT - 20))
        
        # Timestamp
        seconds = frame_idx / FPS
        draw_text_overlay(frame, f"TIME: {seconds:.1f}s", (WIDTH - 180, 40))
        
        writer.write(frame)
    
    writer.release()
    file_size = os.path.getsize(output_path)
    print(f"    Saved: {output_path} ({file_size / 1024:.1f} KB, {TOTAL_FRAMES} frames)")
    return output_path


def generate_anomaly_video(output_path):
    """
    Generate an ANOMALOUS activity video.
    
    Simulates erratic, fast-moving objects in multiple directions.
    Sudden scene changes every 2 seconds.
    High frame-to-frame pixel difference.
    """
    print(f"  Generating ANOMALY video: {output_path}")
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, FPS, (WIDTH, HEIGHT))
    
    # Multiple erratic objects
    num_objects = 8
    objects = []
    for _ in range(num_objects):
        objects.append({
            "x": random.randint(50, WIDTH - 50),
            "y": random.randint(50, HEIGHT - 50),
            "vx": random.uniform(-15, 15),
            "vy": random.uniform(-15, 15),
            "size": random.randint(20, 60),
            "color": (random.randint(0, 50), random.randint(0, 50), random.randint(150, 255)),  # Red-ish
        })
    
    scene_colors = [
        (20, 20, 30),
        (50, 10, 10),
        (10, 10, 50),
        (40, 40, 10),
        (10, 40, 40),
    ]
    
    for frame_idx in range(TOTAL_FRAMES):
        # Scene change every 2 seconds (60 frames)
        scene_idx = (frame_idx // (FPS * 2)) % len(scene_colors)
        bg_color = scene_colors[scene_idx]
        
        frame = np.full((HEIGHT, WIDTH, 3), bg_color, dtype=np.uint8)
        
        # Add random noise for high frame-to-frame difference
        noise = np.random.randint(0, 30, (HEIGHT, WIDTH, 3), dtype=np.uint8)
        frame = cv2.add(frame, noise)
        
        # Random flashing effect
        if random.random() < 0.1:
            flash = np.random.randint(50, 150, (HEIGHT, WIDTH, 3), dtype=np.uint8)
            frame = cv2.add(frame, flash)
        
        # Draw erratic moving objects
        for obj in objects:
            # Erratic acceleration
            obj["vx"] += random.uniform(-5, 5)
            obj["vy"] += random.uniform(-5, 5)
            
            # Clamp velocity
            obj["vx"] = max(-20, min(20, obj["vx"]))
            obj["vy"] = max(-20, min(20, obj["vy"]))
            
            obj["x"] += obj["vx"]
            obj["y"] += obj["vy"]
            
            # Bounce off walls
            if obj["x"] < 0 or obj["x"] > WIDTH - obj["size"]:
                obj["vx"] *= -1
                obj["x"] = max(0, min(WIDTH - obj["size"], obj["x"]))
            if obj["y"] < 0 or obj["y"] > HEIGHT - obj["size"]:
                obj["vy"] *= -1
                obj["y"] = max(0, min(HEIGHT - obj["size"], obj["y"]))
            
            # Size pulsation (erratic)
            pulse = int(obj["size"] + 10 * math.sin(frame_idx * 0.8))
            
            px, py = int(obj["x"]), int(obj["y"])
            
            # Draw object (red rectangle)
            cv2.rectangle(frame, (px, py), (px + pulse, py + pulse), obj["color"], -1)
            cv2.rectangle(frame, (px, py), (px + pulse, py + pulse), (0, 0, 255), 2)
            
            # Motion trail
            trail_x = int(obj["x"] - obj["vx"] * 3)
            trail_y = int(obj["y"] - obj["vy"] * 3)
            cv2.line(frame, (px + pulse // 2, py + pulse // 2), (trail_x + pulse // 2, trail_y + pulse // 2), (0, 0, 180), 2)
        
        # Random zigzag lines (disturbance)
        if frame_idx % 3 == 0:
            for _ in range(3):
                pts = [(random.randint(0, WIDTH), random.randint(0, HEIGHT)) for _ in range(5)]
                for i in range(len(pts) - 1):
                    cv2.line(frame, pts[i], pts[i + 1], (0, 0, random.randint(200, 255)), 2)
        
        # Text overlay
        draw_text_overlay(frame, "ANOMALOUS ACTIVITY - Erratic Behavior", (20, 40))
        draw_text_overlay(frame, f"Frame: {frame_idx}/{TOTAL_FRAMES}", (20, HEIGHT - 20))
        
        seconds = frame_idx / FPS
        draw_text_overlay(frame, f"TIME: {seconds:.1f}s", (WIDTH - 180, 40))
        
        # Warning indicator
        if frame_idx % 10 < 5:
            cv2.rectangle(frame, (0, 0), (WIDTH - 1, HEIGHT - 1), (0, 0, 255), 4)
        
        writer.write(frame)
    
    writer.release()
    file_size = os.path.getsize(output_path)
    print(f"    Saved: {output_path} ({file_size / 1024:.1f} KB, {TOTAL_FRAMES} frames)")
    return output_path


if __name__ == "__main__":
    print("=" * 60)
    print("DEMO VIDEO GENERATOR")
    print("=" * 60)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    normal_path = os.path.join(OUTPUT_DIR, "normal_demo.mp4")
    anomaly_path = os.path.join(OUTPUT_DIR, "anomaly_demo.mp4")
    
    generate_normal_video(normal_path)
    generate_anomaly_video(anomaly_path)
    
    print("\n" + "=" * 60)
    print("DEMO VIDEOS GENERATED SUCCESSFULLY")
    print("=" * 60)
    
    for path in [normal_path, anomaly_path]:
        size_kb = os.path.getsize(path) / 1024
        print(f"  {path}: {size_kb:.1f} KB")
    
    print("=" * 60)
