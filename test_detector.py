import pytest
import numpy as np
import cv2
import os
import json
from detector import TrafficLightAnalyzer, VideoTrafficMonitor
from generate_synthetic_video import generate_synthetic_video


def test_classifier_states():
    analyzer = TrafficLightAnalyzer()

    # 1. Red synthetic crop
    red_crop = np.zeros((150, 80, 3), dtype=np.uint8) + 50 # dark housing background
    # Draw red circle at top
    cv2.circle(red_crop, (40, 25), 20, (0, 0, 255), -1) # BGR red
    assert analyzer.classify_state(red_crop) == "RED"

    # 2. Green synthetic crop
    green_crop = np.zeros((150, 80, 3), dtype=np.uint8) + 50
    cv2.circle(green_crop, (40, 125), 20, (0, 255, 0), -1) # BGR green
    assert analyzer.classify_state(green_crop) == "GREEN"

    # 3. Completely black / OFF synthetic crop
    off_crop = np.zeros((150, 80, 3), dtype=np.uint8) + 10
    assert analyzer.classify_state(off_crop) == "OFF"

    # 4. Conflict synthetic crop (both Red and Green active)
    conflict_crop = np.zeros((150, 80, 3), dtype=np.uint8) + 50
    cv2.circle(conflict_crop, (40, 25), 20, (0, 0, 255), -1) # Red
    cv2.circle(conflict_crop, (40, 125), 20, (0, 255, 0), -1) # Green
    assert analyzer.classify_state(conflict_crop) == "CONFLICT"


def test_accumulation_logic(tmp_path):
    # Generate synthetic video and ground truth json
    video_path = str(tmp_path / "test_synth.mp4")
    json_path = str(tmp_path / "test_gt.json")
    
    # Custom video generation for accumulation testing
    # Let's test track ID 10 with OFF state for 10 frames (should NOT be BROKEN)
    # and track ID 20 with OFF state for 50 frames (SHOULD be BROKEN with off_threshold_frames=45)
    width, height = 640, 480
    fps = 30
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

    gt_data = {}
    total_frames = 60

    box_short_off = [100, 100, 180, 260] # ID 10
    box_long_off = [300, 100, 380, 260]  # ID 20

    for f_idx in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8) + 50

        # ID 10: OFF for first 10 frames, then GREEN
        if f_idx < 10:
            # OFF crop (black)
            pass
        else:
            cv2.circle(frame, (140, 220), 20, (0, 255, 0), -1)

        # ID 20: OFF for 50 frames (> 45 threshold)
        if f_idx < 50:
            # OFF crop
            pass
        else:
            cv2.circle(frame, (340, 220), 20, (0, 255, 0), -1)

        gt_data[str(f_idx)] = [
            [10, box_short_off[0], box_short_off[1], box_short_off[2], box_short_off[3]],
            [20, box_long_off[0], box_long_off[1], box_long_off[2], box_long_off[3]]
        ]
        out.write(frame)

    out.release()

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(gt_data, f)

    # Convert gt keys to int for VideoTrafficMonitor
    with open(json_path, "r", encoding="utf-8") as f:
        raw_gt = json.load(f)
    gt_parsed = {int(k): v for k, v in raw_gt.items()}

    output_result_video = str(tmp_path / "output_res.mp4")
    monitor = VideoTrafficMonitor(model_path="yolo11n.pt", off_threshold_frames=45)
    reports = monitor.process_video(video_path, output_result_video, ground_truth_bboxes=gt_parsed)

    # Verify results
    # ID 10 should NOT be in reports (off for 10 frames < 45)
    # ID 20 SHOULD be in reports (off for 50 frames > 45)
    report_ids = [r["track_id"] for r in reports]

    assert 10 not in report_ids, "Traffic light 10 with short OFF duration should not be flagged as broken."
    assert 20 in report_ids, "Traffic light 20 with long OFF duration (> 45 frames) must be flagged as broken."
    
    broken_report = next(r for r in reports if r["track_id"] == 20)
    assert "OFF" in broken_report["reason"]
