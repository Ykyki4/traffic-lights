import cv2
import numpy as np
import json
import os


def generate_synthetic_video(output_video_path: str = "synthetic_test.avi", output_json_path: str = "ground_truth.json") -> None:
    """
    Generates synthetic_test.mp4 (1280x720, 30 FPS, 10 seconds = 300 frames) with a road scene
    and three traffic lights:
      - Traffic Light 1 (left): normal cycle (red -> yellow -> green).
      - Traffic Light 2 (center): broken - completely OFF throughout the video.
      - Traffic Light 3 (right): broken - CONFLICT (simultaneous red and green) or flickering.
    Saves ground truth bounding boxes and track IDs per frame in ground_truth.json.
    """
    width, height = 1280, 720
    fps = 30
    duration_sec = 10
    total_frames = fps * duration_sec

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    ground_truth: Dict[str, List[List[int]]] = {}

    # Bounding boxes for the 3 traffic lights [track_id, x1, y1, x2, y2]
    # TL 1 (Left): id 1
    # TL 2 (Center): id 2
    # TL 3 (Right): id 3
    box1 = [200, 200, 280, 380]
    box2 = [580, 200, 660, 380]
    box3 = [960, 200, 1040, 380]

    for frame_idx in range(total_frames):
        # Create road background (gray road with white lane lines, blue sky)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = (200, 180, 140)  # Sandy/sky background top
        
        # Road pavement
        cv2.rectangle(frame, (320, 0), (960, height), (60, 60, 60), -1)
        # Lane markings
        cv2.line(frame, (640, 0), (640, height), (255, 255, 255), 6)

        # Draw Traffic Light 1 Housing (Normal cycle)
        # Cycle: 0-99 frames RED, 100-149 YELLOW, 150-299 GREEN
        cv2.rectangle(frame, (box1[0], box1[1]), (box1[2], box1[3]), (50, 50, 50), -1)
        cv2.rectangle(frame, (box1[0], box1[1]), (box1[2], box1[3]), (200, 200, 200), 2)
        
        # 3 circular sections inside TL 1
        cx_tl1 = (box1[0] + box1[2]) // 2
        cy_step1 = (box1[3] - box1[1]) // 3
        r1_center = (cx_tl1, box1[1] + cy_step1 // 2)
        r2_center = (cx_tl1, box1[1] + int(1.5 * cy_step1))
        r3_center = (cx_tl1, box1[1] + int(2.5 * cy_step1))

        # Draw Traffic Light 1 Housing (Normal cycle: red -> yellow -> green -> red)
        cycle_pos = frame_idx % 300
        if cycle_pos < 100:
            # Red active
            cv2.circle(frame, r1_center, 20, (0, 0, 255), -1)
            cv2.circle(frame, r2_center, 20, (40, 40, 40), -1)
            cv2.circle(frame, r3_center, 20, (40, 40, 40), -1)
        elif cycle_pos < 150:
            # Yellow active
            cv2.circle(frame, r1_center, 20, (40, 40, 40), -1)
            cv2.circle(frame, r2_center, 20, (0, 255, 255), -1)
            cv2.circle(frame, r3_center, 20, (40, 40, 40), -1)
        else:
            # Green active
            cv2.circle(frame, r1_center, 20, (40, 40, 40), -1)
            cv2.circle(frame, r2_center, 20, (40, 40, 40), -1)
            cv2.circle(frame, r3_center, 20, (0, 255, 0), -1)


        # Draw Traffic Light 2 Housing (OFF broken - completely dark)
        cv2.rectangle(frame, (box2[0], box2[1]), (box2[2], box2[3]), (50, 50, 50), -1)
        cv2.rectangle(frame, (box2[0], box2[1]), (box2[2], box2[3]), (200, 200, 200), 2)
        cx_tl2 = (box2[0] + box2[2]) // 2
        cy_step2 = (box2[3] - box2[1]) // 3
        cv2.circle(frame, (cx_tl2, box2[1] + cy_step2 // 2), 20, (20, 20, 20), -1)
        cv2.circle(frame, (cx_tl2, box2[1] + int(1.5 * cy_step2)), 20, (20, 20, 20), -1)
        cv2.circle(frame, (cx_tl2, box2[1] + int(2.5 * cy_step2)), 20, (20, 20, 20), -1)


        # Draw Traffic Light 3 Housing (CONFLICT broken - Red and Green simultaneously lit throughout)
        cv2.rectangle(frame, (box3[0], box3[1]), (box3[2], box3[3]), (50, 50, 50), -1)
        cv2.rectangle(frame, (box3[0], box3[1]), (box3[2], box3[3]), (200, 200, 200), 2)
        cx_tl3 = (box3[0] + box3[2]) // 2
        cy_step3 = (box3[3] - box3[1]) // 3
        r3_1 = (cx_tl3, box3[1] + cy_step3 // 2)
        r3_2 = (cx_tl3, box3[1] + int(1.5 * cy_step3))
        r3_3 = (cx_tl3, box3[1] + int(2.5 * cy_step3))
        # Conflict: Red and Green both active
        cv2.circle(frame, r3_1, 20, (0, 0, 255), -1)
        cv2.circle(frame, r3_2, 20, (40, 40, 40), -1)
        cv2.circle(frame, r3_3, 20, (0, 255, 0), -1)

        # Store frame ground truth bboxes: [track_id, x1, y1, x2, y2]
        ground_truth[str(frame_idx)] = [
            [1, box1[0], box1[1], box1[2], box1[3]],
            [2, box2[0], box2[1], box2[2], box2[3]],
            [3, box3[0], box3[1], box3[2], box3[3]]
        ]

        out.write(frame)

    out.release()

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(ground_truth, f, indent=4)

    print(f"Synthetic video generated successfully: {output_video_path}")
    print(f"Ground truth saved to: {output_json_path}")


if __name__ == "__main__":
    generate_synthetic_video()
