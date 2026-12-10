import os
import cv2
import numpy as np
from ultralytics import YOLO
from detector import TrafficLightAnalyzer

def get_traffic_lights(image, model, analyzer):
    results = model(image, verbose=False)[0]
    lights = []
    if results.boxes is not None and len(results.boxes) > 0:
        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy() if results.boxes.cls is not None else []
        confs = results.boxes.conf.cpu().numpy() if results.boxes.conf is not None else []

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box[:4])
            cls_id = int(classes[i]) if i < len(classes) else 0
            conf = float(confs[i]) if i < len(confs) else 0.0
            class_name = model.names.get(cls_id, str(cls_id))

            fh, fw = image.shape[:2]
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(fw, x2), min(fh, y2)
            crop = image[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else np.array([])
            state = analyzer.classify_state(crop)

            width = x2 - x1
            height = y2 - y1
            area = width * height
            center = ((x1 + x2) / 2, (y1 + y2) / 2)

            lights.append({
                "class_name": class_name,
                "state": state,
                "conf": conf,
                "bbox": [x1, y1, x2, y2],
                "width": width,
                "height": height,
                "area": area,
                "center": center
            })
    return lights

def main():
    orig_path = "videos/Ориг_1.jpeg"
    if not os.path.exists(orig_path):
        orig_path = "videos/ориг_1.jpeg"

    video_path = "videos/Видео_1.mp4"
    if not os.path.exists(video_path):
        video_path = "videos/видео_1.mp4"

    print(f"Original image: {orig_path}")
    print(f"Video file: {video_path}")

    model = YOLO("best_segment.pt")
    analyzer = TrafficLightAnalyzer()

    orig_img = cv2.imread(orig_path)
    if orig_img is None:
        print(f"Error loading {orig_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video info: total frames={total_frames}, fps={fps}")

    orig_lights = get_traffic_lights(orig_img, model, analyzer)
    print(f"\nFound {len(orig_lights)} traffic lights in original image.")
    for i, l in enumerate(orig_lights, 1):
        print(f"  {i}. Type: {l['class_name']}, State: {l['state']}, BBox: {l['bbox']}, Size: {l['width']}x{l['height']}")

    # Let's inspect video frames. Since video might have multiple frames, let's check frame 0 (or find best matching frame if resolutions differ or same frame)
    ret, video_frame = cap.read()
    cap.release()

    if not ret:
        print("Could not read first frame from video.")
        return

    print(f"\nOriginal image shape: {orig_img.shape}")
    print(f"Video frame shape: {video_frame.shape}")

    video_lights = get_traffic_lights(video_frame, model, analyzer)
    print(f"\nFound {len(video_lights)} traffic lights in video frame 0.")
    for i, l in enumerate(video_lights, 1):
        print(f"  {i}. Type: {l['class_name']}, State: {l['state']}, BBox: {l['bbox']}, Size: {l['width']}x{l['height']}")

    # Compare lights (e.g. matching by closest center or IoU)
    print("\n--- Comparison Results ---")
    if not orig_lights and not video_lights:
        print("No traffic lights found in either original image or video frame.")
        return

    # Let's match each original light to the closest video light by center distance
    changes = []
    for o_idx, o_light in enumerate(orig_lights, 1):
        best_match = None
        min_dist = float('inf')
        for v_light in video_lights:
            dist = np.hypot(o_light['center'][0] - v_light['center'][0], o_light['center'][1] - v_light['center'][1])
            if dist < min_dist:
                min_dist = dist
                best_match = v_light

        # Threshold for center distance (e.g., 100 pixels)
        if best_match and min_dist < 200:
            # Check type (class_name)
            type_changed = (o_light['class_name'] != best_match['class_name'])
            # Check size change (> 20% area difference)
            area_diff_ratio = abs(o_light['area'] - best_match['area']) / max(1, o_light['area'])
            size_changed = area_diff_ratio > 0.20
            # Check position change (center distance > 15 pixels)
            pos_changed = min_dist > 15

            status_notes = []
            if type_changed:
                status_notes.append(f"TYPE CHANGED: {o_light['class_name']} -> {best_match['class_name']}")
            if size_changed:
                status_notes.append(f"SIZE CHANGED: {o_light['width']}x{o_light['height']} ({o_light['area']}px) -> {best_match['width']}x{best_match['height']} ({best_match['area']}px, diff {area_diff_ratio*100:.1f}%)")
            if pos_changed:
                status_notes.append(f"POSITION CHANGED: center dist {min_dist:.1f}px")

            if status_notes:
                print(f"Light #{o_idx} ({o_light['class_name']} at {o_light['bbox']}): CHANGES DETECTED:")
                for note in status_notes:
                    print(f"    - {note}")
            else:
                print(f"Light #{o_idx} ({o_light['class_name']} at {o_light['bbox']}): No significant changes (Position, Size, Type match).")
        else:
            print(f"Light #{o_idx} ({o_light['class_name']} at {o_light['bbox']}): REMOVED OR NOT FOUND IN VIDEO FRAME (min_dist={min_dist:.1f})")

    # Check for new lights in video
    for v_idx, v_light in enumerate(video_lights, 1):
        matched = False
        for o_light in orig_lights:
            dist = np.hypot(o_light['center'][0] - v_light['center'][0], o_light['center'][1] - v_light['center'][1])
            if dist < 200:
                matched = True
                break
        if not matched:
            print(f"New traffic light in video frame: Type: {v_light['class_name']}, BBox: {v_light['bbox']}, Size: {v_light['width']}x{v_light['height']}")

if __name__ == "__main__":
    main()
