import os
import cv2
import numpy as np
from ultralytics import YOLO
from detector import TrafficLightAnalyzer

def main():
    image_path = "videos/Ориг_1.jpeg"
    if not os.path.exists(image_path):
        # try lowercase or other variant
        image_path = "videos/ориг_1.jpeg"
    if not os.path.exists(image_path):
        # search in videos/
        files = os.listdir("videos")
        for f in files:
            if "ориг_1" in f.lower():
                image_path = os.path.join("videos", f)
                break

    print(f"Loading image from: {image_path}")
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not load image from {image_path}")
        return

    model_path = "best_segment.pt"
    print(f"Loading YOLO model from: {model_path}")
    model = YOLO(model_path)
    analyzer = TrafficLightAnalyzer()

    results = model(frame, verbose=False)[0]
    traffic_states = []

    if results.boxes is not None and len(results.boxes) > 0:
        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy() if results.boxes.cls is not None else []
        confs = results.boxes.conf.cpu().numpy() if results.boxes.conf is not None else []

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box[:4])
            cls_id = int(classes[i]) if i < len(classes) else 0
            conf = float(confs[i]) if i < len(confs) else 0.0
            class_name = model.names.get(cls_id, str(cls_id))

            fh, fw = frame.shape[:2]
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(fw, x2), min(fh, y2)
            crop = frame[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else np.array([])

            state = analyzer.classify_state(crop)
            traffic_states.append((class_name, state, conf, (cx1, cy1, cx2, cy2)))

            color = (0, 255, 0) if state in ("RED", "YELLOW", "GREEN") else (0, 0, 255)
            if state == "CONFLICT":
                color = (0, 165, 255)

            cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), color, 3)
            label = f"{class_name}: {state} ({conf:.2f})"
            cv2.putText(frame, label, (cx1, max(30, cy1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if results.masks is not None:
        try:
            annotated_frame = results.plot(boxes=False)
            frame = cv2.addWeighted(frame, 0.7, annotated_frame, 0.3, 0)
        except Exception:
            pass

    output_filename = "output_detected_orig_1.jpeg"
    cv2.imwrite(output_filename, frame)
    print(f"Saved annotated image to {output_filename}")

    print(f"\nDetected traffic lights ({len(traffic_states)}):")
    for idx, (cname, state, conf, bbox) in enumerate(traffic_states, 1):
        print(f"  {idx}. Class: {cname}, State: {state}, Conf: {conf:.2f}, BBox: {bbox}")

if __name__ == "__main__":
    main()
