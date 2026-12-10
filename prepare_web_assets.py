import os
import cv2
import json
from ultralytics import YOLO
from detector import TrafficLightAnalyzer

def main():
    os.makedirs("web_app", exist_ok=True)
    os.makedirs("web_app/images", exist_ok=True)

    orig_path = "videos/Ориг_1.jpeg"
    if not os.path.exists(orig_path):
        orig_path = "videos/ориг_1.jpeg"

    video_path = "videos/Видео_1.mp4"
    if not os.path.exists(video_path):
        video_path = "videos/видео_1.mp4"

    model = YOLO("best_segment.pt")
    analyzer = TrafficLightAnalyzer()

    # Load original image
    orig_img = cv2.imread(orig_path)
    orig_results = model(orig_img, verbose=False)[0]
    
    orig_lights = []
    annotated_orig = orig_img.copy()
    if orig_results.boxes is not None and len(orig_results.boxes) > 0:
        boxes = orig_results.boxes.xyxy.cpu().numpy()
        classes = orig_results.boxes.cls.cpu().numpy() if orig_results.boxes.cls is not None else []
        confs = orig_results.boxes.conf.cpu().numpy() if orig_results.boxes.conf is not None else []

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box[:4])
            cls_id = int(classes[i]) if i < len(classes) else 0
            conf = float(confs[i]) if i < len(confs) else 0.0
            class_name = model.names.get(cls_id, str(cls_id))
            fh, fw = orig_img.shape[:2]
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(fw, x2), min(fh, y2)
            crop = orig_img[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else np.array([])
            state = analyzer.classify_state(crop)
            
            orig_lights.append({
                "id": i + 1,
                "class_name": class_name,
                "state": state,
                "conf": conf,
                "bbox": [x1, y1, x2, y2],
                "width": x2 - x1,
                "height": y2 - y1,
                "norm_center": ((x1 + x2) / 2 / fw, (y1 + y2) / 2 / fh)
            })

            cv2.rectangle(annotated_orig, (cx1, cy1), (cx2, cy2), (0, 0, 255), 3)
            cv2.putText(annotated_orig, f"{class_name}: {state} ({conf:.2f})", (cx1, max(30, cy1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imwrite("web_app/images/orig_annotated.jpg", annotated_orig)

    # Load video frame 0
    cap = cv2.VideoCapture(video_path)
    ret, video_frame = cap.read()
    cap.release()

    video_results = model(video_frame, verbose=False)[0]
    video_lights = []
    annotated_video = video_frame.copy()
    if video_results.boxes is not None and len(video_results.boxes) > 0:
        boxes = video_results.boxes.xyxy.cpu().numpy()
        classes = video_results.boxes.cls.cpu().numpy() if video_results.boxes.cls is not None else []
        confs = video_results.boxes.conf.cpu().numpy() if video_results.boxes.conf is not None else []

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box[:4])
            cls_id = int(classes[i]) if i < len(classes) else 0
            conf = float(confs[i]) if i < len(confs) else 0.0
            class_name = model.names.get(cls_id, str(cls_id))
            fh, fw = video_frame.shape[:2]
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(fw, x2), min(fh, y2)
            crop = video_frame[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else np.array([])
            state = analyzer.classify_state(crop)
            
            video_lights.append({
                "id": i + 1,
                "class_name": class_name,
                "state": state,
                "conf": conf,
                "bbox": [x1, y1, x2, y2],
                "width": x2 - x1,
                "height": y2 - y1,
                "norm_center": ((x1 + x2) / 2 / fw, (y1 + y2) / 2 / fh)
            })

            cv2.rectangle(annotated_video, (cx1, cy1), (cx2, cy2), (0, 255, 0), 2)
            cv2.putText(annotated_video, f"{class_name}: {state} ({conf:.2f})", (cx1, max(20, cy1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imwrite("web_app/images/video_annotated.jpg", annotated_video)

    # Save comparison data to json
    comparison_data = {
        "original": orig_lights,
        "video": video_lights
    }
    with open("web_app/comparison_data.json", "w", encoding="utf-8") as f:
        json.dump(comparison_data, f, indent=4, ensure_ascii=False)

    print("Web assets prepared successfully!")

if __name__ == "__main__":
    main()
