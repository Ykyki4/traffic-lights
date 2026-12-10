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
                "center": center,
                # Normalized coordinates (0 to 1)
                "norm_bbox": [x1 / fw, y1 / fh, x2 / fw, y2 / fh],
                "norm_center": (center[0] / fw, center[1] / fh)
            })
    return lights

def main():
    orig_path = "videos/Ориг_1.jpeg"
    if not os.path.exists(orig_path):
        orig_path = "videos/ориг_1.jpeg"

    video_path = "videos/Видео_1.mp4"
    if not os.path.exists(video_path):
        video_path = "videos/видео_1.mp4"

    model = YOLO("best_segment.pt")
    analyzer = TrafficLightAnalyzer()

    orig_img = cv2.imread(orig_path)
    orig_lights = get_traffic_lights(orig_img, model, analyzer)

    cap = cv2.VideoCapture(video_path)
    ret, video_frame = cap.read()
    cap.release()

    video_lights = get_traffic_lights(video_frame, model, analyzer)

    print(f"Original Image ({orig_img.shape[1]}x{orig_img.shape[0]}): {len(orig_lights)} traffic lights found.")
    for i, l in enumerate(orig_lights, 1):
        print(f"  {i}. Type: {l['class_name']}, State: {l['state']}, Norm Center: ({l['norm_center'][0]:.3f}, {l['norm_center'][1]:.3f}), Size: {l['width']}x{l['height']}")

    print(f"\nVideo Frame ({video_frame.shape[1]}x{video_frame.shape[0]}): {len(video_lights)} traffic lights found.")
    for i, l in enumerate(video_lights, 1):
        print(f"  {i}. Type: {l['class_name']}, State: {l['state']}, Norm Center: ({l['norm_center'][0]:.3f}, {l['norm_center'][1]:.3f}), Size: {l['width']}x{l['height']}")

    print("\n--- Comparing Original Image vs Video Frame 0 (using Normalized Coordinates & Metrics) ---")
    
    for o_idx, o_light in enumerate(orig_lights, 1):
        best_match = None
        min_norm_dist = float('inf')
        for v_light in video_lights:
            dist = np.hypot(o_light['norm_center'][0] - v_light['norm_center'][0], 
                            o_light['norm_center'][1] - v_light['norm_center'][1])
            if dist < min_norm_dist:
                min_norm_dist = dist
                best_match = v_light

        # If normalized distance is within threshold (e.g. 0.15)
        if best_match and min_norm_dist < 0.15:
            type_changed = (o_light['class_name'] != best_match['class_name'])
            
            # Compare normalized size (area ratio)
            o_norm_area = (o_light['width'] / orig_img.shape[1]) * (o_light['height'] / orig_img.shape[0])
            v_norm_area = (best_match['width'] / video_frame.shape[1]) * (best_match['height'] / video_frame.shape[0])
            area_diff_ratio = abs(o_norm_area - v_norm_area) / max(1e-6, o_norm_area)
            size_changed = area_diff_ratio > 0.25

            # Position change (normalized distance > 0.008)
            pos_changed = min_norm_dist > 0.008

            notes = []
            if type_changed:
                notes.append(f"ТИП ИЗМЕНЕН: {o_light['class_name']} -> {best_match['class_name']}")
            if size_changed:
                notes.append(f"РАЗМЕР ИЗМЕНЕН: относительная площадь изменилась на {area_diff_ratio*100:.1f}%")
            if pos_changed:
                notes.append(f"ПОЛОЖЕНИЕ СМЕСТИЛОСЬ: нормированное расстояние {min_norm_dist:.3f}")

            if notes:
                print(f"\nСветофор #{o_idx} ({o_light['class_name']}): ОБНАРУЖЕНЫ ИЗМЕНЕНИЯ:")
                for n in notes:
                    print(f"  - {n}")
            else:
                print(f"\nСветофор #{o_idx} ({o_light['class_name']}): Изменений не обнаружено (положение, размер и тип совпадают в пределах погрешности).")
        else:
            print(f"\nСветофор #{o_idx} ({o_light['class_name']}): НЕ НАЙДЕН в кадре видео (мин. расстояние нормирования = {min_norm_dist:.3f}). Возможно, светофор отсутствует в данном кадре видео.")

if __name__ == "__main__":
    main()
