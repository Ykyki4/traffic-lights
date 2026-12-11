import os
import cv2
import json
import base64
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from ultralytics import YOLO
from detector import TrafficLightAnalyzer

app = FastAPI(title="Traffic Light Analysis & Comparison API")

# Mount static files
app.mount("/videos", StaticFiles(directory="videos"), name="videos")
app.mount("/static", StaticFiles(directory="web_app"), name="static")

model = YOLO("best_segment.pt")
analyzer = TrafficLightAnalyzer()

PAIRS_CONFIG = {
    "1": {
        "id": "1",
        "title": "Пара 1 (Ориг_1 / Видео_1)",
        "orig_image": "videos/Ориг_1_2.jpeg" if os.path.exists("videos/Ориг_1_2.jpeg") else ("videos/Ориг_1.jpeg" if os.path.exists("videos/Ориг_1.jpeg") else "videos/ориг_1.jpeg"),
        "video": "videos/Видео_1.mp4" if os.path.exists("videos/Видео_1.mp4") else "videos/видео_1.mp4"
    },
    "9": {
        "id": "9",
        "title": "Пара 9 (Ориг_9 / Видео_9)",
        "orig_image": "videos/Ориг_9.png" if os.path.exists("videos/Ориг_9.png") else "videos/ориг_9.png",
        "video": "videos/Видео_9.mp4" if os.path.exists("videos/Видео_9.mp4") else "videos/видео_9.mp4"
    }
}

def check_camera_shift_and_align(ref_img: np.ndarray, curr_img: np.ndarray, max_allowed_shift_pixels: float = 15.0):
    """
    Проверяет, сместилась ли камера между эталонным фото и текущим кадром с помощью ORB + RANSAC.
    Порог max_allowed_shift_pixels установлен на 15 пикселей во избежание ложных срабатываний при шуме и сжатии.
    """
    print(max_allowed_shift_pixels)
    if ref_img.shape[:2] != curr_img.shape[:2]:
        ref_img = cv2.resize(ref_img, (curr_img.shape[1], curr_img.shape[0]))

    if len(ref_img.shape) == 3:
        gray_ref = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    else:
        gray_ref = ref_img
        
    if len(curr_img.shape) == 3:
        gray_curr = cv2.cvtColor(curr_img, cv2.COLOR_BGR2GRAY)
    else:
        gray_curr = curr_img

    orb = cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=8)
    kp_ref, des_ref = orb.detectAndCompute(gray_ref, None)
    kp_curr, des_curr = orb.detectAndCompute(gray_curr, None)
    
    if des_ref is None or des_curr is None or len(kp_ref) < 5 or len(kp_curr) < 5:
        return False, 0.0, curr_img

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des_ref, des_curr, k=2)

    good_matches = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.8 * n.distance:
                good_matches.append(m)

    if len(good_matches) < 6:
        return False, 0.0, curr_img

    src_pts = np.float32([kp_ref[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_curr[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    M, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
    if M is None:
        return False, 0.0, curr_img

    if mask is not None:
        inlier_dst = dst_pts[mask.ravel() == 1]
        inlier_src = src_pts[mask.ravel() == 1]
        mean_shift = float(np.mean(np.linalg.norm(inlier_dst - inlier_src, axis=2))) if len(inlier_dst) > 0 else 0.0
    else:
        mean_shift = 0.0

    # Проверяем также смещение центра кадра для надежности
    h, w = gray_curr.shape[:2]
    center_pt = np.float32([[[w / 2, h / 2]]])
    transformed_center = cv2.perspectiveTransform(center_pt, M)
    center_shift = float(np.linalg.norm(center_pt - transformed_center))

    effective_shift = max(mean_shift, center_shift)
    shifted = effective_shift > max_allowed_shift_pixels

    aligned_curr = cv2.warpPerspective(curr_img, M, (w, h))
    return shifted, effective_shift, aligned_curr

class AnalyzeRequest(BaseModel):
    pair_id: str
    frame_image: str  # base64 encoded data url

class UploadCompareRequest(BaseModel):
    orig_image: str  # base64 encoded data url
    curr_image: str  # base64 encoded data url


def analyze_image_frame(img: np.ndarray):
    # Уменьшаем порог уверенности (conf) до 0.15 и порог IoU (iou) до 0.45,
    # чтобы модель увереннее находила мелкие, частично скрытые или удаленные светофоры
    results = model(img, conf=0.15, iou=0.45, verbose=False)[0]
    lights = []
    annotated = img.copy()

    masks = results.masks.xy if (results.masks is not None and hasattr(results.masks, "xy")) else None

    if results.boxes is not None and len(results.boxes) > 0:
        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy() if results.boxes.cls is not None else []
        confs = results.boxes.conf.cpu().numpy() if results.boxes.conf is not None else []

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box[:4])
            cls_id = int(classes[i]) if i < len(classes) else 0
            conf = float(confs[i]) if i < len(confs) else 0.0
            class_name = model.names.get(cls_id, str(cls_id))

            fh, fw = img.shape[:2]
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(fw, x2), min(fh, y2)
            crop = img[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else np.array([])
            state = analyzer.classify_state(crop)

            width = x2 - x1
            height = y2 - y1
            center = ((x1 + x2) / 2, (y1 + y2) / 2)

            # Extract segmentation mask features if available
            polygon = []
            mask_area = 0.0
            aspect_ratio = float(width) / max(1.0, float(height))
            orientation_angle = 0.0

            if masks is not None and i < len(masks):
                poly = masks[i]
                if len(poly) > 0:
                    polygon = poly.tolist()
                    # Calculate exact contour area and properties using OpenCV
                    pts = np.array(poly, dtype=np.int32)
                    mask_area = float(cv2.contourArea(pts))
                    
                    if len(pts) >= 5:
                        ellipse = cv2.fitEllipse(pts)
                        orientation_angle = float(ellipse[2]) # angle of rotation
            
            if mask_area <= 0:
                mask_area = float(width * height) # fallback to bbox area

            # Assign a stable identifier based on approximate spatial location or index
            # E.g. "Светофор №1", "Светофор №2" etc.
            light_id = i + 1

            lights.append({
                "id": light_id,
                "class_name": class_name,
                "state": state,
                "conf": conf,
                "bbox": [x1, y1, x2, y2],
                "polygon": polygon,
                "width": width,
                "height": height,
                "aspect_ratio": aspect_ratio,
                "mask_area": mask_area,
                "orientation_angle": orientation_angle,
                "norm_center": (center[0] / fw, center[1] / fh),
                "norm_area": mask_area / float(fw * fh)
            })

            color = (0, 255, 0) if state in ("RED", "YELLOW", "GREEN") else (0, 0, 255)
            if state == "CONFLICT":
                color = (0, 165, 255)

            # Draw segmentation polygon mask if available, otherwise fallback to bounding box
            if polygon and len(polygon) > 0:
                pts = np.array(polygon, dtype=np.int32)
                cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)
                # Semi-transparent fill for mask
                overlay = annotated.copy()
                cv2.fillPoly(overlay, [pts], color)
                cv2.addWeighted(overlay, 0.25, annotated, 0.75, 0, annotated)
            else:
                cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), color, 2)

            cv2.putText(annotated, f"#{light_id} {class_name}", (cx1, max(20, cy1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return lights, annotated

@app.post("/api/upload_compare")
def upload_compare(req: UploadCompareRequest):
    # Decode original image
    try:
        header, encoded = req.orig_image.split(",", 1)
        data = base64.b64decode(encoded)
        np_arr = np.frombuffer(data, np.uint8)
        orig_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid original image data: {str(e)}")

    if orig_img is None:
        raise HTTPException(status_code=400, detail="Could not decode original image")

    # Decode current image
    try:
        header, encoded = req.curr_image.split(",", 1)
        data = base64.b64decode(encoded)
        np_arr = np.frombuffer(data, np.uint8)
        curr_frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid current image data: {str(e)}")

    if curr_frame is None:
        raise HTTPException(status_code=400, detail="Could not decode current image")

    # Check camera shift and align current frame if needed
    camera_shifted, shift_mag, aligned_curr_frame = check_camera_shift_and_align(orig_img, curr_frame, max_allowed_shift_pixels=15.0)

    # Analyze both
    orig_lights, orig_annotated = analyze_image_frame(orig_img)
    curr_lights, curr_annotated = analyze_image_frame(aligned_curr_frame)

    # Save annotated images temporarily for serving
    os.makedirs("web_app/output", exist_ok=True)
    cv2.imwrite("web_app/output/orig_annotated.jpg", orig_annotated)
    cv2.imwrite("web_app/output/video_annotated.jpg", curr_annotated)

    comparison_results = []
    if camera_shifted:
        for v_l in curr_lights:
            comparison_results.append({
                "original": None,
                "matched": v_l,
                "status": "Смещение камеры",
                "notes": [f"Обнаружено смещение камеры (смещение фона: {shift_mag:.1f} пикс.). Ошибки светофоров проигнорированы."]
            })
    else:
        for o_l in orig_lights:
            best_match = None
            min_dist = float('inf')
            for v_l in curr_lights:
                dist = np.hypot(o_l['norm_center'][0] - v_l['norm_center'][0],
                                o_l['norm_center'][1] - v_l['norm_center'][1])
                if dist < min_dist:
                    min_dist = dist
                    best_match = v_l

            status = "Без изменений"
            notes = []
            if best_match and min_dist < 0.15:
                type_changed = (o_l['class_name'] != best_match['class_name'])
                pos_changed = min_dist > 0.008
                
                if type_changed:
                    notes.append(f"Тип изменен с {o_l['class_name']} на {best_match['class_name']}")
                    status = "Изменен тип"
                if pos_changed:
                    notes.append(f"Положение сместилось (дрейф {min_dist:.3f})")
                    if status == "Без изменений":
                        status = "Смещено положение"

                comparison_results.append({
                    "original": o_l,
                    "matched": best_match,
                    "status": status,
                    "notes": notes if notes else ["Положение, тип и состояние соответствуют"]
                })
            else:
                comparison_results.append({
                    "original": o_l,
                    "matched": None,
                    "status": "Не найден в кадре",
                    "notes": ["Светофор отсутствует в текущем кадре"]
                })

        for v_l in curr_lights:
            matched = False
            for o_l in orig_lights:
                dist = np.hypot(o_l['norm_center'][0] - v_l['norm_center'][0],
                                o_l['norm_center'][1] - v_l['norm_center'][1])
                if dist < 0.15:
                    matched = True
                    break
            if not matched:
                comparison_results.append({
                    "original": None,
                    "matched": v_l,
                    "status": "Новый объект",
                    "notes": ["Обнаружен новый светофор на кадре"]
                })

    return {
        "orig_count": len(orig_lights),
        "video_count": len(curr_lights),
        "orig_image_url": f"/static/output/orig_annotated.jpg?t={cv2.getTickCount()}",
        "video_image_url": f"/static/output/video_annotated.jpg?t={cv2.getTickCount()}",
        "comparison": comparison_results
    }

def get_pairs():
    return [{"id": k, "title": v["title"], "video": f"/{v['video']}"} for k, v in PAIRS_CONFIG.items()]

@app.get("/api/pairs")
def api_get_pairs():
    return get_pairs()




@app.post("/api/analyze")
def analyze_frame(req: AnalyzeRequest):
    if req.pair_id not in PAIRS_CONFIG:
        raise HTTPException(status_code=400, detail="Invalid pair ID")

    pair = PAIRS_CONFIG[req.pair_id]
    
    # 1. Load original image
    orig_path = pair["orig_image"]
    if not os.path.exists(orig_path):
        raise HTTPException(status_code=404, detail=f"Original image not found: {orig_path}")
    
    orig_img = cv2.imread(orig_path)
    if orig_img is None:
        raise HTTPException(status_code=500, detail="Could not read original image")

    # 2. Decode base64 frame from frontend video element
    try:
        header, encoded = req.frame_image.split(",", 1)
        data = base64.b64decode(encoded)
        np_arr = np.frombuffer(data, np.uint8)
        video_frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid frame image data: {str(e)}")

    if video_frame is None:
        raise HTTPException(status_code=400, detail="Could not decode video frame")

    # 3. Check camera shift and align video frame if needed
    camera_shifted, shift_mag, aligned_video_frame = check_camera_shift_and_align(orig_img, video_frame, max_allowed_shift_pixels=15.0)

    # 4. Analyze both using aligned frame if camera shifted, or original video frame
    orig_lights, orig_annotated = analyze_image_frame(orig_img)
    video_lights, video_annotated = analyze_image_frame(aligned_video_frame)

    # Save annotated images temporarily for serving
    os.makedirs("web_app/output", exist_ok=True)
    cv2.imwrite("web_app/output/orig_annotated.jpg", orig_annotated)
    cv2.imwrite("web_app/output/video_annotated.jpg", video_annotated)

    comparison_results = []
    if camera_shifted:
        # If camera shifted, ignore traffic light errors and mark them as camera shift warning
        for v_l in video_lights:
            comparison_results.append({
                "original": None,
                "matched": v_l,
                "status": "Смещение камеры",
                "notes": [f"Обнаружено смещение камеры (смещение фона: {shift_mag:.1f} пикс.). Ошибки светофоров проигнорированы."]
            })
    else:
        # Match original lights to video lights using normalized center distance
        for o_l in orig_lights:
            best_match = None
            min_dist = float('inf')
            for v_l in video_lights:
                dist = np.hypot(o_l['norm_center'][0] - v_l['norm_center'][0],
                                o_l['norm_center'][1] - v_l['norm_center'][1])
                if dist < min_dist:
                    min_dist = dist
                    best_match = v_l

            status = "Без изменений"
            notes = []
            if best_match and min_dist < 0.15:
                type_changed = (o_l['class_name'] != best_match['class_name'])
                pos_changed = min_dist > 0.008
                
                if type_changed:
                    notes.append(f"Тип изменен с {o_l['class_name']} на {best_match['class_name']}")
                    status = "Изменен тип"
                if pos_changed:
                    notes.append(f"Положение сместилось (дрейф {min_dist:.3f})")
                    if status == "Без изменений":
                        status = "Смещено положение"

                comparison_results.append({
                    "original": o_l,
                    "matched": best_match,
                    "status": status,
                    "notes": notes if notes else ["Положение, тип и состояние соответствуют"]
                })
            else:
                comparison_results.append({
                    "original": o_l,
                    "matched": None,
                    "status": "Не найден в кадре",
                    "notes": ["Светофор отсутствует в текущем кадре видео"]
                })

        # Check for new lights in video
        for v_l in video_lights:
            matched = False
            for o_l in orig_lights:
                dist = np.hypot(o_l['norm_center'][0] - v_l['norm_center'][0],
                                o_l['norm_center'][1] - v_l['norm_center'][1])
                if dist < 0.15:
                    matched = True
                    break
            if not matched:
                comparison_results.append({
                    "original": None,
                    "matched": v_l,
                    "status": "Новый объект",
                    "notes": ["Обнаружен новый светофор в видео"]
                })

    return {
        "orig_count": len(orig_lights),
        "video_count": len(video_lights),
        "orig_image_url": f"/static/output/orig_annotated.jpg?t={cv2.getTickCount()}",
        "video_image_url": f"/static/output/video_annotated.jpg?t={cv2.getTickCount()}",
        "comparison": comparison_results
    }

@app.get("/")
def read_index():
    from fastapi.responses import FileResponse
    return FileResponse("web_app/index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
