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
        "orig_image": "videos/Ориг_1.jpeg" if os.path.exists("videos/Ориг_1.jpeg") else "videos/ориг_1.jpeg",
        "video": "videos/Видео_1.mp4" if os.path.exists("videos/Видео_1.mp4") else "videos/видео_1.mp4"
    },
    "9": {
        "id": "9",
        "title": "Пара 9 (Ориг_9 / Видео_9)",
        "orig_image": "videos/Ориг_9.png" if os.path.exists("videos/Ориг_9.png") else "videos/ориг_9.png",
        "video": "videos/Видео_9.mp4" if os.path.exists("videos/Видео_9.mp4") else "videos/видео_9.mp4"
    }
}

class AnalyzeRequest(BaseModel):
    pair_id: str
    frame_image: str  # base64 encoded data url

def analyze_image_frame(img: np.ndarray):
    results = model(img, verbose=False)[0]
    lights = []
    annotated = img.copy()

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

            lights.append({
                "id": i + 1,
                "class_name": class_name,
                "state": state,
                "conf": conf,
                "bbox": [x1, y1, x2, y2],
                "width": width,
                "height": height,
                "norm_center": (center[0] / fw, center[1] / fh),
                "norm_area": (width * fw) / (fw * fh) # relative area
            })

            color = (0, 255, 0) if state in ("RED", "YELLOW", "GREEN") else (0, 0, 255)
            if state == "CONFLICT":
                color = (0, 165, 255)

            cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), color, 2)
            cv2.putText(annotated, f"{class_name}: {state} ({conf:.2f})", (cx1, max(20, cy1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return lights, annotated

@app.get("/api/pairs")
def get_pairs():
    return [{"id": k, "title": v["title"], "video": f"/{v['video']}"} for k, v in PAIRS_CONFIG.items()]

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

    # 3. Analyze both
    orig_lights, orig_annotated = analyze_image_frame(orig_img)
    video_lights, video_annotated = analyze_image_frame(video_frame)

    # Save annotated images temporarily for serving
    os.makedirs("web_app/output", exist_ok=True)
    cv2.imwrite("web_app/output/orig_annotated.jpg", orig_annotated)
    cv2.imwrite("web_app/output/video_annotated.jpg", video_annotated)

    # 4. Compare lights
    comparison_results = []
    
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
