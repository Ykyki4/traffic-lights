import cv2
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from ultralytics import YOLO


class TrafficLightAnalyzer:
    """
    Class for analyzing the state of a cropped traffic light image (BGR numpy array).
    """

    def __init__(self) -> None:
        # HSV color ranges for traffic light sections
        # Green range in OpenCV HSV is typically around [35, 100, 100] to [85, 255, 255]
        # But BGR green (0, 255, 0) converts to HSV H ~ 60. Let's make sure green_range covers [35, 50, 50] to [85, 255, 255]
        self.green_range = (np.array([35, 50, 50]), np.array([85, 255, 255]))
        self.yellow_range = (np.array([20, 50, 50]), np.array([35, 255, 255]))
        self.red_range1 = (np.array([0, 50, 50]), np.array([10, 255, 255]))
        self.red_range2 = (np.array([170, 50, 50]), np.array([180, 255, 255]))

    def classify_state(self, crop: np.ndarray) -> str:
        """
        Translates a crop into HSV, determines active sections (RED, YELLOW, GREEN)
        taking into account dual red ranges in HSV.
        Returns one of states: "RED", "YELLOW", "GREEN", "OFF", "CONFLICT".
        """
        if crop is None or crop.size == 0:
            return "OFF"

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        mask_red1 = cv2.inRange(hsv, self.red_range1[0], self.red_range1[1])
        mask_red2 = cv2.inRange(hsv, self.red_range2[0], self.red_range2[1])
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)

        mask_yellow = cv2.inRange(hsv, self.yellow_range[0], self.yellow_range[1])
        mask_green = cv2.inRange(hsv, self.green_range[0], self.green_range[1])

        min_pixels = 30

        has_red = cv2.countNonZero(mask_red) > min_pixels
        has_yellow = cv2.countNonZero(mask_yellow) > min_pixels
        has_green = cv2.countNonZero(mask_green) > min_pixels

        active_count = sum([has_red, has_yellow, has_green])

        if (has_red and has_green) or (active_count > 1):
            return "CONFLICT"

        if has_red:
            return "RED"
        if has_yellow:
            return "YELLOW"
        if has_green:
            return "GREEN"
        return "OFF"


class VideoTrafficMonitor:
    """
    Class for monitoring traffic lights in a video stream using YOLO tracking
    and detecting broken states ("OFF" longer than threshold or "CONFLICT" > 5 frames).
    """

    def __init__(self, model_path: str = "yolo11n.pt", off_threshold_frames: int = 45) -> None:
        self.model = YOLO(model_path)
        self.off_threshold_frames = off_threshold_frames
        self.analyzer = TrafficLightAnalyzer()

    def process_video(
        self,
        video_path: str,
        output_path: str,
        ground_truth_bboxes: Optional[Dict[int, List[Tuple[int, int, int, int]]]] = None
    ) -> List[Dict[str, Any]]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0

        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        track_states: Dict[int, Dict[str, Any]] = {}
        breakage_reports: List[Dict[str, Any]] = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            current_bboxes_with_ids = []

            if ground_truth_bboxes and frame_idx in ground_truth_bboxes:
                for item in ground_truth_bboxes[frame_idx]:
                    if len(item) == 5:
                        tid, x1, y1, x2, y2 = item
                        current_bboxes_with_ids.append((int(tid), [x1, y1, x2, y2]))
            else:
                results = self.model.track(frame, classes=[9], persist=True, verbose=False)
                if results and results[0].boxes and results[0].boxes.id is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    track_ids = results[0].boxes.id.cpu().numpy()
                    for box, tid in zip(boxes, track_ids):
                        x1, y1, x2, y2 = map(int, box[:4])
                        current_bboxes_with_ids.append((int(tid), [x1, y1, x2, y2]))

            for tid, bbox in current_bboxes_with_ids:
                x1, y1, x2, y2 = bbox
                hx, hy = frame.shape[1], frame.shape[0]
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(hx, x2), min(hy, y2)

                crop = frame[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else np.array([])
                state = self.analyzer.classify_state(crop)

                if tid not in track_states:
                    track_states[tid] = {
                        "off_count": 0, "conflict_count": 0,
                        "is_broken": False, "broken_recorded": False,
                        "first_off_frame": -1, "first_conflict_frame": -1,
                        "last_bbox": bbox, "reason": ""
                    }

                t_state = track_states[tid]
                t_state["last_bbox"] = bbox

                if state == "OFF":
                    if t_state["off_count"] == 0:
                        t_state["first_off_frame"] = frame_idx
                    t_state["off_count"] += 1
                    t_state["conflict_count"] = 0
                elif state == "CONFLICT":
                    if t_state["conflict_count"] == 0:
                        t_state["first_conflict_frame"] = frame_idx
                    t_state["conflict_count"] += 1
                    t_state["off_count"] = 0
                else:
                    t_state["off_count"] = 0
                    t_state["conflict_count"] = 0

                if not t_state["is_broken"]:
                    if t_state["off_count"] > self.off_threshold_frames:
                        t_state["is_broken"] = True
                        t_state["reason"] = f"OFF state persisted for {t_state['off_count']} frames (> {self.off_threshold_frames})"
                    elif t_state["conflict_count"] > 5:
                        t_state["is_broken"] = True
                        t_state["reason"] = f"CONFLICT state persisted for {t_state['conflict_count']} frames (> 5)"

                if t_state["is_broken"] and not t_state["broken_recorded"]:
                    t_state["broken_recorded"] = True
                    start_f = t_state["first_off_frame"] if t_state["off_count"] > self.off_threshold_frames else t_state["first_conflict_frame"]
                    breakage_reports.append({
                        "track_id": tid,
                        "frame_start": start_f,
                        "bbox": t_state["last_bbox"],
                        "reason": t_state["reason"]
                    })

                is_broken = t_state["is_broken"]
                color = (0, 0, 255) if is_broken else (0, 255, 0)
                status_text = f"ID:{tid} BROKEN" if is_broken else f"ID:{tid} {state}"

                cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), color, 2)
                cv2.putText(frame, status_text, (cx1, max(20, cy1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()
        return breakage_reports

        if has_yellow:
            return "YELLOW"
        if has_green:
            return "GREEN"

        return "OFF"
