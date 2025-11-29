"""
Flood Safety Pipeline - Visualization Utilities
================================================
Các hàm vẽ bbox, overlay và dashboard.
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime


# Màu mặc định (BGR)
COLORS = {
    "DANGER": (0, 0, 255),      # Đỏ
    "SAFE": (0, 255, 0),        # Xanh lá
    "UNKNOWN": (0, 255, 255),   # Vàng
    "WARNING": (0, 165, 255),   # Cam
    "INFO": (255, 255, 0),      # Cyan
}

# Font settings
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2


def draw_bbox(
    frame: np.ndarray,
    bbox: List[float],
    label: str = "",
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    fill_alpha: float = 0.0
) -> np.ndarray:
    """
    Vẽ bounding box lên frame.
    
    Args:
        frame: Ảnh BGR
        bbox: [x1, y1, x2, y2]
        label: Text hiển thị
        color: Màu BGR
        thickness: Độ dày đường viền
        fill_alpha: Độ trong suốt fill (0 = không fill, 1 = đặc)
        
    Returns:
        Frame đã vẽ
    """
    frame = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    
    # Fill nếu có alpha
    if fill_alpha > 0:
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        frame = cv2.addWeighted(overlay, fill_alpha, frame, 1 - fill_alpha, 0)
    
    # Vẽ viền
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    # Vẽ label
    if label:
        # Tính kích thước text
        (text_w, text_h), baseline = cv2.getTextSize(
            label, FONT, FONT_SCALE, FONT_THICKNESS
        )
        
        # Background cho text
        cv2.rectangle(
            frame,
            (x1, y1 - text_h - 10),
            (x1 + text_w + 4, y1),
            color,
            -1
        )
        
        # Text
        cv2.putText(
            frame,
            label,
            (x1 + 2, y1 - 5),
            FONT,
            FONT_SCALE,
            (255, 255, 255),
            FONT_THICKNESS,
            cv2.LINE_AA
        )
    
    return frame


def draw_detections(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    show_confidence: bool = True
) -> np.ndarray:
    """
    Vẽ tất cả detections với màu theo risk level.
    
    Args:
        frame: Ảnh BGR
        detections: List các detection dict với keys:
            - bbox: [x1, y1, x2, y2]
            - risk: "DANGER" | "SAFE" | "UNKNOWN"
            - confidence: float
            - reason: str (optional)
        show_confidence: Hiển thị confidence
        
    Returns:
        Frame đã vẽ
    """
    for det in detections:
        bbox = det.get("bbox", det.get("expanded_bbox", [0, 0, 0, 0]))
        risk = det.get("risk", "UNKNOWN")
        confidence = det.get("confidence", 0.0)
        
        color = COLORS.get(risk, COLORS["UNKNOWN"])
        
        # Tạo label
        if show_confidence:
            label = f"{risk} {confidence:.0%}"
        else:
            label = risk
        
        # Fill alpha dựa theo risk
        fill_alpha = 0.15 if risk == "DANGER" else 0.0
        
        frame = draw_bbox(
            frame, bbox, label, color,
            thickness=3 if risk == "DANGER" else 2,
            fill_alpha=fill_alpha
        )
    
    return frame


def draw_risk_overlay(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    show_stats: bool = True
) -> np.ndarray:
    """
    Vẽ overlay tổng quan risk trên frame.
    
    Args:
        frame: Ảnh BGR
        detections: List các detection với risk info
        show_stats: Hiển thị thống kê
        
    Returns:
        Frame với overlay
    """
    frame = draw_detections(frame, detections)
    
    if show_stats and detections:
        # Đếm số lượng mỗi loại
        counts = {"DANGER": 0, "SAFE": 0, "UNKNOWN": 0}
        for det in detections:
            risk = det.get("risk", "UNKNOWN")
            counts[risk] = counts.get(risk, 0) + 1
        
        # Vẽ stats panel
        panel_h = 80
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (250, panel_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        y = 25
        cv2.putText(
            frame, f"Total: {len(detections)} persons",
            (10, y), FONT, 0.5, (255, 255, 255), 1
        )
        
        y += 20
        cv2.putText(
            frame, f"DANGER: {counts['DANGER']}",
            (10, y), FONT, 0.5, COLORS["DANGER"], 1
        )
        
        cv2.putText(
            frame, f"SAFE: {counts['SAFE']}",
            (100, y), FONT, 0.5, COLORS["SAFE"], 1
        )
        
        y += 20
        cv2.putText(
            frame, f"UNKNOWN: {counts['UNKNOWN']}",
            (10, y), FONT, 0.5, COLORS["UNKNOWN"], 1
        )
    
    return frame


def create_dashboard_frame(
    main_frame: np.ndarray,
    crops: List[Tuple[np.ndarray, Dict[str, Any]]],
    max_crops: int = 4,
    crop_size: int = 150
) -> np.ndarray:
    """
    Tạo frame dashboard với main view và các crop nhỏ.
    
    Args:
        main_frame: Frame chính
        crops: List (crop_image, detection_info)
        max_crops: Số crop tối đa hiển thị
        crop_size: Kích thước mỗi crop
        
    Returns:
        Dashboard frame
    """
    h, w = main_frame.shape[:2]
    
    # Nếu không có crops, trả về frame gốc
    if not crops:
        return main_frame.copy()
    
    # Tính kích thước dashboard
    n_crops = min(len(crops), max_crops)
    sidebar_width = crop_size + 20
    dashboard = np.zeros((h, w + sidebar_width, 3), dtype=np.uint8)
    
    # Copy main frame
    dashboard[:h, :w] = main_frame
    
    # Sidebar background
    cv2.rectangle(dashboard, (w, 0), (w + sidebar_width, h), (30, 30, 30), -1)
    
    # Vẽ các crops
    y_offset = 10
    for i, (crop, info) in enumerate(crops[:max_crops]):
        if y_offset + crop_size + 30 > h:
            break
        
        # Resize crop
        crop_resized = cv2.resize(crop, (crop_size, crop_size))
        
        # Vẽ viền theo risk
        risk = info.get("risk", "UNKNOWN")
        color = COLORS.get(risk, COLORS["UNKNOWN"])
        cv2.rectangle(
            dashboard,
            (w + 10 - 2, y_offset - 2),
            (w + 10 + crop_size + 2, y_offset + crop_size + 2),
            color, 2
        )
        
        # Copy crop
        dashboard[y_offset:y_offset + crop_size, w + 10:w + 10 + crop_size] = crop_resized
        
        # Label
        conf = info.get("confidence", 0.0)
        label = f"#{i+1} {risk} {conf:.0%}"
        cv2.putText(
            dashboard, label,
            (w + 10, y_offset + crop_size + 15),
            FONT, 0.4, color, 1
        )
        
        y_offset += crop_size + 30
    
    return dashboard


def add_timestamp(
    frame: np.ndarray,
    position: str = "top-right"
) -> np.ndarray:
    """
    Thêm timestamp vào frame.
    
    Args:
        frame: Ảnh BGR
        position: "top-left", "top-right", "bottom-left", "bottom-right"
        
    Returns:
        Frame với timestamp
    """
    frame = frame.copy()
    h, w = frame.shape[:2]
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    (text_w, text_h), _ = cv2.getTextSize(timestamp, FONT, 0.5, 1)
    
    positions = {
        "top-left": (10, 25),
        "top-right": (w - text_w - 10, 25),
        "bottom-left": (10, h - 10),
        "bottom-right": (w - text_w - 10, h - 10)
    }
    
    pos = positions.get(position, positions["top-right"])
    
    # Background
    cv2.rectangle(
        frame,
        (pos[0] - 2, pos[1] - text_h - 2),
        (pos[0] + text_w + 2, pos[1] + 2),
        (0, 0, 0), -1
    )
    
    cv2.putText(
        frame, timestamp, pos,
        FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA
    )
    
    return frame


def create_alert_image(
    frame: np.ndarray,
    detection: Dict[str, Any],
    crop: np.ndarray
) -> np.ndarray:
    """
    Tạo ảnh alert để lưu/gửi khi phát hiện nguy hiểm.
    
    Args:
        frame: Frame gốc
        detection: Detection info
        crop: Ảnh crop người
        
    Returns:
        Ảnh alert với thông tin
    """
    # Resize frame và crop
    frame_h, frame_w = frame.shape[:2]
    target_w = 800
    scale = target_w / frame_w
    frame_resized = cv2.resize(frame, (target_w, int(frame_h * scale)))
    
    crop_size = 200
    crop_resized = cv2.resize(crop, (crop_size, crop_size))
    
    # Tạo canvas
    canvas_h = frame_resized.shape[0] + 100
    canvas_w = target_w + crop_size + 20
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = (30, 30, 30)
    
    # Header
    cv2.rectangle(canvas, (0, 0), (canvas_w, 60), (0, 0, 180), -1)
    cv2.putText(
        canvas, "⚠ FLOOD DANGER ALERT",
        (20, 40), FONT, 1, (255, 255, 255), 2
    )
    
    # Timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(
        canvas, timestamp,
        (canvas_w - 200, 40), FONT, 0.5, (255, 255, 255), 1
    )
    
    # Frame
    canvas[70:70 + frame_resized.shape[0], 10:10 + target_w] = frame_resized
    
    # Crop với viền đỏ
    cv2.rectangle(
        canvas,
        (target_w + 5, 70 - 3),
        (target_w + 5 + crop_size + 6, 70 + crop_size + 3),
        (0, 0, 255), 3
    )
    canvas[70:70 + crop_size, target_w + 8:target_w + 8 + crop_size] = crop_resized
    
    # Info
    reason = detection.get("reason", "Unknown reason")
    conf = detection.get("confidence", 0.0)
    
    y = 70 + crop_size + 30
    cv2.putText(
        canvas, f"Confidence: {conf:.0%}",
        (target_w + 10, y), FONT, 0.5, (255, 255, 255), 1
    )
    
    # Reason (word wrap)
    y += 25
    max_chars = 25
    words = reason.split()
    lines = []
    current_line = ""
    for word in words:
        if len(current_line + " " + word) <= max_chars:
            current_line += " " + word if current_line else word
        else:
            if current_line:
                lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)
    
    for line in lines[:4]:  # Max 4 lines
        cv2.putText(
            canvas, line,
            (target_w + 10, y), FONT, 0.4, (200, 200, 200), 1
        )
        y += 18
    
    return canvas

