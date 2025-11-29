"""
Flood Safety Pipeline - YOLO Person Detector
=============================================
Module phát hiện người sử dụng YOLO pretrained trên COCO.
"""

import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


@dataclass
class Detection:
    """Thông tin một detection"""
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str = "person"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": self.bbox,
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_name": self.class_name
        }


class PersonDetector:
    """
    YOLO-based person detector.
    Chỉ detect class 'person' (COCO class_id = 0).
    """
    
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.4,
        device: str = "cuda",
        person_class_id: int = 0
    ):
        """
        Khởi tạo detector.
        
        Args:
            model_path: Đường dẫn hoặc tên model YOLO (vd: yolov8n.pt, yolo11n.pt)
            confidence_threshold: Ngưỡng confidence tối thiểu
            device: Device để chạy inference ("cuda", "cpu", "mps")
            person_class_id: Class ID của person trong COCO (mặc định 0)
        """
        if YOLO is None:
            raise ImportError(
                "ultralytics chưa được cài đặt. "
                "Chạy: pip install ultralytics"
            )
        
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.person_class_id = person_class_id
        
        # Load model
        print(f"[Detector] Loading YOLO model: {model_path}")
        self.model = YOLO(model_path)
        print(f"[Detector] Model loaded successfully on device: {device}")
    
    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: Optional[float] = None
    ) -> List[Detection]:
        """
        Detect người trong frame.
        
        Args:
            frame: Ảnh BGR (numpy array)
            conf_threshold: Override confidence threshold (None = dùng default)
            
        Returns:
            List các Detection objects
        """
        threshold = conf_threshold or self.confidence_threshold
        
        # Run inference
        results = self.model(
            frame,
            device=self.device,
            verbose=False,
            conf=threshold
        )[0]
        
        detections = []
        
        if results.boxes is not None:
            for box in results.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                
                # Chỉ lấy class person
                if cls_id == self.person_class_id and conf >= threshold:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    
                    detection = Detection(
                        bbox=[x1, y1, x2, y2],
                        confidence=conf,
                        class_id=cls_id,
                        class_name="person"
                    )
                    detections.append(detection)
        
        return detections
    
    def detect_all_classes(
        self,
        frame: np.ndarray,
        conf_threshold: Optional[float] = None
    ) -> List[Detection]:
        """
        Detect tất cả các class (không chỉ person).
        Hữu ích khi cần detect thêm xe cộ, vật thể khác.
        
        Args:
            frame: Ảnh BGR
            conf_threshold: Ngưỡng confidence
            
        Returns:
            List các Detection objects
        """
        threshold = conf_threshold or self.confidence_threshold
        
        results = self.model(
            frame,
            device=self.device,
            verbose=False,
            conf=threshold
        )[0]
        
        detections = []
        
        if results.boxes is not None:
            names = results.names  # Class name mapping
            
            for box in results.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                detection = Detection(
                    bbox=[x1, y1, x2, y2],
                    confidence=conf,
                    class_id=cls_id,
                    class_name=names.get(cls_id, str(cls_id))
                )
                detections.append(detection)
        
        return detections


def create_detector_from_config(config) -> PersonDetector:
    """Factory function để tạo detector từ config object"""
    return PersonDetector(
        model_path=config.yolo.model_path,
        confidence_threshold=config.yolo.confidence_threshold,
        device=config.yolo.device,
        person_class_id=config.yolo.person_class_id
    )

