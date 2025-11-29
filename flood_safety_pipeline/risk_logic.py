"""
Flood Safety Pipeline - Risk Logic & Post-processing
====================================================
Logic hậu xử lý, tracking, và quyết định cảnh báo.
"""

import os
import cv2
import json
import requests
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class PersonRiskInfo:
    """Thông tin risk của một người trong frame"""
    person_id: int
    bbox: List[float]
    expanded_bbox: List[float]
    detection_confidence: float
    risk: str
    risk_confidence: float
    reason: str
    frame_number: int
    timestamp: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "person_id": self.person_id,
            "bbox": self.bbox,
            "expanded_bbox": self.expanded_bbox,
            "detection_confidence": self.detection_confidence,
            "risk": self.risk,
            "confidence": self.risk_confidence,
            "reason": self.reason,
            "frame_number": self.frame_number,
            "timestamp": self.timestamp
        }
    
    @property
    def is_danger(self) -> bool:
        return self.risk == "DANGER"
    
    @property
    def is_safe(self) -> bool:
        return self.risk == "SAFE"


@dataclass
class FrameResult:
    """Kết quả xử lý một frame"""
    frame_number: int
    timestamp: float
    persons: List[PersonRiskInfo]
    processing_time: float = 0.0
    
    @property
    def danger_count(self) -> int:
        return sum(1 for p in self.persons if p.is_danger)
    
    @property
    def safe_count(self) -> int:
        return sum(1 for p in self.persons if p.is_safe)
    
    @property
    def has_danger(self) -> bool:
        return self.danger_count > 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_number": self.frame_number,
            "timestamp": self.timestamp,
            "total_persons": len(self.persons),
            "danger_count": self.danger_count,
            "safe_count": self.safe_count,
            "persons": [p.to_dict() for p in self.persons],
            "processing_time_ms": self.processing_time * 1000
        }


class RiskDecisionEngine:
    """
    Engine đưa ra quyết định dựa trên kết quả LLM.
    Có thể thêm logic temporal smoothing, tracking, v.v.
    """
    
    def __init__(
        self,
        danger_confidence_threshold: float = 0.6,
        unknown_as_warning: bool = True,
        temporal_smoothing: bool = False,
        smoothing_window: int = 3
    ):
        """
        Args:
            danger_confidence_threshold: Ngưỡng confidence để coi là DANGER
            unknown_as_warning: Coi UNKNOWN như warning (vàng)
            temporal_smoothing: Áp dụng smoothing theo thời gian
            smoothing_window: Số frame để smoothing
        """
        self.danger_threshold = danger_confidence_threshold
        self.unknown_as_warning = unknown_as_warning
        self.temporal_smoothing = temporal_smoothing
        self.smoothing_window = smoothing_window
        
        # History cho temporal smoothing (person_id -> list of recent risks)
        self.risk_history: Dict[int, List[str]] = defaultdict(list)
    
    def evaluate(self, risk: str, confidence: float) -> Tuple[str, str]:
        """
        Đánh giá và trả về (final_risk, display_color).
        
        Args:
            risk: "DANGER" | "SAFE" | "UNKNOWN"
            confidence: 0.0 - 1.0
            
        Returns:
            (final_risk, color_name)
        """
        if risk == "DANGER" and confidence >= self.danger_threshold:
            return "DANGER", "red"
        
        if risk == "DANGER" and confidence < self.danger_threshold:
            return "WARNING", "orange"
        
        if risk == "UNKNOWN":
            if self.unknown_as_warning:
                return "WARNING", "yellow"
            return "UNKNOWN", "yellow"
        
        if risk == "SAFE":
            return "SAFE", "green"
        
        return "UNKNOWN", "gray"
    
    def should_alert(self, person_info: PersonRiskInfo) -> bool:
        """
        Quyết định có nên gửi alert không.
        
        Args:
            person_info: Thông tin risk của người
            
        Returns:
            True nếu nên alert
        """
        if person_info.risk != "DANGER":
            return False
        
        if person_info.risk_confidence < self.danger_threshold:
            return False
        
        return True
    
    def update_history(self, person_id: int, risk: str):
        """Cập nhật history cho temporal smoothing"""
        self.risk_history[person_id].append(risk)
        
        # Giữ chỉ N frame gần nhất
        if len(self.risk_history[person_id]) > self.smoothing_window:
            self.risk_history[person_id] = self.risk_history[person_id][-self.smoothing_window:]
    
    def get_smoothed_risk(self, person_id: int, current_risk: str) -> str:
        """
        Lấy risk đã smoothed dựa trên history.
        
        Args:
            person_id: ID của người
            current_risk: Risk hiện tại
            
        Returns:
            Risk đã smoothed
        """
        if not self.temporal_smoothing:
            return current_risk
        
        self.update_history(person_id, current_risk)
        
        history = self.risk_history[person_id]
        if len(history) < self.smoothing_window:
            return current_risk
        
        # Majority voting
        danger_count = sum(1 for r in history if r == "DANGER")
        safe_count = sum(1 for r in history if r == "SAFE")
        
        if danger_count > len(history) / 2:
            return "DANGER"
        if safe_count > len(history) / 2:
            return "SAFE"
        
        return current_risk


class AlertManager:
    """
    Quản lý việc gửi cảnh báo qua các kênh khác nhau.
    """
    
    def __init__(
        self,
        enabled: bool = True,
        save_frames: bool = True,
        output_dir: str = "danger_captures",
        webhook_url: Optional[str] = None,
        cooldown_seconds: float = 5.0
    ):
        """
        Args:
            enabled: Bật/tắt alert
            save_frames: Lưu frame khi có nguy hiểm
            output_dir: Thư mục lưu frame
            webhook_url: URL webhook để gửi alert
            cooldown_seconds: Thời gian chờ giữa các alert liên tiếp
        """
        self.enabled = enabled
        self.save_frames = save_frames
        self.output_dir = Path(output_dir)
        self.webhook_url = webhook_url
        self.cooldown_seconds = cooldown_seconds
        
        self.last_alert_time: Dict[int, float] = {}  # person_id -> timestamp
        self.alert_count = 0
        
        if save_frames:
            self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def _check_cooldown(self, person_id: int) -> bool:
        """Kiểm tra đã hết cooldown chưa"""
        now = datetime.now().timestamp()
        last_time = self.last_alert_time.get(person_id, 0)
        
        if now - last_time < self.cooldown_seconds:
            return False
        
        self.last_alert_time[person_id] = now
        return True
    
    def send_alert(
        self,
        person_info: PersonRiskInfo,
        frame: np.ndarray,
        crop: Optional[np.ndarray] = None
    ) -> bool:
        """
        Gửi alert cho một person.
        
        Args:
            person_info: Thông tin risk
            frame: Frame gốc
            crop: Ảnh crop (optional)
            
        Returns:
            True nếu alert được gửi
        """
        if not self.enabled:
            return False
        
        if not self._check_cooldown(person_info.person_id):
            return False
        
        self.alert_count += 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Log to console
        print(f"\n{'='*50}")
        print(f"🚨 FLOOD DANGER ALERT #{self.alert_count}")
        print(f"{'='*50}")
        print(f"Person ID: {person_info.person_id}")
        print(f"Risk: {person_info.risk} (confidence: {person_info.risk_confidence:.0%})")
        print(f"Reason: {person_info.reason}")
        print(f"Frame: {person_info.frame_number}")
        print(f"{'='*50}\n")
        
        # Save frame
        if self.save_frames and frame is not None:
            from utils.vis import draw_detections
            
            # Vẽ detection lên frame
            annotated = draw_detections(frame, [person_info.to_dict()])
            
            filename = f"danger_{timestamp}_person{person_info.person_id}.jpg"
            filepath = self.output_dir / filename
            cv2.imwrite(str(filepath), annotated)
            print(f"[Alert] Saved: {filepath}")
            
            # Lưu crop nếu có
            if crop is not None:
                crop_filename = f"danger_{timestamp}_person{person_info.person_id}_crop.jpg"
                crop_filepath = self.output_dir / crop_filename
                cv2.imwrite(str(crop_filepath), crop)
        
        # Send webhook
        if self.webhook_url:
            self._send_webhook(person_info)
        
        return True
    
    def _send_webhook(self, person_info: PersonRiskInfo):
        """Gửi alert qua HTTP webhook"""
        try:
            payload = {
                "event": "FLOOD_DANGER_DETECTED",
                "timestamp": datetime.now().isoformat(),
                "data": person_info.to_dict()
            }
            
            response = requests.post(
                self.webhook_url,
                json=payload,
                timeout=5
            )
            
            if response.ok:
                print(f"[Alert] Webhook sent successfully")
            else:
                print(f"[Alert] Webhook failed: {response.status_code}")
                
        except Exception as e:
            print(f"[Alert] Webhook error: {e}")


class ResultLogger:
    """Logger để ghi lại kết quả xử lý"""
    
    def __init__(
        self,
        output_path: str = "results.jsonl",
        log_all: bool = False
    ):
        """
        Args:
            output_path: Đường dẫn file output
            log_all: Log tất cả frame hay chỉ frame có DANGER
        """
        self.output_path = Path(output_path)
        self.log_all = log_all
        
        # Đảm bảo thư mục tồn tại
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
    
    def log(self, frame_result: FrameResult):
        """Log một frame result"""
        if not self.log_all and not frame_result.has_danger:
            return
        
        data = frame_result.to_dict()
        data["logged_at"] = datetime.now().isoformat()
        
        with open(self.output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
    
    def export_summary(self, output_path: Optional[str] = None) -> Dict[str, Any]:
        """Export summary statistics"""
        if not self.output_path.exists():
            return {"error": "No log file found"}
        
        total_frames = 0
        danger_frames = 0
        total_persons = 0
        danger_persons = 0
        
        with open(self.output_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    total_frames += 1
                    total_persons += data.get("total_persons", 0)
                    danger_count = data.get("danger_count", 0)
                    danger_persons += danger_count
                    if danger_count > 0:
                        danger_frames += 1
                except json.JSONDecodeError:
                    continue
        
        summary = {
            "total_frames": total_frames,
            "danger_frames": danger_frames,
            "total_persons_detected": total_persons,
            "danger_persons_detected": danger_persons,
            "danger_frame_ratio": danger_frames / total_frames if total_frames > 0 else 0
        }
        
        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
        
        return summary


def create_risk_engine_from_config(config) -> RiskDecisionEngine:
    """Factory function tạo RiskDecisionEngine từ config"""
    return RiskDecisionEngine(
        danger_confidence_threshold=config.risk.danger_confidence_threshold,
        unknown_as_warning=config.risk.unknown_as_warning
    )


def create_alert_manager_from_config(config) -> AlertManager:
    """Factory function tạo AlertManager từ config"""
    return AlertManager(
        enabled=config.alert.enabled,
        save_frames=config.alert.save_danger_frames,
        output_dir=config.alert.danger_frames_dir,
        webhook_url=config.alert.webhook_url
    )

