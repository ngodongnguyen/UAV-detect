"""
Flood Safety Pipeline - Configuration
=====================================
Cấu hình chung cho hệ thống phát hiện người trong vùng lũ nguy hiểm.
"""

from dataclasses import dataclass, field
from typing import Optional
import os


@dataclass
class YOLOConfig:
    """Cấu hình cho YOLO detector"""
    model_path: str = "yolov8n.pt"  # yolov8n/s/m/l/x hoặc yolo11n/s/m/l/x
    confidence_threshold: float = 0.4
    person_class_id: int = 0  # Class ID của 'person' trong COCO
    device: str = "cuda"  # "cuda", "cpu", hoặc "mps" cho Mac


@dataclass
class LLMConfig:
    """Cấu hình cho LLM Vision API"""
    provider: str = "openai"  # "openai", "azure", "local"
    model: str = "gpt-4o-mini"  # Model có hỗ trợ vision
    api_key: Optional[str] = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    base_url: Optional[str] = None  # Custom endpoint nếu cần
    temperature: float = 0.0
    max_tokens: int = 500
    timeout: int = 30


@dataclass
class CropConfig:
    """Cấu hình cho việc crop ảnh"""
    expand_scale: float = 1.4  # Mở rộng bbox 40% (20% mỗi cạnh)
    min_crop_size: int = 64  # Kích thước crop tối thiểu
    max_crop_size: int = 1024  # Resize crop về max này trước khi gửi LLM
    jpeg_quality: int = 85  # Chất lượng ảnh JPEG khi encode


@dataclass
class RiskConfig:
    """Cấu hình ngưỡng đánh giá nguy hiểm"""
    danger_confidence_threshold: float = 0.6
    unknown_as_warning: bool = True  # Coi UNKNOWN như cảnh báo vàng
    
    # Màu sắc BGR cho visualization
    color_danger: tuple = (0, 0, 255)    # Đỏ
    color_warning: tuple = (0, 165, 255)  # Cam
    color_safe: tuple = (0, 255, 0)       # Xanh lá
    color_unknown: tuple = (0, 255, 255)  # Vàng


@dataclass
class VideoConfig:
    """Cấu hình xử lý video"""
    frame_skip: int = 1  # Xử lý mỗi N frame (giảm tải LLM)
    max_fps: int = 30
    resize_width: Optional[int] = None  # Resize frame về width này (None = giữ nguyên)
    output_path: Optional[str] = None  # Lưu video output
    show_display: bool = True


@dataclass
class AlertConfig:
    """Cấu hình cảnh báo"""
    enabled: bool = True
    save_danger_frames: bool = True
    danger_frames_dir: str = "danger_captures"
    webhook_url: Optional[str] = None  # HTTP webhook để gửi alert
    mqtt_broker: Optional[str] = None
    mqtt_topic: str = "flood_safety/alerts"


@dataclass
class PipelineConfig:
    """Cấu hình tổng hợp cho toàn bộ pipeline"""
    yolo: YOLOConfig = field(default_factory=YOLOConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    crop: CropConfig = field(default_factory=CropConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    
    # Chế độ debug
    debug: bool = False
    verbose: bool = True


# Default config instance
default_config = PipelineConfig()


def load_config_from_env() -> PipelineConfig:
    """Load config từ environment variables"""
    config = PipelineConfig()
    
    # YOLO config
    if os.getenv("YOLO_MODEL"):
        config.yolo.model_path = os.getenv("YOLO_MODEL")
    if os.getenv("YOLO_CONFIDENCE"):
        config.yolo.confidence_threshold = float(os.getenv("YOLO_CONFIDENCE"))
    if os.getenv("YOLO_DEVICE"):
        config.yolo.device = os.getenv("YOLO_DEVICE")
    
    # LLM config
    if os.getenv("LLM_PROVIDER"):
        config.llm.provider = os.getenv("LLM_PROVIDER")
    if os.getenv("LLM_MODEL"):
        config.llm.model = os.getenv("LLM_MODEL")
    if os.getenv("LLM_BASE_URL"):
        config.llm.base_url = os.getenv("LLM_BASE_URL")
    
    # Risk config
    if os.getenv("DANGER_THRESHOLD"):
        config.risk.danger_confidence_threshold = float(os.getenv("DANGER_THRESHOLD"))
    
    # Video config
    if os.getenv("FRAME_SKIP"):
        config.video.frame_skip = int(os.getenv("FRAME_SKIP"))
    
    return config

