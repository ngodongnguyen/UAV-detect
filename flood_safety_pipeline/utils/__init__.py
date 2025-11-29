"""
Flood Safety Pipeline - Utilities
=================================
"""

from .image import (
    expand_bbox,
    crop_region,
    crop_person_region,
    encode_image_to_base64,
    resize_image,
    decode_base64_to_image
)

from .video import (
    VideoSource,
    create_video_source,
    VideoWriter
)

from .vis import (
    draw_bbox,
    draw_detections,
    draw_risk_overlay,
    create_dashboard_frame
)

__all__ = [
    # image
    "expand_bbox",
    "crop_region", 
    "crop_person_region",
    "encode_image_to_base64",
    "resize_image",
    "decode_base64_to_image",
    # video
    "VideoSource",
    "create_video_source",
    "VideoWriter",
    # vis
    "draw_bbox",
    "draw_detections",
    "draw_risk_overlay",
    "create_dashboard_frame"
]

