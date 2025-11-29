"""
Flood Safety Pipeline - Image Utilities
=======================================
Các hàm xử lý ảnh: crop, resize, encode base64.
"""

import cv2
import base64
import numpy as np
from typing import List, Tuple, Optional


def expand_bbox(
    bbox: List[float],
    scale: float,
    img_width: int,
    img_height: int
) -> List[int]:
    """
    Mở rộng bounding box theo tỷ lệ scale.
    
    Args:
        bbox: [x1, y1, x2, y2] - bbox gốc
        scale: Tỷ lệ mở rộng (vd: 1.4 = mở rộng 40%)
        img_width: Chiều rộng ảnh
        img_height: Chiều cao ảnh
        
    Returns:
        [x1, y1, x2, y2] - bbox đã mở rộng và clamp trong giới hạn ảnh
    """
    x1, y1, x2, y2 = bbox
    
    # Tính kích thước và tâm
    w = x2 - x1
    h = y2 - y1
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    
    # Mở rộng
    new_w = w * scale
    new_h = h * scale
    
    # Tính bbox mới và clamp
    nx1 = max(0, int(cx - new_w / 2))
    ny1 = max(0, int(cy - new_h / 2))
    nx2 = min(img_width - 1, int(cx + new_w / 2))
    ny2 = min(img_height - 1, int(cy + new_h / 2))
    
    return [nx1, ny1, nx2, ny2]


def expand_bbox_asymmetric(
    bbox: List[float],
    scale_horizontal: float,
    scale_vertical_top: float,
    scale_vertical_bottom: float,
    img_width: int,
    img_height: int
) -> List[int]:
    """
    Mở rộng bbox với tỷ lệ khác nhau theo hướng.
    Hữu ích khi muốn lấy nhiều context phía dưới (nước/mặt đất).
    
    Args:
        bbox: [x1, y1, x2, y2]
        scale_horizontal: Tỷ lệ mở rộng ngang (trái/phải)
        scale_vertical_top: Tỷ lệ mở rộng phía trên
        scale_vertical_bottom: Tỷ lệ mở rộng phía dưới
        img_width, img_height: Kích thước ảnh
        
    Returns:
        [x1, y1, x2, y2] đã mở rộng
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    
    # Mở rộng
    expand_w = w * (scale_horizontal - 1) / 2
    expand_top = h * (scale_vertical_top - 1)
    expand_bottom = h * (scale_vertical_bottom - 1)
    
    nx1 = max(0, int(x1 - expand_w))
    ny1 = max(0, int(y1 - expand_top))
    nx2 = min(img_width - 1, int(x2 + expand_w))
    ny2 = min(img_height - 1, int(y2 + expand_bottom))
    
    return [nx1, ny1, nx2, ny2]


def crop_region(
    frame: np.ndarray,
    bbox: List[int]
) -> np.ndarray:
    """
    Crop vùng ảnh theo bbox.
    
    Args:
        frame: Ảnh BGR
        bbox: [x1, y1, x2, y2]
        
    Returns:
        Ảnh crop
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    return frame[y1:y2, x1:x2].copy()


def crop_person_region(
    frame: np.ndarray,
    bbox: List[float],
    scale: float = 1.4
) -> Tuple[np.ndarray, List[int]]:
    """
    Crop vùng người với context mở rộng.
    
    Args:
        frame: Ảnh BGR gốc
        bbox: Bbox của người [x1, y1, x2, y2]
        scale: Tỷ lệ mở rộng bbox
        
    Returns:
        (crop_image, expanded_bbox)
    """
    h, w = frame.shape[:2]
    expanded_bbox = expand_bbox(bbox, scale, w, h)
    crop = crop_region(frame, expanded_bbox)
    return crop, expanded_bbox


def crop_person_region_with_ground(
    frame: np.ndarray,
    bbox: List[float],
    horizontal_scale: float = 1.3,
    top_scale: float = 1.1,
    bottom_scale: float = 1.5
) -> Tuple[np.ndarray, List[int]]:
    """
    Crop vùng người với nhiều context phía dưới (để thấy nước/mặt đất).
    
    Args:
        frame: Ảnh BGR
        bbox: Bbox người
        horizontal_scale: Mở rộng ngang
        top_scale: Mở rộng phía trên
        bottom_scale: Mở rộng phía dưới (nhiều hơn để thấy nước)
        
    Returns:
        (crop_image, expanded_bbox)
    """
    h, w = frame.shape[:2]
    expanded_bbox = expand_bbox_asymmetric(
        bbox, horizontal_scale, top_scale, bottom_scale, w, h
    )
    crop = crop_region(frame, expanded_bbox)
    return crop, expanded_bbox


def resize_image(
    image: np.ndarray,
    max_size: int = 1024,
    min_size: int = 64
) -> np.ndarray:
    """
    Resize ảnh về kích thước phù hợp.
    
    Args:
        image: Ảnh input
        max_size: Kích thước tối đa (cạnh lớn nhất)
        min_size: Kích thước tối thiểu
        
    Returns:
        Ảnh đã resize
    """
    h, w = image.shape[:2]
    
    # Nếu quá nhỏ, upscale
    if max(h, w) < min_size:
        scale = min_size / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Nếu quá lớn, downscale
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    return image


def encode_image_to_base64(
    image: np.ndarray,
    quality: int = 85,
    format: str = "jpg"
) -> str:
    """
    Encode ảnh thành base64 string.
    
    Args:
        image: Ảnh BGR
        quality: Chất lượng JPEG (0-100)
        format: "jpg" hoặc "png"
        
    Returns:
        Base64 encoded string
    """
    if format.lower() in ["jpg", "jpeg"]:
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, buffer = cv2.imencode(".jpg", image, encode_param)
    else:
        _, buffer = cv2.imencode(".png", image)
    
    return base64.b64encode(buffer).decode("utf-8")


def decode_base64_to_image(base64_str: str) -> np.ndarray:
    """
    Decode base64 string thành ảnh.
    
    Args:
        base64_str: Base64 encoded image string
        
    Returns:
        Ảnh BGR numpy array
    """
    img_bytes = base64.b64decode(base64_str)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return image


def prepare_image_for_llm(
    image: np.ndarray,
    max_size: int = 1024,
    quality: int = 85
) -> str:
    """
    Chuẩn bị ảnh để gửi cho LLM: resize và encode base64.
    
    Args:
        image: Ảnh BGR
        max_size: Kích thước tối đa
        quality: Chất lượng JPEG
        
    Returns:
        Base64 string sẵn sàng gửi API
    """
    resized = resize_image(image, max_size=max_size)
    return encode_image_to_base64(resized, quality=quality)


def get_image_data_url(
    image: np.ndarray,
    max_size: int = 1024,
    quality: int = 85
) -> str:
    """
    Tạo data URL cho ảnh (format dùng với OpenAI API).
    
    Args:
        image: Ảnh BGR
        max_size: Kích thước tối đa
        quality: Chất lượng JPEG
        
    Returns:
        Data URL string: "data:image/jpeg;base64,..."
    """
    base64_str = prepare_image_for_llm(image, max_size, quality)
    return f"data:image/jpeg;base64,{base64_str}"

