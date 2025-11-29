"""
Flood Safety Pipeline - Demo Script
====================================
Script demo để test nhanh các component của pipeline.
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))


def demo_detector():
    """Demo YOLO person detector với ảnh test"""
    print("\n" + "="*50)
    print("🔍 DEMO: Person Detector")
    print("="*50)
    
    from detector import PersonDetector
    
    # Tạo detector
    detector = PersonDetector(
        model_path="yolov8n.pt",
        confidence_threshold=0.4,
        device="cpu"  # Dùng CPU cho demo
    )
    
    # Tạo ảnh test (hoặc dùng ảnh thật)
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    test_image[:] = (100, 150, 100)  # Background xanh
    
    # Detect
    detections = detector.detect(test_image)
    print(f"Found {len(detections)} persons")
    
    for det in detections:
        print(f"  - Bbox: {det.bbox}, Conf: {det.confidence:.2f}")
    
    return detector


def demo_crop():
    """Demo crop với context mở rộng"""
    print("\n" + "="*50)
    print("✂️ DEMO: Image Cropping")
    print("="*50)
    
    from utils.image import (
        crop_person_region, 
        crop_person_region_with_ground,
        encode_image_to_base64
    )
    
    # Tạo ảnh test
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    bbox = [200, 100, 300, 400]  # Giả lập bbox người
    
    # Crop thường
    crop1, ex_bbox1 = crop_person_region(test_image, bbox, scale=1.4)
    print(f"Normal crop: {crop1.shape}, expanded bbox: {ex_bbox1}")
    
    # Crop với nhiều context phía dưới
    crop2, ex_bbox2 = crop_person_region_with_ground(
        test_image, bbox,
        horizontal_scale=1.3,
        top_scale=1.1,
        bottom_scale=1.5
    )
    print(f"Ground-focused crop: {crop2.shape}, expanded bbox: {ex_bbox2}")
    
    # Encode base64
    base64_str = encode_image_to_base64(crop1)
    print(f"Base64 length: {len(base64_str)} chars")


def demo_mock_classifier():
    """Demo mock LLM classifier"""
    print("\n" + "="*50)
    print("🤖 DEMO: Mock LLM Classifier")
    print("="*50)
    
    from llm_client import MockFloodRiskClassifier
    
    # Các mode khác nhau
    modes = ["random", "always_danger", "always_safe", "color_based"]
    
    for mode in modes:
        classifier = MockFloodRiskClassifier(mode=mode)
        
        # Tạo ảnh test
        test_image = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        
        result = classifier.classify(test_image)
        print(f"\n  Mode '{mode}':")
        print(f"    Risk: {result.risk}")
        print(f"    Confidence: {result.confidence:.2f}")
        print(f"    Reason: {result.reason}")


def demo_visualization():
    """Demo visualization functions"""
    print("\n" + "="*50)
    print("🎨 DEMO: Visualization")
    print("="*50)
    
    from utils.vis import draw_bbox, draw_detections, draw_risk_overlay
    
    # Tạo ảnh test
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    test_image[:] = (50, 50, 50)  # Dark background
    
    # Giả lập detections
    detections = [
        {
            "bbox": [50, 100, 150, 350],
            "risk": "DANGER",
            "confidence": 0.85,
            "reason": "Người trong nước lũ"
        },
        {
            "bbox": [200, 150, 280, 320],
            "risk": "SAFE",
            "confidence": 0.92,
            "reason": "Đứng trên cao"
        },
        {
            "bbox": [400, 100, 500, 400],
            "risk": "UNKNOWN",
            "confidence": 0.45,
            "reason": "Ảnh không rõ"
        }
    ]
    
    # Vẽ
    result = draw_risk_overlay(test_image, detections, show_stats=True)
    
    print(f"Output image shape: {result.shape}")
    print("Detections visualized with color coding:")
    for det in detections:
        print(f"  - {det['risk']}: {det['reason']}")
    
    # Có thể save để xem
    cv2.imwrite("demo_visualization.jpg", result)
    print("\nSaved demo image to: demo_visualization.jpg")


def demo_video_source():
    """Demo video source"""
    print("\n" + "="*50)
    print("📹 DEMO: Video Source")
    print("="*50)
    
    from utils.video import VideoSource
    
    # Thử webcam
    print("\nTrying to open webcam (index 0)...")
    try:
        video = VideoSource(0)
        print(f"  Resolution: {video.width}x{video.height}")
        print(f"  FPS: {video.fps}")
        
        # Đọc 5 frame
        for i, (frame_num, frame) in enumerate(video):
            print(f"  Frame {frame_num}: shape={frame.shape}")
            if i >= 4:
                break
        
        video.release()
        
    except Exception as e:
        print(f"  Could not open webcam: {e}")
        print("  This is expected if no camera is connected")


def demo_full_pipeline_mock():
    """Demo full pipeline với mock classifier"""
    print("\n" + "="*50)
    print("🌊 DEMO: Full Pipeline (Mock Mode)")
    print("="*50)
    
    from config import PipelineConfig
    from detector import PersonDetector
    from llm_client import MockFloodRiskClassifier
    from utils.image import crop_person_region_with_ground
    from utils.vis import draw_risk_overlay
    
    # Setup
    config = PipelineConfig()
    config.yolo.device = "cpu"
    
    detector = PersonDetector(
        model_path="yolov8n.pt",
        device="cpu"
    )
    
    classifier = MockFloodRiskClassifier(mode="color_based")
    
    # Tạo ảnh test giả lập cảnh lũ
    # Gradient từ xanh (trên) sang nâu (dưới) để giả lập nước
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    for y in range(480):
        ratio = y / 480
        # Nửa trên: xám (bầu trời)
        if ratio < 0.4:
            test_image[y] = [100, 100, 100]
        # Nửa dưới: nâu (nước lũ)
        else:
            brown = int(100 + 80 * (ratio - 0.4))
            test_image[y] = [50, brown, brown + 50]
    
    # Giả lập bbox người (vì không có người thật trong ảnh test)
    fake_bbox = [250, 150, 350, 400]
    
    # Crop
    crop, ex_bbox = crop_person_region_with_ground(
        test_image, fake_bbox
    )
    
    # Classify
    result = classifier.classify(crop)
    
    # Create detection info
    detection = {
        "bbox": ex_bbox,
        "risk": result.risk,
        "confidence": result.confidence,
        "reason": result.reason
    }
    
    # Visualize
    output = draw_risk_overlay(test_image, [detection])
    
    print(f"\nResult:")
    print(f"  Risk: {result.risk}")
    print(f"  Confidence: {result.confidence:.2f}")
    print(f"  Reason: {result.reason}")
    
    cv2.imwrite("demo_pipeline.jpg", output)
    print("\nSaved output to: demo_pipeline.jpg")


def main():
    """Run all demos"""
    print("\n" + "="*60)
    print("🌊 FLOOD SAFETY PIPELINE - COMPONENT DEMOS")
    print("="*60)
    
    try:
        # Demo từng component
        demo_crop()
        demo_mock_classifier()
        demo_visualization()
        
        # Demo detector (cần download model)
        print("\n⏳ Downloading YOLO model if needed...")
        demo_detector()
        
        # Demo full pipeline
        demo_full_pipeline_mock()
        
        print("\n" + "="*60)
        print("✅ ALL DEMOS COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\nNext steps:")
        print("1. Set OPENAI_API_KEY environment variable")
        print("2. Run: python main.py --source your_video.mp4")
        print("3. Or test with: python main.py --source 0 --mock")
        
    except Exception as e:
        print(f"\n❌ Demo error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

