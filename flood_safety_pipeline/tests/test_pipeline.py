"""
Test suite for Flood Safety Monitoring System
Basic unit tests for each module
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from detector import PersonDetector, expand_bbox, crop_person_region
from llm_client import MockLLMClient
from risk_logic import RiskDecisionEngine, AlertManager
from utils.image import encode_image_to_base64, resize_image, crop_region
from utils.video import FPSCounter


class TestPersonDetector:
    """Test YOLO person detector"""
    
    def test_initialization(self):
        """Test detector initialization"""
        detector = PersonDetector()
        assert detector.model is not None
        assert detector.conf_threshold == config.YOLO_CONFIDENCE_THRESHOLD
    
    def test_detect_persons_empty_frame(self):
        """Test detection on empty frame"""
        detector = PersonDetector()
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        detections = detector.detect_persons(frame)
        assert isinstance(detections, list)


class TestBboxOperations:
    """Test bounding box operations"""
    
    def test_expand_bbox(self):
        """Test bbox expansion"""
        bbox = [100, 100, 200, 200]
        expanded = expand_bbox(bbox, 1.5, 640, 480)
        
        assert len(expanded) == 4
        assert expanded[0] <= bbox[0]  # x1 should be smaller
        assert expanded[1] <= bbox[1]  # y1 should be smaller
        assert expanded[2] >= bbox[2]  # x2 should be larger
        assert expanded[3] >= bbox[3]  # y3 should be larger
    
    def test_expand_bbox_boundary(self):
        """Test bbox expansion at image boundary"""
        bbox = [0, 0, 100, 100]
        expanded = expand_bbox(bbox, 2.0, 640, 480)
        
        assert expanded[0] >= 0  # Should not go below 0
        assert expanded[1] >= 0
        assert expanded[2] < 640  # Should not exceed image width
        assert expanded[3] < 480  # Should not exceed image height


class TestLLMClient:
    """Test LLM client"""
    
    def test_mock_llm(self):
        """Test mock LLM client"""
        client = MockLLMClient()
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        
        result = client.classify_flood_risk(test_img)
        
        assert "risk" in result
        assert "confidence" in result
        assert "reason" in result
        assert result["risk"] in ["DANGER", "SAFE", "UNKNOWN"]
        assert 0.0 <= result["confidence"] <= 1.0


class TestRiskLogic:
    """Test risk decision engine"""
    
    def test_decision_engine_initialization(self):
        """Test engine initialization"""
        engine = RiskDecisionEngine()
        assert engine.confidence_threshold == config.RISK_CONFIDENCE_THRESHOLD
    
    def test_is_dangerous(self):
        """Test danger detection"""
        engine = RiskDecisionEngine()
        
        # Test dangerous case
        risk_dangerous = {"risk": "DANGER", "confidence": 0.9}
        assert engine.is_dangerous(risk_dangerous) == True
        
        # Test safe case
        risk_safe = {"risk": "SAFE", "confidence": 0.9}
        assert engine.is_dangerous(risk_safe) == False
        
        # Test low confidence danger
        risk_low_conf = {"risk": "DANGER", "confidence": 0.3}
        assert engine.is_dangerous(risk_low_conf) == False
    
    def test_process_detection(self):
        """Test detection processing"""
        engine = RiskDecisionEngine()
        risk = {"risk": "DANGER", "confidence": 0.9, "reason": "Test"}
        
        decision = engine.process_detection(1, risk)
        
        assert "person_id" in decision
        assert "risk" in decision
        assert "is_dangerous" in decision
        assert decision["person_id"] == 1
    
    def test_statistics(self):
        """Test statistics tracking"""
        engine = RiskDecisionEngine()
        
        # Process some detections
        engine.process_detection(1, {"risk": "DANGER", "confidence": 0.9, "reason": "Test"})
        engine.process_detection(2, {"risk": "SAFE", "confidence": 0.9, "reason": "Test"})
        engine.process_detection(3, {"risk": "UNKNOWN", "confidence": 0.5, "reason": "Test"})
        
        stats = engine.get_stats()
        
        assert stats["total_detections"] == 3
        assert stats["danger_count"] == 1
        assert stats["safe_count"] == 1
        assert stats["unknown_count"] == 1


class TestAlertManager:
    """Test alert manager"""
    
    def test_initialization(self):
        """Test alert manager initialization"""
        manager = AlertManager(save_alerts=False)
        assert manager.alert_count == 0
    
    def test_trigger_alert(self):
        """Test alert triggering"""
        manager = AlertManager(save_alerts=False)
        
        decision = {
            "person_id": 1,
            "risk": "DANGER",
            "confidence": 0.9,
            "reason": "Test alert",
            "timestamp": "2024-01-01T00:00:00"
        }
        
        manager.trigger_alert(decision, None, [100, 100, 200, 200])
        
        assert manager.get_alert_count() == 1
        recent = manager.get_recent_alerts(1)
        assert len(recent) == 1
        assert recent[0]["person_id"] == 1


class TestImageUtils:
    """Test image utilities"""
    
    def test_encode_decode(self):
        """Test image encoding to base64"""
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        encoded = encode_image_to_base64(img)
        
        assert isinstance(encoded, str)
        assert len(encoded) > 0
    
    def test_resize_image(self):
        """Test image resizing"""
        img = np.zeros((1000, 1000, 3), dtype=np.uint8)
        resized = resize_image(img, max_size=500)
        
        assert max(resized.shape[:2]) <= 500
    
    def test_crop_region(self):
        """Test region cropping"""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        bbox = (100, 100, 300, 300)
        
        cropped = crop_region(img, bbox)
        
        assert cropped.shape[0] == 200  # height
        assert cropped.shape[1] == 200  # width


class TestVideoUtils:
    """Test video utilities"""
    
    def test_fps_counter(self):
        """Test FPS counter"""
        import time
        
        counter = FPSCounter(avg_over=5)
        
        # Simulate some frames
        for _ in range(10):
            counter.update()
            time.sleep(0.01)
        
        fps = counter.get_fps()
        assert fps > 0
        assert fps < 200  # Should be reasonable


def test_config():
    """Test configuration"""
    assert hasattr(config, 'YOLO_MODEL')
    assert hasattr(config, 'LLM_PROVIDER')
    assert hasattr(config, 'RISK_CONFIDENCE_THRESHOLD')
    assert 0.0 <= config.RISK_CONFIDENCE_THRESHOLD <= 1.0


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "--tb=short"])

