"""
Flood Safety Pipeline - Main Entry Point
=========================================
Pipeline chính phát hiện người trong vùng lũ nguy hiểm.

Usage:
    python main.py --source video.mp4
    python main.py --source 0  # webcam
    python main.py --source rtsp://...
    python main.py --source video.mp4 --mock  # test không cần API
"""

import os
import sys
import cv2
import time
import argparse
from pathlib import Path
from typing import Optional, List, Tuple

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config import PipelineConfig, load_config_from_env
from detector import PersonDetector, create_detector_from_config
from llm_client import FloodRiskClassifier, MockFloodRiskClassifier, create_classifier_from_config
from risk_logic import (
    PersonRiskInfo, FrameResult, RiskDecisionEngine, AlertManager, ResultLogger,
    create_risk_engine_from_config, create_alert_manager_from_config
)
from utils.image import crop_person_region, crop_person_region_with_ground
from utils.video import VideoSource, VideoWriter, create_video_source
from utils.vis import draw_risk_overlay, add_timestamp, create_dashboard_frame


class FloodSafetyPipeline:
    """
    Pipeline chính để phát hiện người trong vùng lũ nguy hiểm.
    
    Flow:
    1. Đọc frame từ video/stream
    2. Detect người bằng YOLO
    3. Crop vùng người + context
    4. Gọi LLM để phân loại risk
    5. Visualize và alert nếu cần
    """
    
    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        mock_llm: bool = False
    ):
        """
        Khởi tạo pipeline.
        
        Args:
            config: PipelineConfig object (None = dùng default)
            mock_llm: Sử dụng mock LLM (không cần API key)
        """
        self.config = config or PipelineConfig()
        self.mock_llm = mock_llm
        
        # Initialize components
        print("\n" + "="*60)
        print("🌊 FLOOD SAFETY DETECTION PIPELINE")
        print("="*60 + "\n")
        
        print("[Pipeline] Initializing components...")
        
        # YOLO detector
        self.detector = create_detector_from_config(self.config)
        
        # LLM classifier
        self.classifier = create_classifier_from_config(self.config, mock=mock_llm)
        
        # Risk decision engine
        self.risk_engine = create_risk_engine_from_config(self.config)
        
        # Alert manager
        self.alert_manager = create_alert_manager_from_config(self.config)
        
        # Result logger
        self.logger = ResultLogger(log_all=self.config.debug)
        
        print("[Pipeline] Initialization complete!\n")
    
    def process_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp: float = 0.0
    ) -> Tuple[np.ndarray, FrameResult]:
        """
        Xử lý một frame.
        
        Args:
            frame: Frame BGR
            frame_number: Số thứ tự frame
            timestamp: Timestamp của frame
            
        Returns:
            (annotated_frame, frame_result)
        """
        start_time = time.time()
        
        # 1. Detect người
        detections = self.detector.detect(frame)
        
        persons_info: List[PersonRiskInfo] = []
        crops_for_dashboard: List[Tuple[np.ndarray, dict]] = []
        
        # 2. Xử lý từng detection
        for idx, det in enumerate(detections):
            bbox = det.bbox
            
            # 3. Crop với context (nhiều hơn phía dưới để thấy nước)
            crop, expanded_bbox = crop_person_region_with_ground(
                frame, bbox,
                horizontal_scale=1.3,
                top_scale=1.1,
                bottom_scale=1.5
            )
            
            # 4. Gọi LLM phân loại
            risk_result = self.classifier.classify(crop)
            
            # 5. Tạo PersonRiskInfo
            person_info = PersonRiskInfo(
                person_id=idx + 1,
                bbox=bbox,
                expanded_bbox=expanded_bbox,
                detection_confidence=det.confidence,
                risk=risk_result.risk,
                risk_confidence=risk_result.confidence,
                reason=risk_result.reason,
                frame_number=frame_number,
                timestamp=timestamp
            )
            
            persons_info.append(person_info)
            crops_for_dashboard.append((crop, person_info.to_dict()))
            
            # 6. Check và gửi alert
            if self.risk_engine.should_alert(person_info):
                self.alert_manager.send_alert(person_info, frame, crop)
        
        # Tính processing time
        processing_time = time.time() - start_time
        
        # Tạo frame result
        frame_result = FrameResult(
            frame_number=frame_number,
            timestamp=timestamp,
            persons=persons_info,
            processing_time=processing_time
        )
        
        # Log
        self.logger.log(frame_result)
        
        # 7. Visualize
        annotated = draw_risk_overlay(
            frame,
            [p.to_dict() for p in persons_info],
            show_stats=True
        )
        annotated = add_timestamp(annotated)
        
        # Thêm dashboard nếu có crops
        if crops_for_dashboard and self.config.debug:
            annotated = create_dashboard_frame(
                annotated, crops_for_dashboard,
                max_crops=4, crop_size=120
            )
        
        return annotated, frame_result
    
    def run(
        self,
        source: str = "0",
        output_path: Optional[str] = None,
        show_display: bool = True,
        frame_skip: int = 1,
        max_frames: Optional[int] = None
    ):
        """
        Chạy pipeline trên video/stream.
        
        Args:
            source: Video file, camera index, hoặc RTSP URL
            output_path: Đường dẫn lưu video output (None = không lưu)
            show_display: Hiển thị cửa sổ video
            frame_skip: Xử lý mỗi N frame
            max_frames: Số frame tối đa xử lý (None = tất cả)
        """
        # Parse source
        if source.isdigit():
            source = int(source)
        
        print(f"[Pipeline] Opening source: {source}")
        
        # Open video source
        video = create_video_source(
            source,
            resize_width=self.config.video.resize_width,
            max_fps=self.config.video.max_fps
        )
        
        # Setup video writer
        writer = None
        if output_path:
            writer = VideoWriter(
                output_path,
                fps=video.fps,
                width=video.width,
                height=video.height
            )
        
        print(f"[Pipeline] Starting processing (frame_skip={frame_skip})...")
        print("[Pipeline] Press 'q' or ESC to quit\n")
        
        frame_count = 0
        processed_count = 0
        total_processing_time = 0
        
        try:
            for frame_num, frame in video:
                frame_count += 1
                
                # Skip frames
                if frame_count % frame_skip != 0:
                    continue
                
                # Process frame
                timestamp = frame_num / video.fps
                annotated, result = self.process_frame(frame, frame_num, timestamp)
                processed_count += 1
                total_processing_time += result.processing_time
                
                # Show stats
                if self.config.verbose and processed_count % 10 == 0:
                    avg_time = total_processing_time / processed_count
                    fps = 1.0 / avg_time if avg_time > 0 else 0
                    print(f"[Pipeline] Frame {frame_num}: "
                          f"{len(result.persons)} persons, "
                          f"{result.danger_count} danger, "
                          f"FPS: {fps:.1f}")
                
                # Write output
                if writer:
                    writer.write(annotated)
                
                # Display
                if show_display:
                    cv2.imshow("Flood Safety Monitor", annotated)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:  # q or ESC
                        print("\n[Pipeline] User requested quit")
                        break
                
                # Check max frames
                if max_frames and processed_count >= max_frames:
                    print(f"\n[Pipeline] Reached max frames: {max_frames}")
                    break
                    
        except KeyboardInterrupt:
            print("\n[Pipeline] Interrupted by user")
        
        finally:
            # Cleanup
            video.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            
            # Print summary
            print("\n" + "="*60)
            print("📊 PROCESSING SUMMARY")
            print("="*60)
            print(f"Total frames: {frame_count}")
            print(f"Processed frames: {processed_count}")
            if processed_count > 0:
                avg_time = total_processing_time / processed_count
                print(f"Average processing time: {avg_time*1000:.1f} ms/frame")
                print(f"Average FPS: {1.0/avg_time:.1f}")
            print(f"Total alerts: {self.alert_manager.alert_count}")
            print("="*60 + "\n")
            
            # Export log summary
            summary = self.logger.export_summary("processing_summary.json")
            if "error" not in summary:
                print(f"[Pipeline] Summary saved to processing_summary.json")


def main():
    """Entry point"""
    parser = argparse.ArgumentParser(
        description="Flood Safety Detection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --source video.mp4
  python main.py --source 0 --mock
  python main.py --source rtsp://192.168.1.1:554/stream --output output.mp4
  python main.py --source video.mp4 --frame-skip 5 --no-display
        """
    )
    
    parser.add_argument(
        "--source", "-s",
        default="0",
        help="Video source: file path, camera index (0,1,..), or RTSP URL"
    )
    
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output video file path"
    )
    
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock LLM (no API key needed, for testing)"
    )
    
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=1,
        help="Process every N frames (default: 1)"
    )
    
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames to process"
    )
    
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Don't show video window"
    )
    
    parser.add_argument(
        "--yolo-model",
        default="yolov8n.pt",
        help="YOLO model path/name (default: yolov8n.pt)"
    )
    
    parser.add_argument(
        "--yolo-conf",
        type=float,
        default=0.4,
        help="YOLO confidence threshold (default: 0.4)"
    )
    
    parser.add_argument(
        "--llm-model",
        default="gpt-4o-mini",
        help="LLM model name (default: gpt-4o-mini)"
    )
    
    parser.add_argument(
        "--danger-threshold",
        type=float,
        default=0.6,
        help="Danger confidence threshold (default: 0.6)"
    )
    
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode (show crops, log all frames)"
    )
    
    args = parser.parse_args()
    
    # Load config
    config = load_config_from_env()
    
    # Apply CLI args
    config.yolo.model_path = args.yolo_model
    config.yolo.confidence_threshold = args.yolo_conf
    config.llm.model = args.llm_model
    config.risk.danger_confidence_threshold = args.danger_threshold
    config.debug = args.debug
    config.video.frame_skip = args.frame_skip
    
    # Check API key if not mock
    if not args.mock and not config.llm.api_key:
        print("⚠️  WARNING: OPENAI_API_KEY not set!")
        print("   Set it with: export OPENAI_API_KEY=your-key")
        print("   Or use --mock flag for testing without API")
        print()
        
        response = input("Continue with mock mode? [y/N]: ")
        if response.lower() != 'y':
            sys.exit(1)
        args.mock = True
    
    # Create and run pipeline
    pipeline = FloodSafetyPipeline(config=config, mock_llm=args.mock)
    
    pipeline.run(
        source=args.source,
        output_path=args.output,
        show_display=not args.no_display,
        frame_skip=args.frame_skip,
        max_frames=args.max_frames
    )


if __name__ == "__main__":
    import numpy as np  # Needed for type hints
    main()

