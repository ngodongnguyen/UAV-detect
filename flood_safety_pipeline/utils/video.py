"""
Flood Safety Pipeline - Video Utilities
=======================================
Các hàm đọc video/stream và ghi video output.
"""

import cv2
import time
import numpy as np
from typing import Optional, Iterator, Tuple, Union
from pathlib import Path


class VideoSource:
    """
    Class để đọc video từ nhiều nguồn:
    - File video (.mp4, .avi, ...)
    - Webcam (device index: 0, 1, ...)
    - RTSP/HTTP stream
    """
    
    def __init__(
        self,
        source: Union[str, int],
        resize_width: Optional[int] = None,
        max_fps: Optional[int] = None,
        loop: bool = False
    ):
        """
        Khởi tạo video source.
        
        Args:
            source: Đường dẫn file, URL stream, hoặc device index
            resize_width: Resize frame về width này (giữ tỷ lệ)
            max_fps: Giới hạn FPS (None = không giới hạn)
            loop: Lặp lại video khi hết (chỉ cho file)
        """
        self.source = source
        self.resize_width = resize_width
        self.max_fps = max_fps
        self.loop = loop
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.frame_count = 0
        self.last_frame_time = 0
        self.min_frame_interval = 1.0 / max_fps if max_fps else 0
        
        self._open()
    
    def _open(self):
        """Mở video source"""
        self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            raise ValueError(f"Không thể mở video source: {self.source}")
        
        # Lấy thông tin video
        self._fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self._width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"[VideoSource] Opened: {self.source}")
        print(f"[VideoSource] Resolution: {self._width}x{self._height}, FPS: {self._fps:.1f}")
        if self._total_frames > 0:
            print(f"[VideoSource] Total frames: {self._total_frames}")
    
    @property
    def fps(self) -> float:
        return self._fps
    
    @property
    def width(self) -> int:
        if self.resize_width:
            return self.resize_width
        return self._width
    
    @property
    def height(self) -> int:
        if self.resize_width:
            scale = self.resize_width / self._width
            return int(self._height * scale)
        return self._height
    
    @property
    def total_frames(self) -> int:
        return self._total_frames
    
    @property
    def is_file(self) -> bool:
        return isinstance(self.source, str) and not self.source.startswith(("rtsp://", "http://", "https://"))
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Đọc một frame.
        
        Returns:
            (success, frame) - frame là None nếu không đọc được
        """
        if self.cap is None:
            return False, None
        
        # Rate limiting
        if self.min_frame_interval > 0:
            elapsed = time.time() - self.last_frame_time
            if elapsed < self.min_frame_interval:
                time.sleep(self.min_frame_interval - elapsed)
        
        ret, frame = self.cap.read()
        
        if not ret:
            if self.loop and self.is_file:
                # Rewind video
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
            
            if not ret:
                return False, None
        
        self.frame_count += 1
        self.last_frame_time = time.time()
        
        # Resize nếu cần
        if self.resize_width and frame is not None:
            scale = self.resize_width / frame.shape[1]
            new_height = int(frame.shape[0] * scale)
            frame = cv2.resize(frame, (self.resize_width, new_height))
        
        return True, frame
    
    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        """Iterator qua các frame"""
        while True:
            ret, frame = self.read()
            if not ret:
                break
            yield self.frame_count, frame
    
    def skip_frames(self, n: int):
        """Bỏ qua n frames"""
        if self.cap and self.is_file:
            current_pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos + n)
    
    def seek(self, frame_number: int):
        """Nhảy đến frame cụ thể (chỉ với file)"""
        if self.cap and self.is_file:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    
    def release(self):
        """Giải phóng resource"""
        if self.cap:
            self.cap.release()
            self.cap = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.release()


class VideoWriter:
    """Class để ghi video output"""
    
    def __init__(
        self,
        output_path: str,
        fps: float,
        width: int,
        height: int,
        codec: str = "mp4v"
    ):
        """
        Khởi tạo video writer.
        
        Args:
            output_path: Đường dẫn file output
            fps: FPS của video
            width, height: Kích thước frame
            codec: FourCC codec (mp4v, XVID, H264, ...)
        """
        self.output_path = output_path
        self.fps = fps
        self.width = width
        self.height = height
        
        # Tạo thư mục nếu cần
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.writer = cv2.VideoWriter(
            output_path, fourcc, fps, (width, height)
        )
        
        self.frame_count = 0
        print(f"[VideoWriter] Output: {output_path} ({width}x{height} @ {fps:.1f}fps)")
    
    def write(self, frame: np.ndarray):
        """Ghi một frame"""
        # Resize nếu kích thước không khớp
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        
        self.writer.write(frame)
        self.frame_count += 1
    
    def release(self):
        """Đóng file"""
        if self.writer:
            self.writer.release()
            print(f"[VideoWriter] Saved {self.frame_count} frames to {self.output_path}")
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.release()


def create_video_source(
    source: Union[str, int] = 0,
    resize_width: Optional[int] = None,
    max_fps: Optional[int] = None,
    loop: bool = False
) -> VideoSource:
    """
    Factory function để tạo VideoSource.
    
    Args:
        source: File path, URL, hoặc camera index
        resize_width: Resize width
        max_fps: Max FPS limit
        loop: Lặp lại video
        
    Returns:
        VideoSource instance
    """
    return VideoSource(
        source=source,
        resize_width=resize_width,
        max_fps=max_fps,
        loop=loop
    )


def capture_frames_at_interval(
    source: Union[str, int],
    interval_seconds: float = 1.0,
    max_frames: Optional[int] = None
) -> Iterator[Tuple[int, float, np.ndarray]]:
    """
    Generator lấy frame theo khoảng thời gian.
    
    Args:
        source: Video source
        interval_seconds: Khoảng cách giữa các frame (giây)
        max_frames: Số frame tối đa cần lấy
        
    Yields:
        (frame_number, timestamp, frame)
    """
    video = VideoSource(source)
    fps = video.fps
    frame_interval = int(fps * interval_seconds)
    
    count = 0
    try:
        for frame_num, frame in video:
            if frame_num % frame_interval == 0:
                timestamp = frame_num / fps
                yield frame_num, timestamp, frame
                count += 1
                
                if max_frames and count >= max_frames:
                    break
    finally:
        video.release()

