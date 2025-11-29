# Flood Safety Monitoring System - Example Usage

## Quick Start Guide / Hướng dẫn Nhanh

### 1. Installation / Cài đặt

```bash
cd flood_safety_pipeline
pip install -r requirements.txt
```

### 2. Set API Key / Thiết lập API Key

```bash
# Windows
set OPENAI_API_KEY=sk-your-key-here

# Linux/Mac
export OPENAI_API_KEY=sk-your-key-here
```

### 3. Run Examples / Chạy các ví dụ

#### Example 1: Test with Webcam (Mock LLM)

```bash
python main.py --source 0 --mock-llm
```

This will:
- Open your webcam
- Detect people using YOLO
- Use mock LLM (no API calls) for testing
- Show results in real-time window

#### Example 2: Process Video File

```bash
python main.py --source path/to/flood_video.mp4
```

#### Example 3: Real-time with LLM

```bash
python main.py --source 0
```

Make sure you have set OPENAI_API_KEY!

#### Example 4: RTSP Stream

```bash
python main.py --source "rtsp://camera_ip:port/stream"
```

---

## Testing Without Video / Test không cần Video

### Test Individual Modules

#### 1. Test YOLO Detector

```bash
python detector.py
```

#### 2. Test LLM Client

```bash
python llm_client.py
```

#### 3. Test Risk Logic

```bash
python risk_logic.py
```

#### 4. Test Video Utilities

```bash
cd utils
python video.py
```

---

## Configuration Examples / Ví dụ cấu hình

### High Performance (Fast but less accurate)

```python
# config.py
YOLO_MODEL = "yolov8n.pt"  # Smallest, fastest
YOLO_CONFIDENCE_THRESHOLD = 0.5
FRAME_SKIP = 2  # Process every 3rd frame
LLM_MODEL = "gpt-4o-mini"  # Faster, cheaper
```

### High Accuracy (Slower but more accurate)

```python
# config.py
YOLO_MODEL = "yolov8x.pt"  # Largest, most accurate
YOLO_CONFIDENCE_THRESHOLD = 0.3
FRAME_SKIP = 0  # Process all frames
LLM_MODEL = "gpt-4o"  # Most capable
```

### Balanced (Recommended)

```python
# config.py
YOLO_MODEL = "yolov8s.pt"  # Small, good balance
YOLO_CONFIDENCE_THRESHOLD = 0.4
FRAME_SKIP = 0
LLM_MODEL = "gpt-4o-mini"
```

---

## Sample Output / Kết quả mẫu

```
============================================================
FLOOD SAFETY MONITORING SYSTEM
HỆ THỐNG GIÁM SÁT AN TOÀN LŨ LỤT
============================================================

[1/5] Initializing Person Detector (YOLO)...
[PersonDetector] Loading YOLO model: yolov8n.pt
[PersonDetector] Model loaded successfully!

[2/5] Initializing LLM Client...
[LLMClient] Initialized with provider=openai, model=gpt-4o-mini

[3/5] Initializing Risk Decision Engine...

[4/5] Initializing Alert Manager...

[5/5] Initializing Video Stream...
[VideoStream] Opening source: 0
[VideoStream] Opened successfully:
  - Resolution: 1280x720
  - FPS: 30.00

============================================================
SYSTEM READY! / HỆ THỐNG SẴN SÀNG!
============================================================

Starting video processing...
Press ESC to exit / Nhấn ESC để thoát

[Frame 15] Detected 2 person(s)
  Person 0: SAFE (confidence: 0.92)
  Person 1: DANGER (confidence: 0.87)

[ALERT #1] 2024-11-29T14:30:45.123456
  Person ID: 1
  Risk: DANGER (Confidence: 0.87)
  Reason: Người đứng trong nước sâu tới đầu gối, nước chảy mạnh
  Alert image saved: alerts/alert_1_20241129_143045.jpg
```

---

## Command Line Arguments / Tham số dòng lệnh

```bash
python main.py [OPTIONS]

Options:
  --source, -s TEXT       Video source (default: 0)
  --mock-llm, -m          Use mock LLM (no API calls)
  --confidence, -c FLOAT  YOLO confidence threshold (default: 0.4)
  --no-display            Run without GUI window
  --debug                 Enable debug mode
  --help                  Show help message
```

---

## Expected API Costs / Chi phí API dự kiến

### OpenAI GPT-4o-mini (Recommended for hackathon)

- Input: $0.150 / 1M tokens
- Output: $0.600 / 1M tokens
- Image: ~$0.002 per image

**Estimated cost for 1 hour of real-time processing:**
- 30 FPS, 1 person detected per second
- ~3,600 images
- Cost: ~$7-10 USD/hour

### Tips to reduce costs:

1. Use mock LLM for testing
2. Process fewer frames (increase FRAME_SKIP)
3. Only call LLM for high-confidence detections
4. Cache results for similar scenarios

---

## Demo for Hackathon / Demo cho Hackathon

### Preparation / Chuẩn bị

1. **Prepare test videos:**
   - Video với người ở vùng an toàn (để test SAFE)
   - Video với người trong nước lũ (để test DANGER)
   - Video có nhiều người (để test tracking)

2. **Setup presentation:**
   - Slide giải thích kiến trúc
   - Video demo đã record sẵn
   - Live demo (có backup video nếu internet chập chờn)

3. **Prepare answers:**
   - Tại sao không dùng segmentation? → Nhanh hơn, đơn giản hơn, LLM xử lý tốt
   - Tại sao dùng LLM? → Hiểu context phức tạp, không cần train dataset lớn
   - Scalability? → Có thể cache, batch processing, optimize

### Live Demo Script

```bash
# 1. Start with mock LLM to show system works
python main.py --source test_video.mp4 --mock-llm

# 2. Show real LLM classification
python main.py --source test_video.mp4

# 3. Show webcam real-time
python main.py --source 0
```

---

## Troubleshooting Demo Day / Xử lý sự cố ngày Demo

### Issue: Internet không ổn định

**Solution:** Sử dụng --mock-llm hoặc pre-recorded video với results

### Issue: GPU không available

**Solution:** 
```python
# config.py
USE_GPU = False
```

### Issue: LLM quá chậm

**Solution:**
```python
# config.py
FRAME_SKIP = 5  # Process fewer frames
LLM_MODEL = "gpt-4o-mini"  # Faster model
```

### Issue: Không detect được người

**Solution:**
```python
# config.py
YOLO_CONFIDENCE_THRESHOLD = 0.3  # Lower threshold
```

---

## Good Luck! / Chúc may mắn!

Remember to emphasize:
- ✅ Real-time processing capability
- ✅ No need for training data
- ✅ Flexible and explainable (LLM provides reasons)
- ✅ Easy to deploy and scale
- ✅ Practical for disaster response

Nhấn mạnh:
- ✅ Xử lý thời gian thực
- ✅ Không cần training data
- ✅ Linh hoạt và có thể giải thích (LLM cung cấp lý do)
- ✅ Dễ triển khai và mở rộng
- ✅ Thực tế cho ứng phó thiên tai

