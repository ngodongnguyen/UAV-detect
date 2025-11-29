# 🌊 Flood Safety Detection Pipeline

Hệ thống phát hiện người trong vùng lũ nguy hiểm sử dụng **YOLO** và **LLM đa modal** (GPT-4 Vision).

## 📋 Tổng quan

Pipeline hoạt động theo các bước:

```
Video/Camera → YOLO Person Detection → Crop + Context → LLM Vision Analysis → Risk Decision → Alert
```

1. **Video Ingestion**: Đọc frame từ file video, webcam, hoặc RTSP stream
2. **Person Detection**: Sử dụng YOLOv8/v11 để phát hiện người
3. **Region Cropping**: Mở rộng bounding box để lấy context (nước xung quanh)
4. **LLM Classification**: Gọi GPT-4 Vision để đánh giá mức độ nguy hiểm
5. **Alert & Visualization**: Cảnh báo và hiển thị kết quả

## 🚀 Cài đặt

```bash
# Clone project
cd flood_safety_pipeline

# Tạo virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc: venv\Scripts\activate  # Windows

# Cài dependencies
pip install -r requirements.txt

# Set API key
export OPENAI_API_KEY=your-api-key-here
# hoặc Windows: set OPENAI_API_KEY=your-api-key-here
```

## 💻 Sử dụng

### Cơ bản

```bash
# Xử lý video file
python main.py --source flood_video.mp4

# Sử dụng webcam
python main.py --source 0

# RTSP stream
python main.py --source rtsp://192.168.1.100:554/stream

# Test mode (không cần API key)
python main.py --source video.mp4 --mock
```

### Tùy chọn nâng cao

```bash
python main.py \
    --source video.mp4 \
    --output output.mp4 \           # Lưu video kết quả
    --frame-skip 5 \                # Xử lý mỗi 5 frame (giảm tải API)
    --yolo-model yolov8s.pt \       # Model YOLO lớn hơn
    --yolo-conf 0.5 \               # Ngưỡng confidence YOLO
    --llm-model gpt-4o \            # Model LLM
    --danger-threshold 0.7 \        # Ngưỡng danger
    --debug                         # Chế độ debug
```

### Tham số

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `--source` | `0` | Video file, camera index, hoặc RTSP URL |
| `--output` | None | Đường dẫn lưu video output |
| `--mock` | False | Dùng mock LLM (không cần API) |
| `--frame-skip` | 1 | Xử lý mỗi N frame |
| `--max-frames` | None | Số frame tối đa xử lý |
| `--no-display` | False | Không hiển thị video |
| `--yolo-model` | `yolov8n.pt` | Model YOLO |
| `--yolo-conf` | 0.4 | Ngưỡng confidence YOLO |
| `--llm-model` | `gpt-4o-mini` | Model LLM |
| `--danger-threshold` | 0.6 | Ngưỡng confidence nguy hiểm |
| `--debug` | False | Chế độ debug |

## 📁 Cấu trúc thư mục

```
flood_safety_pipeline/
├── main.py              # Entry point chính
├── config.py            # Cấu hình pipeline
├── detector.py          # YOLO person detector
├── llm_client.py        # LLM Vision API client
├── risk_logic.py        # Logic đánh giá nguy hiểm
├── utils/
│   ├── __init__.py
│   ├── image.py         # Xử lý ảnh: crop, resize, encode
│   ├── video.py         # Đọc/ghi video
│   └── vis.py           # Visualization
├── requirements.txt
└── README.md
```

## 🎨 Màu sắc hiển thị

- 🔴 **Đỏ (DANGER)**: Người đang trong vùng nước nguy hiểm
- 🟡 **Vàng (UNKNOWN)**: Không chắc chắn
- 🟢 **Xanh (SAFE)**: An toàn

## ⚙️ Cấu hình

Có thể cấu hình qua environment variables:

```bash
export YOLO_MODEL=yolov8s.pt
export YOLO_CONFIDENCE=0.5
export YOLO_DEVICE=cuda
export LLM_MODEL=gpt-4o
export DANGER_THRESHOLD=0.7
export FRAME_SKIP=3
```

Hoặc sửa trực tiếp trong `config.py`.

## 📊 Output

### Console logs

```
[Pipeline] Frame 100: 3 persons, 1 danger, FPS: 2.5

==================================================
🚨 FLOOD DANGER ALERT #1
==================================================
Person ID: 2
Risk: DANGER (confidence: 85%)
Reason: Người đứng trong nước đục cao tới đầu gối, dòng chảy mạnh
Frame: 100
==================================================
```

### Saved files

- `danger_captures/` - Ảnh các frame có nguy hiểm
- `results.jsonl` - Log kết quả dạng JSON Lines
- `processing_summary.json` - Thống kê tổng hợp

### JSON Output Format

```json
{
  "frame_number": 100,
  "timestamp": 3.33,
  "total_persons": 3,
  "danger_count": 1,
  "safe_count": 2,
  "persons": [
    {
      "person_id": 1,
      "bbox": [100, 200, 250, 500],
      "risk": "DANGER",
      "confidence": 0.85,
      "reason": "Người đứng trong nước cao tới đầu gối"
    }
  ]
}
```

## 🔧 Mở rộng

### Thêm webhook alert

```python
# Trong config hoặc command line
config.alert.webhook_url = "https://your-server.com/flood-alert"
```

### Custom prompt

Sửa `SYSTEM_PROMPT_VI` và `USER_PROMPT_VI` trong `llm_client.py`.

### Sử dụng LLM khác

```python
# Ví dụ: dùng local LLM qua Ollama
config.llm.base_url = "http://localhost:11434/v1"
config.llm.model = "llava:13b"
```

## 🎯 Use Cases

1. **Drone bay trên vùng lũ** → Real-time highlight người cần cứu
2. **Camera giám sát cầu/đập** → Cảnh báo người đi vào vùng nguy hiểm
3. **CCTV đường phố** → Phát hiện người mắc kẹt trong nước lũ
4. **Xe cứu hộ** → Camera hỗ trợ tìm kiếm nạn nhân

## 📝 Tiêu chí đánh giá nguy hiểm

### DANGER (Nguy hiểm)
- Nước sâu tới đầu gối trở lên
- Dòng nước chảy mạnh, có sóng, xoáy
- Người bị ngã, trượt, bị cuốn
- Gần vực, mép cầu, cống thoát nước
- Có xe cộ, vật nặng trong nước gần người

### SAFE (An toàn)
- Đứng trên vùng khô ráo
- Trên cao: nóc nhà, cầu, bờ tường
- Nước ở xa, không tiếp xúc với người

### UNKNOWN (Không chắc)
- Ảnh quá mờ, tối, bị che khuất
- Không rõ có nước hay không

## ⚡ Performance Tips

1. **Giảm tải API**: Dùng `--frame-skip 5` để xử lý mỗi 5 frame
2. **Model nhẹ**: Dùng `yolov8n.pt` cho tốc độ, `yolov8m.pt` cho accuracy
3. **GPU**: Đảm bảo CUDA được cài đặt cho YOLO
4. **Batch processing**: Với video offline, có thể tăng frame-skip lên 10-30

## 📄 License

MIT License

## 🤝 Contributing

Pull requests welcome! Vui lòng tạo issue trước khi submit PR lớn.

