"""
Flood Safety Pipeline - LLM Vision Client
==========================================
Module gọi LLM đa modal để phân loại nguy hiểm lũ lụt.
"""

import json
import re
import cv2
import numpy as np
from typing import Dict, Any, Optional
from dataclasses import dataclass

from utils.image import prepare_image_for_llm, get_image_data_url


@dataclass
class RiskResult:
    """Kết quả phân loại từ LLM"""
    risk: str  # "DANGER" | "SAFE" | "UNKNOWN"
    confidence: float  # 0.0 - 1.0
    reason: str  # Mô tả chi tiết
    raw_response: str = ""  # Response gốc từ LLM
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "risk": self.risk,
            "confidence": self.confidence,
            "reason": self.reason
        }
    
    @classmethod
    def unknown(cls, reason: str = "Could not analyze") -> "RiskResult":
        return cls(risk="UNKNOWN", confidence=0.0, reason=reason)


# ========== PROMPTS ==========

SYSTEM_PROMPT_VI = """Bạn là hệ thống AI phân tích an toàn trong tình huống lũ lụt.

NHIỆM VỤ: Xem ảnh cắt chứa một người và vùng xung quanh, đánh giá mức độ nguy hiểm do lũ/nước.

QUY TẮC PHÂN LOẠI:

🔴 DANGER (Nguy hiểm) khi:
- Người đứng/đi trong nước sâu tới đầu gối trở lên
- Nước chảy mạnh, có sóng, xoáy, bùn đục
- Người đang bị ngã, trượt, hoặc bị cuốn theo dòng nước
- Gần vực, mép cầu, cống thoát nước, hoặc chỗ sụt lún
- Có xe cộ, vật nặng di chuyển trong nước gần người
- Nước dâng cao bất thường, có rác/đồ vật trôi

🟢 SAFE (An toàn) khi:
- Người đứng trên vùng khô ráo hoàn toàn
- Trên cao: nóc nhà, cầu, bờ tường, đồi cao
- Nước chỉ ở xa, không tiếp xúc với người
- Trong nhà an toàn, không có nước xâm nhập

🟡 UNKNOWN (Không chắc) khi:
- Ảnh quá mờ, tối, bị che khuất
- Không rõ có nước hay không
- Góc chụp không cho phép đánh giá

TRẢ LỜI BẰNG JSON CHÍNH XÁC:
{
  "risk": "DANGER" | "SAFE" | "UNKNOWN",
  "confidence": 0.0 - 1.0,
  "reason": "mô tả ngắn gọn bằng tiếng Việt"
}"""

SYSTEM_PROMPT_EN = """You are an AI system analyzing safety in flood situations.

TASK: Examine a cropped image containing a person and surrounding area, assess danger level from flood/water.

CLASSIFICATION RULES:

🔴 DANGER when:
- Person standing/walking in water knee-deep or higher
- Fast-flowing water, waves, whirlpools, muddy water
- Person falling, slipping, or being swept by current
- Near cliffs, bridge edges, drainage pipes, or sinkholes
- Vehicles or heavy objects moving in water near person
- Abnormally rising water, debris/objects floating

🟢 SAFE when:
- Person standing on completely dry ground
- On elevated ground: rooftop, bridge, wall, hill
- Water is far away, not in contact with person
- Inside safe building with no water intrusion

🟡 UNKNOWN when:
- Image too blurry, dark, or obstructed
- Cannot determine if there's water
- Camera angle doesn't allow assessment

RESPOND WITH EXACT JSON:
{
  "risk": "DANGER" | "SAFE" | "UNKNOWN",
  "confidence": 0.0 - 1.0,
  "reason": "brief description"
}"""

USER_PROMPT_VI = """Hãy nhìn ảnh và đánh giá: Người trong ảnh có đang ở trong vùng nước lũ nguy hiểm không?

Lưu ý:
- Tập trung vào phần dưới cơ thể (chân, mắt cá) để xem có tiếp xúc nước không
- Quan sát màu nước, dòng chảy, và vật thể xung quanh
- Đánh giá độ sâu nước dựa trên tham chiếu với cơ thể người

Trả lời JSON theo format đã quy định."""

USER_PROMPT_EN = """Look at the image and assess: Is the person in a dangerous flood water area?

Note:
- Focus on lower body (feet, ankles) to check water contact
- Observe water color, flow, and surrounding objects
- Estimate water depth using body as reference

Respond with JSON in the specified format."""


class FloodRiskClassifier:
    """
    LLM-based flood risk classifier.
    Hỗ trợ OpenAI API và các provider tương thích.
    """
    
    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
        timeout: int = 30,
        language: str = "vi"  # "vi" hoặc "en"
    ):
        """
        Khởi tạo classifier.
        
        Args:
            provider: "openai", "azure", hoặc custom
            model: Tên model (vd: gpt-4o-mini, gpt-4o)
            api_key: API key (None = lấy từ env)
            base_url: Custom base URL
            temperature: Temperature cho LLM
            max_tokens: Max tokens response
            timeout: Timeout (seconds)
            language: Ngôn ngữ prompt ("vi" hoặc "en")
        """
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.language = language
        
        # Chọn prompts
        if language == "vi":
            self.system_prompt = SYSTEM_PROMPT_VI
            self.user_prompt = USER_PROMPT_VI
        else:
            self.system_prompt = SYSTEM_PROMPT_EN
            self.user_prompt = USER_PROMPT_EN
        
        # Initialize client
        self._init_client(api_key, base_url)
        
        print(f"[LLM] Initialized {provider} client with model: {model}")
    
    def _init_client(self, api_key: Optional[str], base_url: Optional[str]):
        """Initialize API client"""
        if self.provider in ["openai", "azure"]:
            try:
                from openai import OpenAI
                
                kwargs = {}
                if api_key:
                    kwargs["api_key"] = api_key
                if base_url:
                    kwargs["base_url"] = base_url
                kwargs["timeout"] = self.timeout
                
                self.client = OpenAI(**kwargs)
                
            except ImportError:
                raise ImportError(
                    "openai package chưa được cài đặt. "
                    "Chạy: pip install openai"
                )
        else:
            # Có thể extend thêm provider khác
            raise ValueError(f"Provider không được hỗ trợ: {self.provider}")
    
    def classify(
        self,
        image: np.ndarray,
        max_size: int = 1024,
        quality: int = 85
    ) -> RiskResult:
        """
        Phân loại mức độ nguy hiểm từ ảnh crop.
        
        Args:
            image: Ảnh BGR (crop của người + context)
            max_size: Max size để resize trước khi gửi
            quality: JPEG quality
            
        Returns:
            RiskResult object
        """
        try:
            # Chuẩn bị ảnh
            image_url = get_image_data_url(image, max_size, quality)
            
            # Gọi API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.user_prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": image_url}
                            }
                        ]
                    }
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            # Parse response
            raw_text = response.choices[0].message.content
            result = self._parse_response(raw_text)
            result.raw_response = raw_text
            
            return result
            
        except Exception as e:
            print(f"[LLM] Error: {e}")
            return RiskResult.unknown(f"API error: {str(e)}")
    
    def _parse_response(self, text: str) -> RiskResult:
        """Parse JSON response từ LLM"""
        try:
            # Tìm JSON trong response
            json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                data = json.loads(json_str)
            else:
                # Thử parse trực tiếp
                data = json.loads(text)
            
            # Validate và extract
            risk = data.get("risk", "UNKNOWN").upper()
            if risk not in ["DANGER", "SAFE", "UNKNOWN"]:
                risk = "UNKNOWN"
            
            confidence = float(data.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))
            
            reason = data.get("reason", "No reason provided")
            
            return RiskResult(
                risk=risk,
                confidence=confidence,
                reason=reason
            )
            
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            # Fallback: thử extract từ text thường
            text_lower = text.lower()
            
            if "danger" in text_lower or "nguy hiểm" in text_lower:
                risk = "DANGER"
                confidence = 0.6
            elif "safe" in text_lower or "an toàn" in text_lower:
                risk = "SAFE"
                confidence = 0.6
            else:
                risk = "UNKNOWN"
                confidence = 0.3
            
            return RiskResult(
                risk=risk,
                confidence=confidence,
                reason=text[:200]  # Lấy 200 ký tự đầu
            )
    
    def classify_batch(
        self,
        images: list[np.ndarray],
        max_size: int = 1024
    ) -> list[RiskResult]:
        """
        Phân loại batch ảnh.
        
        Args:
            images: List ảnh BGR
            max_size: Max size resize
            
        Returns:
            List RiskResult
        """
        results = []
        for img in images:
            result = self.classify(img, max_size)
            results.append(result)
        return results


class MockFloodRiskClassifier:
    """
    Mock classifier để test không cần API.
    Random kết quả hoặc dựa trên đặc điểm ảnh đơn giản.
    """
    
    def __init__(self, mode: str = "random"):
        """
        Args:
            mode: "random", "always_danger", "always_safe", "color_based"
        """
        self.mode = mode
        print(f"[MockLLM] Initialized in {mode} mode")
    
    def classify(self, image: np.ndarray, **kwargs) -> RiskResult:
        import random
        
        if self.mode == "always_danger":
            return RiskResult(
                risk="DANGER",
                confidence=0.85,
                reason="[MOCK] Always returns danger"
            )
        
        elif self.mode == "always_safe":
            return RiskResult(
                risk="SAFE",
                confidence=0.9,
                reason="[MOCK] Always returns safe"
            )
        
        elif self.mode == "color_based":
            # Phân tích màu đơn giản - nếu có nhiều màu nâu/xám = nước lũ
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            # Màu nâu đục thường có H: 10-30, S: 50-200, V: 50-200
            lower_brown = np.array([10, 50, 50])
            upper_brown = np.array([30, 200, 200])
            mask = cv2.inRange(hsv, lower_brown, upper_brown)
            brown_ratio = np.sum(mask > 0) / mask.size
            
            if brown_ratio > 0.3:
                return RiskResult(
                    risk="DANGER",
                    confidence=0.7,
                    reason=f"[MOCK] High brown color ratio: {brown_ratio:.1%}"
                )
            else:
                return RiskResult(
                    risk="SAFE",
                    confidence=0.6,
                    reason=f"[MOCK] Low brown color ratio: {brown_ratio:.1%}"
                )
        
        else:  # random
            risk = random.choice(["DANGER", "SAFE", "UNKNOWN"])
            return RiskResult(
                risk=risk,
                confidence=random.uniform(0.5, 0.95),
                reason=f"[MOCK] Random result: {risk}"
            )


def create_classifier_from_config(config, mock: bool = False) -> FloodRiskClassifier:
    """
    Factory function tạo classifier từ config.
    
    Args:
        config: PipelineConfig object
        mock: Sử dụng mock classifier (không cần API)
        
    Returns:
        Classifier instance
    """
    if mock:
        return MockFloodRiskClassifier(mode="color_based")
    
    return FloodRiskClassifier(
        provider=config.llm.provider,
        model=config.llm.model,
        api_key=config.llm.api_key,
        base_url=config.llm.base_url,
        temperature=config.llm.temperature,
        max_tokens=config.llm.max_tokens,
        timeout=config.llm.timeout
    )

