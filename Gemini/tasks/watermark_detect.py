import re
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlparse

import pandas as pd

from .base_task import BaseTask
from .postprocess import postprocess_bboxes


class WatermarkDetectTask(BaseTask):
    """水印检测任务：输出是否有水印及归一化 bbox。"""

    NEGATIVE_HINTS = [
        "无水印",
        "没有水印",
        "未发现水印",
        "no watermark",
        "without watermark",
        "[]",
    ]

    def get_system_instruction(self) -> str:
        return (
            "你是一个水印识别专家。请直接给出图中水印的归一化坐标。"
            "若出现多处水印，给出多个 bbox；若无水印，输出 []。"
            "坐标必须使用 0-1000 空间内的整数（0-999），"
            "格式必须为列表嵌套元组，顺序为 [y_min, x_min, y_max, x_max]。"
            "不要输出任何额外解释文字。"
        )

    def get_generation_config(self) -> Dict[str, Any]:
        return {
            "temperature": 0.0,
            "maxOutputTokens": 256,
            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            "mediaResolution": "MEDIA_RESOLUTION_HIGH",
        }

    def prepare_inputs(self, df: pd.DataFrame) -> Iterator[Dict[str, Any]]:
        for index, row in df.iterrows():
            custom_id = row.get("custom_id")
            if custom_id is None:
                custom_id = row.get("id", index)

            yield {
                "image_name": row.get("image_name", ""),
                "url": row["url"],
                "row_data": row.to_dict(),
                "custom_id": str(custom_id),
            }

    def _extract_url_path(self, url: str) -> str:
        parsed = urlparse(url)
        return parsed.path

    def make_request_parts(self, input_item: Any, gcs_prefix: str) -> List[Dict[str, Any]]:
        url = input_item["url"]
        url_path = self._extract_url_path(url)
        return [
            {"text": "请识别图中的水印，返回归一化坐标。"},
            {
                "fileData": {
                    "fileUri": f"{gcs_prefix}{url_path}",
                    "mimeType": "image/webp",
                }
            },
        ]

    def _normalize_space(self, values: Tuple[float, float, float, float]) -> Optional[Tuple[int, int, int, int]]:
        """将模型输出的 (y_min, x_min, y_max, x_max) 缩放到 0-999 整数空间。

        Args:
            values: 模型输出的四元组，顺序为 (y_min, x_min, y_max, x_max)

        Returns:
            (y1, x1, y2, x2) 整数元组（0-999 空间），无效时返回 None
        """
        min_value = min(values)
        max_value = max(values)

        if min_value < 0:
            return None

        if max_value <= 1.0:
            scaled = [int(round(v * 999)) for v in values]
        elif max_value <= 1000.0:
            scaled = [int(round(v)) for v in values]
        else:
            return None

        y1, x1, y2, x2 = [max(0, min(999, v)) for v in scaled]

        if y1 > y2:
            y1, y2 = y2, y1
        if x1 > x2:
            x1, x2 = x2, x1

        return y1, x1, y2, x2

    def _parse_vlm_response(self, content: str) -> Optional[str]:
        text = content.strip()
        if not text:
            return None

        lowered = text.lower()
        if any(hint in lowered for hint in self.NEGATIVE_HINTS):
            if "(" not in text and "[" in text and "]" in text and "," not in text:
                return "[]"
            if all(ch not in text for ch in ["(", "[", ","]):
                return "[]"

        matches = re.findall(
            r"[\(\[]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\)\]]",
            text,
        )

        if not matches:
            if any(hint in lowered for hint in self.NEGATIVE_HINTS):
                return "[]"
            return None

        formatted = []
        for raw_tuple in matches:
            try:
                a, b, c, d = (float(v) for v in raw_tuple)
                float_values: Tuple[float, float, float, float] = (a, b, c, d)
            except ValueError:
                continue

            normalized = self._normalize_space(float_values)
            if normalized is None:
                continue

            y1, x1, y2, x2 = normalized
            formatted.append(f"({y1}, {x1}, {y2}, {x2})")

        if not formatted:
            if any(hint in lowered for hint in self.NEGATIVE_HINTS):
                return "[]"
            return None

        return f"[{', '.join(formatted)}]"

    def parse_response(self, response_text: str, original_input: Any) -> List[Dict[str, Any]]:
        text = response_text.strip()
        bbox_raw = self._parse_vlm_response(text)

        if bbox_raw is None:
            raise ValueError(f"无法解析水印坐标: '{text}'")

        bboxes, has_watermark = postprocess_bboxes(bbox_raw)

        return [
            {
                "custom_id": original_input["custom_id"],
                "has_watermark": has_watermark,
                "bboxes": bboxes,
                "scores": [1.0] * len(bboxes),
                "bbox_raw": bbox_raw,
                "raw_response": text,
            }
        ]
