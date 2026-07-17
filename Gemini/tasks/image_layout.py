"""
image_layout.py — 图像排版异常检测任务。

检测图像中两类排版问题：
  - is_rotated: 原本横图被错误旋转成竖图
  - is_multiple_views: 包含多个视图/拼图

模型输出纯 JSON，parse_response 负责解析并校验布尔值类型。
"""

import json
import re
from typing import Any, Dict, Iterator, List
from urllib.parse import urlparse

import pandas as pd

from .base_task import BaseTask

class ImageLayoutTask(BaseTask):
    """图像排版异常检测任务：输出是否旋转错误及是否多视图。"""

    def get_system_instruction(self) -> str:
        return (
            "【角色设定】\n"
            "你是一个专业的计算机视觉数据标注专家。你的任务是审查用户输入的图像，并精准识别图像中存在的排版和方向异常。\n\n"
            "【任务目标】\n"
            "请观察输入的图像，并判断图像是否命中了以下两种特定情况（可能命中一个，也可能两个都命中，或都没命中）：\n\n"
            "情况 1：方向错误（本应是横图但变成了竖图）\n"
            "    定义：原始拍摄场景应该是水平宽幅的（横屏），但图像当前被错误地旋转保存，导致变成了垂直高幅的（竖屏）。\n\n"
            "情况 2：多视图/拼图（一张图中包含多个画面）\n"
            "    定义：单一的图像文件内部，人为地组合了多张不同的照片、多个视角，或者将其做成了拼图。\n\n"
            "【输出格式要求】\n"
            "为了便于系统批量处理数据，你必须且只能输出纯 JSON 格式的数据，不要包含任何 Markdown 标记（如 ```json ），也不要包含任何解释敏感废话。\n\n"
            "请使用以下 JSON 结构输出你的判定结果：\n"
            "{\n"
            '  "is_rotated": true, // 布尔值：如果是本应横图变竖图（旋转错误），输出 true，否则 false\n'
            '  "is_multiple_views": true, // 布尔值：如果图像包含多个视图或拼图，输出 true，否则 false\n'
            '  "reasoning": "简要说明你的判断依据。"\n'
            "}"
        )

    def get_generation_config(self) -> Dict[str, Any]:
        return {
            "temperature": 0.0,
            "maxOutputTokens": 1024,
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
            {"text": "请检测这张图片。"},
            {
                "fileData": {
                    "fileUri": f"{gcs_prefix}{url_path}",
                    "mimeType": "image/webp",
                }
            },
        ]

    def _strip_markdown_codeblock(self, text: str) -> str:
        """剥离模型可能输出的 ```json ... ``` 包裹。"""
        # 匹配 ```json ... ``` 或 ``` ... ``` 格式
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            return match.group(1).strip()
        return text.strip()

    def parse_response(self, response_text: str, original_input: Any) -> List[Dict[str, Any]]:
        text = response_text.strip()

        # 剥离可能的 markdown 代码块包裹
        json_text = self._strip_markdown_codeblock(text)

        try:
            data = json.loads(json_text)
        except json.JSONDecodeError as e:
            raise ValueError(f"无法解析 JSON 响应: {e!r}\n原始内容: '{text}'")

        if not isinstance(data, dict):
            raise ValueError(f"响应不是 JSON 对象: {type(data).__name__}")

        is_rotated = data.get("is_rotated")
        is_multiple_views = data.get("is_multiple_views")

        # 校验必须是严格的布尔值
        if not isinstance(is_rotated, bool):
            raise ValueError(f"is_rotated 非法值（期望 bool，实际 {type(is_rotated).__name__}）: {is_rotated!r}")
        if not isinstance(is_multiple_views, bool):
            raise ValueError(f"is_multiple_views 非法值（期望 bool，实际 {type(is_multiple_views).__name__}）: {is_multiple_views!r}")

        reasoning = data.get("reasoning", "")
        if not isinstance(reasoning, str):
            reasoning = str(reasoning)

        return [
            {
                "custom_id": original_input["custom_id"],
                "is_rotated": is_rotated,
                "is_multiple_views": is_multiple_views,
                "reasoning": reasoning,
                "raw_response": text,
            }
        ]
