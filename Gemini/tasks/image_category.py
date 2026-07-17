from .base_task import BaseTask
import pandas as pd
import re
from typing import List, Dict, Any, Iterator
from urllib.parse import urlparse

class ImageCategoryTask(BaseTask):
    """
    对图像进行内容分类，分为12个类别。
    
    输入要求：
    - custom_id: 识别依据（如 post_id）
    - url: 图片URL
    
    输出字段：
    - category_number: 分类编号 (1-12)
    - category_name: 分类名称
    - raw_response: 原始响应
    """

    def get_system_instruction(self) -> str:
        return """请对输入图像进行内容分类，仅输出最符合的一个类别，使用如下编号与名称格式作答（如："1.单人插画"）：

图像分类列表：
1.单人插画：仅有一名主要角色作为画面焦点，背景简洁或仅作点缀。
2.多人插画：画面中包含两名至四名主要角色，人物为画面重点，背景不占主要位置。
3.群像：画面中包含五位及以上主要角色。构图以人物群体为主，这些角色通常被较为细致地描绘。**只要主要角色数量达到五位或更多，即归为此类，无需考虑角色描绘的细致程度是否完全等同或焦点是否单一。**陪衬性、模糊或远小于主要角色的人物不计入主要角色数量。
4.CG图：角色与背景均被充分描绘，画面细节丰富，人物与背景占比均衡，人数不限。
5.背景：以场景或景物为主要描绘对象，无人物，或人物极少、缺乏特征，或仅作点缀。
6.海报：包含显著的文字信息（如标题、作品名、活动口号等），文字为画面核心组成部分。多用于宣传、封面、贺图等用途。
7.漫画：画面具备明显的叙事结构，可包含多格、文本框或分镜，展示情节、时间推移或角色心理变化。
8.涂鸦：线条简单、色彩粗略（甚至单色），风格简洁随意，整体完成度显著低于常规插画。强调即时敏感趣味、情绪记录或概念草图。常见风格包括卡通、Q版、简笔画等。背景通常完全缺失，或者仅用极少量、概括敏感线条/色块示意环境（如简单的地面线、速度线、少量水花等），与人物的绘制精细度保持一致的"草稿感"或"未完成感"，不构成独立或有细节的场景元素。
9.设定图：用于展示人物或物体设定，常见三视图、细节放大、结构注解、表情差分等元素。
10.受限插画：描绘敏感部位或人体但不含敏感行为的单人插图。
11.受限互动：涉及两人或以上的敏感部位图，通常描绘或暗示敏感行为内容。
12.图集：具备一定叙事结构的RESTRICTED漫画作品，包含分镜、对白和敏感内容。

回复要求：
请根据图像内容选择最符合的一项"""

    def get_generation_config(self) -> Dict[str, Any]:
        """
        生成参数使用默认值，后续可根据需要调整。
        """
        return {
            "temperature": 0.0,  # 确定性输出，确保分类准确
            "maxOutputTokens": 50,  # 简短回答，只需输出类别
            "thinkingConfig": {"thinkingBudget": 0},
            "mediaResolution": "MEDIA_RESOLUTION_MEDIUM",  # 设置为低分辨率以节省 Token
        }

    def prepare_inputs(self, df: pd.DataFrame) -> Iterator[Dict[str, Any]]:
        """
        单图任务，直接迭代每一行。
        使用 custom_id 作为识别依据（来自CSV的 id 列）。
        """
        for index, row in df.iterrows():
            yield {
                "image_name": row.get('image_name', ''),
                "url": row['url'],
                "row_data": row.to_dict(),
                "custom_id": str(row['custom_id'])  # 使用 custom_id 作为识别依据
            }

    def _extract_url_path(self, url: str) -> str:
        parsed = urlparse(url)
        return parsed.path

    def make_request_parts(self, input_item: Any, gcs_prefix: str) -> List[Dict[str, Any]]:
        """
        构建 Gemini API 请求 parts。
        """
        url = input_item['url']
        url_path = self._extract_url_path(url)

        return [
            {
                "text": "请对这张图片进行分类："
            },
            {
                "fileData": {
                    "fileUri": f"{gcs_prefix}{url_path}",
                    "mimeType": "image/webp"
                }
            }
        ]

    def parse_response(self, response_text: str, original_input: Any) -> List[Dict[str, Any]]:
        """
        解析模型返回的分类结果。
        
        期望格式："编号.类别名称"，例如 "1.单人插画"
        只有1-12的编号视为有效，其他情况抛出异常
        """
        text = response_text.strip()
        category_number = 0
        category_name = None
        
        # 匹配格式：数字.名称
        match = re.match(r'^(\d+)\.\s*(.+)$', text)
        if match:
            category_number = int(match.group(1))
            category_name = match.group(2).strip()
        else:
            # 尝试从文本中推断类别编号
            category_map = {
                '单人插画': 1, '多人插画': 2, '群像': 3,
                'CG图': 4, '背景': 5, '海报': 6,
                '漫画': 7, '涂鸦': 8, '设定图': 9,
                '受限插画': 10, '受限互动': 11, '图集': 12
            }
            for name, num in category_map.items():
                if name in text:
                    category_number = num
                    category_name = name
                    break
        
        # 严格验证：只有1-12的编号视为有效
        if category_number < 1 or category_number > 12:
            raise ValueError(f"无效的图像分类结果: '{text}'，期望1-12的编号")

        return [
            {
                "custom_id": original_input["custom_id"],
                "category_number": category_number,
                "category_name": category_name or text,
                "raw_response": text,
            }
        ]
