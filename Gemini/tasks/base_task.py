"""
base_task.py — 所有 Task 插件的抽象基类。

每个具体 Task 继承此类并实现全部抽象方法，由 WorkflowManager 通过
importlib 动态加载。类名命名规则：snake_case 文件名 → PascalCaseTask
（例如 image_category → ImageCategoryTask）。
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Iterator

import pandas as pd


class BaseTask(ABC):
    """Gemini 批量推理任务的抽象基类。"""

    def input_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        在生成请求前对输入 DataFrame 进行过滤。

        默认不过滤，子类可覆写以实现去重、跳过已处理行等逻辑。

        Args:
            df: 原始输入 DataFrame

        Returns:
            过滤后的 DataFrame
        """
        return df

    @abstractmethod
    def get_system_instruction(self) -> str:
        """
        返回发送给模型的 system instruction 文本。

        Returns:
            系统提示词字符串
        """
        ...

    @abstractmethod
    def get_generation_config(self) -> Dict[str, Any]:
        """
        返回 Gemini generationConfig 字典。

        常用字段：temperature, maxOutputTokens, thinkingConfig,
        mediaResolution 等。

        Returns:
            generationConfig 字典，直接序列化进 JSONL 请求
        """
        ...

    @abstractmethod
    def prepare_inputs(self, df: pd.DataFrame) -> Iterator[Dict[str, Any]]:
        """
        将输入 DataFrame 转换为请求条目的迭代器。

        每个 yield 的字典必须包含 'custom_id' 键，其余字段由子类自定义，
        供 make_request_parts() 使用。

        Args:
            df: 经过 input_filter 处理后的 DataFrame

        Yields:
            包含 custom_id 及请求所需字段的字典
        """
        ...

    @abstractmethod
    def make_request_parts(self, input_item: Any, gcs_prefix: str) -> List[Dict[str, Any]]:
        """
        将单条请求条目转换为 Gemini API contents[].parts 列表。

        Args:
            input_item: prepare_inputs() yield 出的单条字典
            gcs_prefix: GCS 图片路径前缀（格式：gs://bucket/prefix/）

        Returns:
            parts 列表，例如 [{"text": "..."}, {"fileData": {...}}]
        """
        ...

    @abstractmethod
    def parse_response(self, response_text: str, original_input: Any) -> List[Dict[str, Any]]:
        """
        解析模型返回的文本，转换为结构化结果列表。

        Args:
            response_text: 模型返回的原始文本
            original_input: 对应的请求条目（至少包含 custom_id）

        Returns:
            结构化结果字典列表，每个字典必须包含 'custom_id' 键
        """
        ...
