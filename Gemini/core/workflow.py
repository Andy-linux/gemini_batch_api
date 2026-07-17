import json
import os
from importlib import import_module
from typing import Any, Dict, Iterator, List, Optional, TextIO, Tuple
from urllib.parse import urlparse

import pandas as pd

from ..tasks.base_task import BaseTask
from .pricing import calculate_cost


class WorkflowManager:
    """
    精简版工作流管理器。
    仅负责请求文件的生成 (JSONL) 与 结果解析。
    具体的上传、提交、监控和下载交给外部脚本完成。
    """
    
    def __init__(
        self,
        task_name: str,
        image_bucket: str = "",
        base_dir: str = "Gemini",
        run_id: Optional[str] = None,
        image_bucket_map: Optional[Dict[str, str]] = None,
    ) -> None:
        """初始化工作流管理器。

        Args:
            task_name: `Gemini/tasks` 下的任务模块名
            image_bucket: 单桶模式的 GCS 桶或 `bucket/prefix`
            base_dir: Gemini 本地工作目录
            run_id: 运行标识，用于隔离不同批次
            image_bucket_map: HTTP hostname 到 GCS `bucket/prefix` 的映射；
                配置后会逐条请求选择图片前缀
        """
        self.task_name = task_name
        self.default_gcs_image_base = (
            self._normalize_gcs_base(image_bucket) if image_bucket else ""
        )
        self.image_bucket_map = {
            hostname.strip().lower(): self._normalize_gcs_base(gcs_path)
            for hostname, gcs_path in (image_bucket_map or {}).items()
        }
        self.base_dir = base_dir
        self.run_id = run_id
        
        # 动态加载任务插件
        self.task = self._load_task(task_name)
        
        # 本地路径配置 - 支持运行级别隔离
        if run_id:
            self.jsonl_dir = os.path.join(base_dir, "jsonl", task_name, run_id)
        else:
            self.jsonl_dir = os.path.join(base_dir, "jsonl", task_name)

    def _parse_gcs_path(self, path: str) -> Tuple[str, str]:
        """将 GCS 路径解析为 bucket 与 prefix。

        Args:
            path: `gs://bucket/prefix` 或 `bucket/prefix`

        Returns:
            `(bucket, prefix)` 元组
        """
        normalized = path.strip()
        if normalized.startswith("gs://"):
            normalized = normalized[5:]
        normalized = normalized.strip("/")
        if not normalized:
            raise ValueError("GCS 路径不能为空")

        parts = normalized.split("/", 1)
        bucket = parts[0]
        prefix = parts[1] if len(parts) > 1 else ""
        return bucket, prefix

    def _normalize_gcs_base(self, path: str) -> str:
        """规范化 GCS 桶/前缀，并移除末尾斜杠。

        Args:
            path: `gs://bucket/prefix` 或 `bucket/prefix`

        Returns:
            `gs://bucket/prefix` 格式的路径
        """
        bucket, prefix = self._parse_gcs_path(path)
        return f"gs://{bucket}/{prefix}".rstrip("/")

    def _resolve_gcs_image_base(self, input_item: Dict[str, Any]) -> str:
        """为单条输入解析应使用的 GCS 桶/前缀。

        Args:
            input_item: Task `prepare_inputs()` 生成的单条输入

        Returns:
            传给 Task `make_request_parts()` 的 GCS 基础路径

        Raises:
            ValueError: URL 缺失、完整 GCS URI 无效或 hostname 未配置
        """
        url = str(input_item.get("url", "")).strip()
        if not url:
            raise ValueError(
                f"输入缺少图片 URL，custom_id={input_item.get('custom_id', '')}"
            )

        parsed = urlparse(url)

        # 完整 GCS URI 的对象前缀已包含在 parsed.path 中。这里只返回桶，
        # 由现有 Task 按 `gcs_base + url_path` 拼回原 URI。
        if parsed.scheme == "gs":
            if not parsed.netloc:
                raise ValueError(f"无效的 GCS 图片 URI: {url}")
            return f"gs://{parsed.netloc}"

        if self.image_bucket_map:
            hostname = (parsed.hostname or "").lower()
            if hostname not in self.image_bucket_map:
                display_host = hostname or url
                raise ValueError(
                    f"未配置图片域名映射: {display_host}，"
                    f"custom_id={input_item.get('custom_id', '')}"
                )
            return self.image_bucket_map[hostname]

        if self.default_gcs_image_base:
            return self.default_gcs_image_base

        raise ValueError(
            "未配置 image_bucket/image_bucket_map，且输入不是完整 gs:// URI: "
            f"{url}"
        )

    def _load_task(self, task_name: str) -> BaseTask:
        """根据任务名动态加载 Task 类"""
        try:
            module = import_module(f"Gemini.tasks.{task_name}")
            class_name = "".join(x.title() for x in task_name.split("_")) + "Task"
            task_class = getattr(module, class_name)
            return task_class()
        except (ImportError, AttributeError) as e:
            raise ValueError(f"无法加载任务 '{task_name}': {e}")

    def _build_request(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """将单条 Task 输入构建成 Batch API 请求。

        Args:
            item: Task `prepare_inputs()` 生成的单条输入

        Returns:
            可直接序列化为 JSONL 的请求字典
        """
        gcs_image_base = self._resolve_gcs_image_base(item)
        parts = self.task.make_request_parts(item, gcs_image_base)
        return {
            "custom_id": str(item["custom_id"]),
            "request": {
                "contents": [{"role": "user", "parts": parts}],
                "systemInstruction": {
                    "parts": [{"text": self.task.get_system_instruction()}]
                },
                "generationConfig": self.task.get_generation_config(),
                "safetySettings": [
                    {
                        "category": "HARM_CATEGORY_HATE_SPEECH",
                        "threshold": "OFF",
                    },
                    {
                        "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                        "threshold": "OFF",
                    },
                    {
                        "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                        "threshold": "OFF",
                    },
                    {
                        "category": "HARM_CATEGORY_HARASSMENT",
                        "threshold": "OFF",
                    },
                ],
            },
        }

    def _iter_requests(
        self,
        input_frames: Iterator[pd.DataFrame],
    ) -> Iterator[Dict[str, Any]]:
        """按 DataFrame 分块逐条生成请求，避免堆积在内存中。"""
        for input_df in input_frames:
            filtered_df = self.task.input_filter(input_df)
            for item in self.task.prepare_inputs(filtered_df):
                if "custom_id" not in item:
                    continue
                yield self._build_request(item)

    def _assert_output_is_available(self) -> None:
        """确认当前 RUN_ID 下没有会被覆盖的请求文件。"""
        os.makedirs(self.jsonl_dir, exist_ok=True)
        pattern_prefix = f"{type(self.task).__name__}_batch_"
        existing_files = [
            filename
            for filename in os.listdir(self.jsonl_dir)
            if filename.startswith(pattern_prefix) and filename.endswith(".jsonl")
        ]
        if existing_files:
            raise FileExistsError(
                f"JSONL 目录已有 {len(existing_files)} 个请求文件，"
                f"为避免覆盖请更换 RUN_ID: {self.jsonl_dir}"
            )

    def _write_request_files(
        self,
        requests: Iterator[Dict[str, Any]],
        batch_size: int,
    ) -> List[str]:
        """流式写入编号 JSONL 文件。

        Args:
            requests: 请求字典迭代器
            batch_size: 每个 JSONL 的最大请求数

        Returns:
            已生成 JSONL 文件路径
        """
        if batch_size <= 0:
            raise ValueError("batch_size 必须大于 0")

        generated_files: List[str] = []
        current_file: Optional[TextIO] = None
        current_count = 0
        batch_index = 0

        try:
            for request in requests:
                if current_file is None or current_count >= batch_size:
                    if current_file is not None:
                        current_file.close()
                        print(
                            f"已生成: {generated_files[-1]} "
                            f"({current_count} reqs)"
                        )

                    batch_index += 1
                    filename = (
                        f"{type(self.task).__name__}_batch_{batch_index:03d}.jsonl"
                    )
                    filepath = os.path.join(self.jsonl_dir, filename)
                    current_file = open(filepath, "x", encoding="utf-8")
                    generated_files.append(filepath)
                    current_count = 0

                current_file.write(
                    json.dumps(request, ensure_ascii=False) + "\n"
                )
                current_count += 1

            if current_file is not None:
                current_file.close()
                current_file = None
                print(
                    f"已生成: {generated_files[-1]} ({current_count} reqs)"
                )
        except Exception:
            if current_file is not None:
                current_file.close()
            for filepath in generated_files:
                try:
                    os.remove(filepath)
                except FileNotFoundError:
                    pass
            raise

        if not generated_files:
            print("警告: 没有生成任何请求。")

        return generated_files

    def _generate_from_frames(
        self,
        input_frames: Iterator[pd.DataFrame],
        batch_size: int,
    ) -> List[str]:
        """从 DataFrame 迭代器流式生成请求文件。"""
        print(f"正在为任务 '{type(self.task).__name__}' 生成请求...")
        self._assert_output_is_available()
        requests = self._iter_requests(input_frames)
        return self._write_request_files(requests, batch_size)

    def generate(self, input_df: pd.DataFrame, batch_size: int = 100000) -> List[str]:
        """从内存 DataFrame 生成 Batch API JSONL。

        Args:
            input_df: 符合任务输入规范的 DataFrame
            batch_size: 每个 JSONL 的最大请求数

        Returns:
            已生成 JSONL 文件路径
        """
        return self._generate_from_frames(iter([input_df]), batch_size)

    def generate_from_csv(
        self,
        input_csv: str,
        batch_size: int = 100000,
        chunksize: int = 100000,
    ) -> List[str]:
        """分块读取大型 CSV 并流式生成 Batch API JSONL。

        Args:
            input_csv: 输入 CSV 路径
            batch_size: 每个 JSONL 的最大请求数
            chunksize: pandas 每次读取的 CSV 行数

        Returns:
            已生成 JSONL 文件路径
        """
        if chunksize <= 0:
            raise ValueError("chunksize 必须大于 0")
        input_frames = pd.read_csv(input_csv, chunksize=chunksize)
        return self._generate_from_frames(iter(input_frames), batch_size)

    def parse_results(self, local_output_dir: str) -> pd.DataFrame:
        """
        解析本地已下载的 JSONL 结果。
        
        Args:
            local_output_dir: 包含下载结果的本地目录（例如 Gemini/output/text_presence）
        """
        if not os.path.exists(local_output_dir):
            print(f"目录不存在: {local_output_dir}")
            return pd.DataFrame()

        all_parsed_results = []
        
        # 递归寻找所有 jsonl 文件
        jsonl_files = []
        for root, _, files in os.walk(local_output_dir):
            for file in files:
                if file.endswith(".jsonl"):
                    jsonl_files.append(os.path.join(root, file))

        print(f"正在解析 {len(jsonl_files)} 个结果文件...")
        
        for filepath in jsonl_files:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        custom_id = data.get('custom_id')
                        if not custom_id: continue
                        
                        # 提取 token 使用信息和模型信息
                        metadata = self._extract_metadata(data)
                            
                        text_response = None
                        if 'response' in data and 'candidates' in data['response']:
                            candidates = data['response']['candidates']
                            if candidates and 'content' in candidates[0] and 'parts' in candidates[0]['content']:
                                text_response = candidates[0]['content']['parts'][0]['text']
                        
                        if text_response:
                            try:
                                # 保持与 BaseTask 定义一致的 mock 输入
                                mock_input = {"custom_id": custom_id}
                                parsed_items = self.task.parse_response(text_response, mock_input)
                                for item in parsed_items:
                                    item['custom_id'] = custom_id

                                    # watermark 任务额外校验：has_watermark 必须是严格的 True/False
                                    if self.task_name == "watermark_detect":
                                        has_watermark = item.get("has_watermark")
                                        if has_watermark is not True and has_watermark is not False:
                                            result = {
                                                "custom_id": custom_id,
                                                "raw_response": text_response,
                                                "error": f"has_watermark 非法值: {has_watermark!r}"
                                            }
                                            result.update(metadata)
                                            all_parsed_results.append(result)
                                            continue

                                    # 合并元数据
                                    item.update(metadata)
                                    all_parsed_results.append(item)
                            except Exception as e:
                                result = {"custom_id": custom_id, "raw_response": text_response, "error": str(e)}
                                result.update(metadata)
                                all_parsed_results.append(result)
                        else:
                            error_msg = str(data.get('status', 'Unknown Error'))
                            result = {"custom_id": custom_id, "error": error_msg}
                            result.update(metadata)
                            all_parsed_results.append(result)
                    except json.JSONDecodeError: pass

        result_df = pd.DataFrame(all_parsed_results)

        # 对 custom_id 去重：保留每个 custom_id 第一条有效结果（无 error 优先）
        if not result_df.empty and "custom_id" in result_df.columns:
            # 将无 error 的行排前面，再按原顺序去重
            if "error" in result_df.columns:
                result_df = result_df.sort_values("error", na_position="first")
            before = len(result_df)
            result_df = result_df.drop_duplicates(subset=["custom_id"], keep="first")
            after = len(result_df)
            if before != after:
                print(f"去重：发现 {before - after} 条重复结果（custom_id 重复），已保留首条有效结果。")

        return result_df

    def _extract_metadata(self, data: Dict) -> Dict[str, Any]:
        """
        从 API 响应中提取 token 使用信息和模型信息，并计算费用。
        
        返回字段：
        - model_version: 模型版本
        - input_tokens: 输入 token 数
        - output_tokens: 输出 token 数
        - total_tokens: 总 token 数
        - cost_usd: 费用（美元）
        """
        metadata: Dict[str, Any] = {
            "model_version": None,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "cost_usd": None
        }
        
        response = data.get('response', {})
        
        # 提取模型版本
        if 'modelVersion' in response:
            metadata['model_version'] = response['modelVersion']
        
        # 提取 token 使用信息
        usage = response.get('usageMetadata', {})
        if 'promptTokenCount' in usage:
            metadata['input_tokens'] = usage['promptTokenCount']
        if 'candidatesTokenCount' in usage:
            metadata['output_tokens'] = usage['candidatesTokenCount']
        if 'totalTokenCount' in usage:
            metadata['total_tokens'] = usage['totalTokenCount']
        
        # 计算费用
        if (metadata['input_tokens'] is not None and
            metadata['output_tokens'] is not None and
            metadata['model_version'] is not None):
            metadata['cost_usd'] = calculate_cost(
                metadata['input_tokens'],
                metadata['output_tokens'],
                metadata['model_version']
            )
        
        return metadata

    def calculate_total_cost(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        计算 DataFrame 中所有记录的总费用。
        
        Args:
            df: parse_results 返回的 DataFrame
            
        Returns:
            费用统计信息字典
        """
        total_input = df['input_tokens'].sum() if 'input_tokens' in df.columns else 0
        total_output = df['output_tokens'].sum() if 'output_tokens' in df.columns else 0
        total_cost = df['cost_usd'].sum() if 'cost_usd' in df.columns else 0
        
        # 按模型统计
        model_stats = {}
        if 'model_version' in df.columns and 'cost_usd' in df.columns:
            for model in df['model_version'].dropna().unique():
                model_df = df[df['model_version'] == model]
                model_stats[model] = {
                    'count': len(model_df),
                    'input_tokens': model_df['input_tokens'].sum(),
                    'output_tokens': model_df['output_tokens'].sum(),
                    'cost_usd': model_df['cost_usd'].sum()
                }
        
        return {
            'total_requests': len(df),
            'total_input_tokens': int(total_input),
            'total_output_tokens': int(total_output),
            'total_tokens': int(total_input + total_output),
            'total_cost_usd': round(total_cost, 6),
            'by_model': model_stats
        }
