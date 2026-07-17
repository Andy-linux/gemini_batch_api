import os
import json
import math
import time
import pandas as pd
from typing import Optional, List, Dict, Any
from importlib import import_module
from ..tasks.base_task import BaseTask
from .pricing import calculate_cost, format_cost

class WorkflowManager:
    """
    精简版工作流管理器。
    仅负责请求文件的生成 (JSONL) 与 结果解析。
    具体的上传、提交、监控和下载交给外部脚本完成。
    """
    
    def __init__(
        self,
        task_name: str,
        image_bucket: str,  # 图片所在的 Bucket (支持 "bucket/prefix" 格式)
        base_dir: str = "Gemini",
        run_id: Optional[str] = None,  # 运行标识，用于隔离不同批次
    ):
        self.task_name = task_name
        self.image_bucket_name, self.image_prefix = self._parse_gcs_path(image_bucket)
        self.base_dir = base_dir
        self.run_id = run_id
        
        # 动态加载任务插件
        self.task = self._load_task(task_name)
        
        # 本地路径配置 - 支持运行级别隔离
        if run_id:
            self.jsonl_dir = os.path.join(base_dir, "jsonl", task_name, run_id)
        else:
            self.jsonl_dir = os.path.join(base_dir, "jsonl", task_name)

    def _parse_gcs_path(self, path: str):
        """将 'gs://bucket/prefix' 解析为 ('bucket', 'prefix')"""
        path = path.replace("gs://", "")
        parts = path.split("/", 1)
        bucket = parts[0]
        prefix = parts[1] if len(parts) > 1 else ""
        # if prefix and not prefix.endswith("/"):
        #     prefix += "/"
        return bucket, prefix

    def _load_task(self, task_name: str) -> BaseTask:
        """根据任务名动态加载 Task 类"""
        try:
            module = import_module(f"Gemini.tasks.{task_name}")
            class_name = "".join(x.title() for x in task_name.split("_")) + "Task"
            task_class = getattr(module, class_name)
            return task_class()
        except (ImportError, AttributeError) as e:
            raise ValueError(f"无法加载任务 '{task_name}': {e}")

    def generate(self, input_df: pd.DataFrame, batch_size: int = 100000) -> List[str]:
        """
        生成 Batch API 所需的 JSONL 请求文件。
        """
        print(f"正在为任务 '{type(self.task).__name__}' 生成请求...")
        
        os.makedirs(self.jsonl_dir, exist_ok=True)
        input_df = self.task.input_filter(input_df)
        
        requests = []
        gcs_image_base = f"gs://{self.image_bucket_name}/{self.image_prefix}"
        
        for item in self.task.prepare_inputs(input_df):
            if 'custom_id' not in item:
                continue
                
            parts = self.task.make_request_parts(item, gcs_image_base)
            req = {
                "custom_id": str(item['custom_id']),
                "request": {
                    "contents": [{"role": "user", "parts": parts}],
                    "systemInstruction": {"parts": [{"text": self.task.get_system_instruction()}]},
                    "generationConfig": self.task.get_generation_config(),
                    "safetySettings": [
                        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "OFF"},
                        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "OFF"},
                        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "OFF"},
                        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "OFF"}
                    ]
                }
            }
            requests.append(req)
            
        if not requests:
            print("警告: 没有生成任何请求。")
            return []
            
        num_batches = math.ceil(len(requests) / batch_size)
        generated_files = []
        
        for i in range(num_batches):
            start = i * batch_size
            end = min((i + 1) * batch_size, len(requests))
            batch_reqs = requests[start:end]
            
            filename = f"{type(self.task).__name__}_batch_{i + 1:03d}.jsonl"
            filepath = os.path.join(self.jsonl_dir, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                for req in batch_reqs:
                    f.write(json.dumps(req, ensure_ascii=False) + '\n')
            
            print(f"已生成: {filepath} ({len(batch_reqs)} reqs)")
            generated_files.append(filepath)
            
        return generated_files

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
