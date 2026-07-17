import argparse
import glob
import os
import random
import time
from typing import Optional

from google.cloud import storage
from google.cloud.storage.retry import DEFAULT_RETRY
from google import genai
from google.genai.types import CreateBatchJobConfig, JobState, HttpOptions


def upload_to_gcs(
    bucket_name: str,
    source_file_name: str,
    destination_blob_name: str,
    request_timeout: float = 600.0,
    retry_deadline: float = 3600.0,
    chunk_size_mb: int = 8,
) -> Optional[str]:
    """将文件可靠地上传到GCS存储桶。

    Args:
        bucket_name: GCS存储桶名称
        source_file_name: 本地源文件路径
        destination_blob_name: GCS对象名称
        request_timeout: 单次网络请求的连接和读取超时秒数
        retry_deadline: 整个上传重试过程允许的最长秒数
        chunk_size_mb: 可恢复上传的分块大小（MiB）

    Returns:
        上传成功或远端已有完整对象时返回GCS URI，否则返回None
    """
    if request_timeout <= 0:
        raise ValueError("request_timeout必须大于0")
    if retry_deadline <= 0:
        raise ValueError("retry_deadline必须大于0")
    if chunk_size_mb <= 0:
        raise ValueError("chunk_size_mb必须大于0")

    try:
        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(destination_blob_name)
        blob.chunk_size = chunk_size_mb * 1024 * 1024
        retry_policy = DEFAULT_RETRY.with_timeout(retry_deadline)
        gcs_uri = f"gs://{bucket_name}/{destination_blob_name}"
        local_size = os.path.getsize(source_file_name)

        if blob.exists(timeout=request_timeout, retry=retry_policy):
            blob.reload(timeout=request_timeout, retry=retry_policy)
            if blob.size == local_size:
                print(f"远端已有同名完整文件，跳过上传: {gcs_uri}", flush=True)
                return gcs_uri
            print(
                f"远端同名文件大小不一致，将重新上传: "
                f"本地 {local_size} 字节，远端 {blob.size} 字节。",
                flush=True,
            )

        print(
            f"正在上传 {source_file_name} 到 {gcs_uri} "
            f"(分块 {chunk_size_mb} MiB，上传重试截止 {retry_deadline:.0f} 秒)...",
            flush=True,
        )
        blob.upload_from_filename(
            source_file_name,
            timeout=request_timeout,
            retry=retry_policy,
        )

        print(f"文件 {source_file_name} 已上传到 {gcs_uri}。", flush=True)
        return gcs_uri
    except Exception as e:
        print(f"上传 {source_file_name} 时出错: {e}", flush=True)
        return None


def is_retryable_error(error: Exception) -> bool:
    """判断错误是否值得重试"""
    error_str = str(error).lower()
    retryable_patterns = [
        'connection aborted',
        'connectionreseterror',
        '远程主机强迫关闭',
        'ssl:',
        'unexpected_eof_while_reading',
        'eof occurred in violation of protocol',
        'connection reset by peer',
        'broken pipe',
        'temporary failure in name resolution',
    ]
    return any(pattern in error_str for pattern in retryable_patterns)


def submit_batch_job(
    project_id: str,
    location: str,
    model_id: str,
    input_uri: str,
    output_uri_prefix: str,
    job_display_name: Optional[str] = None,
    max_retries: int = 5,
    base_delay: float = 2,
) -> Optional[object]:
    """向Vertex AI提交批量预测任务，支持自动重试"""
    # 初始化 Google Gen AI Client (使用 Vertex AI 后端)
    # 需要设置 GOOGLE_GENAI_USE_VERTEXAI 环境变量或在构造函数中指定
    # 这里我们显式传递 vertexai=True
    client = genai.Client(
        vertexai=True,
        project=project_id,
        location=location,
        http_options=HttpOptions(api_version="v1")
    )

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            if attempt > 0:
                print(f"第 {attempt} 次重试提交任务...")
            
            print(f"正在提交批量任务，模型: {model_id}, 输入: {input_uri}")
            
            # 提交批量预测任务
            job = client.batches.create(
                model=model_id,
                src=input_uri,
                config=CreateBatchJobConfig(display_name=job_display_name,dest=output_uri_prefix)
            )
            
            print("任务提交成功。")
            print(f"任务名称: {job.name}")
            print(f"任务状态: {job.state}")
            
            print("-" * 50)
            print("您可以运行以下命令来监控此任务：")
            print(
                f"python Gemini/monitor_batch_jobs.py --job_name {job.name} --location {location} --project {project_id}"
            )
            print("-" * 50)
            
            return job
            
        except Exception as e:
            last_error = e
            error_msg = str(e)
            
            # 判断是否值得重试
            if attempt < max_retries and is_retryable_error(e):
                # 指数退避 + 随机抖动
                delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
                print(f"提交任务时出错: {e}")
                print(f"将在 {delay:.1f} 秒后重试... (剩余重试次数: {max_retries - attempt})")
                time.sleep(delay)
            else:
                # 不再重试，跳出循环
                break
    
    # 所有重试都失败了
    print(f"提交任务失败，已重试 {max_retries} 次。最后错误: {last_error}")
    return None

def main():
    """主函数，处理文件上传和任务提交"""
    parser = argparse.ArgumentParser(description="提交Gemini批量预测任务")
    parser.add_argument("--input","-i", required=True, help="本地JSONL文件路径或包含JSONL文件的目录")
    parser.add_argument("--staging_bucket","-s", required=True, help="用于暂存输入文件的GCS存储桶 (例如: gs://my-bucket/staging)")
    parser.add_argument("--output_bucket","-o", required=True, help="用于输出结果的GCS存储桶 (例如: gs://my-bucket/results)")
    parser.add_argument("--model","-m", default="gemini-1.5-pro-002", help="模型ID (例如: gemini-1.5-pro-002)")
    parser.add_argument("--project","-p", help="Google Cloud项目ID (如果在环境中配置则可选)")
    parser.add_argument("--location","-l", default="us-central1", help="Google Cloud区域")
    parser.add_argument(
        "--upload_timeout",
        type=float,
        default=600.0,
        help="GCS上传单次请求超时秒数（默认: 600）",
    )
    parser.add_argument(
        "--upload_retry_deadline",
        type=float,
        default=3600.0,
        help="GCS上传整体重试截止秒数（默认: 3600）",
    )
    parser.add_argument(
        "--upload_chunk_size_mb",
        type=int,
        default=8,
        help="GCS可恢复上传分块大小MiB（默认: 8）",
    )

    args = parser.parse_args()

    # 处理输入文件
    input_files = []
    print(f"正在处理输入路径: {os.path.normpath(args.input)}")
    if os.path.isdir(os.path.normpath(args.input)):
        input_files = glob.glob(os.path.join(args.input, "*.jsonl"))
    elif os.path.isfile(args.input):
        input_files = [args.input]
    else:
        print(f"错误: 输入 {args.input} 未找到。")
        return

    if not input_files:
        print("未找到JSONL文件。")
        return

    # 从staging_bucket参数解析存储桶名称和前缀
    # 预期格式: gs://bucket-name/prefix/ 或 gs://bucket-name
    if args.staging_bucket.startswith("gs://"):
        staging_path = args.staging_bucket[5:]
    else:
        staging_path = args.staging_bucket

    parts = staging_path.split("/", 1)
    staging_bucket_name = parts[0]
    staging_prefix = parts[1] if len(parts) > 1 else ""
    
    if staging_prefix and not staging_prefix.endswith("/"):
        staging_prefix += "/"

    print(f"找到 {len(input_files)} 个文件要处理。")

    # 用于存储所有提交的任务名称
    submitted_job_names = []

    for file_path in input_files:
        file_name = os.path.basename(file_path)
        destination_blob_name = f"{staging_prefix}{file_name}"
        
        # 1. 上传到GCS
        gcs_uri = upload_to_gcs(
            staging_bucket_name,
            file_path,
            destination_blob_name,
            request_timeout=args.upload_timeout,
            retry_deadline=args.upload_retry_deadline,
            chunk_size_mb=args.upload_chunk_size_mb,
        )
        
        if gcs_uri:
            # 2. 提交批量任务
            print(f"正在为 {file_name} 提交任务...")
            job = submit_batch_job(
                project_id=args.project,
                location=args.location,
                model_id=args.model,
                input_uri=gcs_uri,
                output_uri_prefix=args.output_bucket,
                job_display_name=f"gemini-{file_name.replace('.jsonl', '')}-{int(time.time())}"
            )
            
            # 如果任务提交成功，记录任务名称
            if job:
                submitted_job_names.append(job.name)
            
            # 短暂休眠以避免快速提交多个任务时的潜在速率限制
            time.sleep(2)
    
    # 如果提交了多个任务，输出统一的监控命令
    if len(submitted_job_names) > 1:
        print("\n" + "=" * 60)
        print("所有任务已提交完成！您可以运行以下命令同时监控所有任务：")
        job_names_str = " ".join(submitted_job_names)
        print(f"python Gemini/monitor_batch_jobs.py --job_names {job_names_str} --project {args.project} --location {args.location}")
        print("=" * 60)

if __name__ == "__main__":
    main()
