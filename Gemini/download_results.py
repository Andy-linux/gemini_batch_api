import argparse
import os
import json
from datetime import datetime
from google.cloud import storage

def load_download_record(output_dir):
    """加载下载记录文件"""
    record_file = os.path.join(output_dir, ".download_record.json")
    if os.path.exists(record_file):
        with open(record_file, 'r') as f:
            return json.load(f)
    return {"downloaded_batches": {}, "batch_counter": 0}

def save_download_record(output_dir, record):
    """保存下载记录文件"""
    record_file = os.path.join(output_dir, ".download_record.json")
    with open(record_file, 'w') as f:
        json.dump(record, f, indent=2)

def sanitize_filename(filename):
    """清理文件名，移除或替换Windows不支持的字符"""
    # 替换Windows不支持的字符
    replacements = {
        ':': '_',
        '<': '_',
        '>': '_',
        '"': '_',
        '|': '_',
        '?': '_',
        '*': '_'
    }
    
    for old, new in replacements.items():
        filename = filename.replace(old, new)
    
    return filename

def extract_timestamp_from_path(gcs_path):
    """从GCS路径中提取时间戳，例如从 prediction-model-2025-11-23T08:33:10.755123Z 中提取"""
    parts = gcs_path.split('/')
    for part in parts:
        if part.startswith('prediction-model-'):
            # 提取时间戳部分
            timestamp = part.replace('prediction-model-', '')
            return timestamp
    return None

def generate_safe_batch_dir_name(gcs_path, counter):
    """生成安全的本地目录名"""
    timestamp = extract_timestamp_from_path(gcs_path)
    if timestamp:
        # 使用清理后的时间戳作为目录名
        safe_timestamp = sanitize_filename(timestamp)
        return f"batch_{counter:03d}_{safe_timestamp}"
    else:
        # 如果无法提取时间戳，使用计数器
        return f"batch_{counter:03d}"

def download_results(bucket_name, prefix, output_dir, incremental=True):
    """
    从GCS下载结果文件(JSONL)到本地目录，支持增量下载和避免文件覆盖。
    
    Args:
        bucket_name: GCS存储桶名称
        prefix: GCS前缀路径
        output_dir: 本地输出目录
        incremental: 是否启用增量下载模式
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载下载记录
    download_record = load_download_record(output_dir)
    downloaded_batches = download_record.get("downloaded_batches", {})
    batch_counter = download_record.get("batch_counter", 0)

    # 初始化GCS客户端
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)

    print(f"正在列出 gs://{bucket_name}/{prefix} 中的文件...")
    
    # 确保前缀是干净的（没有前导斜杠）
    if prefix.startswith("/"):
        prefix = prefix[1:]
        
    # 首先获取所有子目录（时间戳目录）
    blobs = bucket.list_blobs(prefix=prefix, delimiter='/')
    prefixes = set()
    
    # 收集所有子目录
    for _ in blobs:
        pass  # 这个循环是为了触发prefixes的填充
    
    # 获取所有子目录
    subdirs = list(blobs.prefixes)
    
    if not subdirs:
        # 如果没有子目录，可能是直接在prefix目录下的文件
        subdirs = [prefix.rstrip('/')]
    
    total_downloaded = 0
    new_batches = []
    
    for subdir in subdirs:
        # 提取时间戳
        timestamp = extract_timestamp_from_path(subdir)
        if not timestamp:
            # 如果无法提取时间戳，使用目录名作为标识
            batch_id = subdir.strip('/').replace('/', '_')
        else:
            batch_id = f"prediction-model-{timestamp}"
        
        # 检查是否已经下载过这个批次
        if incremental and batch_id in downloaded_batches:
            print(f"跳过已下载的批次: {batch_id}")
            continue
        
        # 先扫描文件，确认有内容再创建本地目录
        batch_blobs_list = [
            blob for blob in bucket.list_blobs(prefix=subdir)
            if blob.name.endswith(".jsonl")
        ]

        if not batch_blobs_list:
            print(f"批次 {batch_id} 在 GCS 下未找到 JSONL 文件，跳过目录创建")
            continue

        # 生成安全的本地目录名，确认有文件后再创建
        batch_counter += 1
        local_batch_dir_name = generate_safe_batch_dir_name(subdir, batch_counter)
        local_batch_dir = os.path.join(output_dir, local_batch_dir_name)
        os.makedirs(local_batch_dir, exist_ok=True)

        batch_downloaded = 0
        for blob in batch_blobs_list:
            # 保持相对路径结构
            relative_path = os.path.relpath(blob.name, subdir)
            local_path = os.path.join(local_batch_dir, relative_path)

            # 确保本地文件的目录存在
            os.makedirs(os.path.dirname(local_path), exist_ok=True)

            print(f"正在下载 {blob.name} 到 {local_path}...")
            blob.download_to_filename(local_path)
            batch_downloaded += 1
        
        if batch_downloaded > 0:
            print(f"已下载批次 {batch_id}: {batch_downloaded} 个文件到 {local_batch_dir_name}")
            total_downloaded += batch_downloaded
            new_batches.append(batch_id)
            
            # 更新下载记录，存储GCS路径与本地目录的映射
            downloaded_batches[batch_id] = {
                "gcs_path": subdir,
                "local_dir": local_batch_dir_name,
                "download_time": datetime.now().isoformat()
            }
    
    # 更新下载记录
    if new_batches:
        download_record["downloaded_batches"] = downloaded_batches
        download_record["batch_counter"] = batch_counter
        download_record["last_download"] = datetime.now().isoformat()
        save_download_record(output_dir, download_record)
        print(f"更新下载记录，新增 {len(new_batches)} 个批次")
    
    if total_downloaded == 0:
        if incremental:
            print("没有找到新的下载内容")
        else:
            print(f"在 gs://{bucket_name}/{prefix} 中未找到JSONL文件")
    else:
        print(f"总共下载了 {total_downloaded} 个文件到 {output_dir}")

def main():
    """主函数，处理结果下载"""
    parser = argparse.ArgumentParser(description="从GCS下载Gemini批量结果，支持增量下载。")
    parser.add_argument("--bucket","-b", required=True, help="包含结果的GCS存储桶路径 (例如: gs://my-bucket/results)")
    parser.add_argument("--output_dir","-o", default="Gemini/output", help="本地输出目录。")
    parser.add_argument("--full_download", action="store_true", help="强制下载所有文件，忽略增量下载设置。")

    args = parser.parse_args()

    # 处理bucket参数
    full_path = args.bucket
    if full_path.startswith("gs://"):
        full_path = full_path[5:]
    
    parts = full_path.split("/", 1)
    bucket_name = parts[0]
    prefix = parts[1] if len(parts) > 1 else ""
    
    # 确保prefix以/结尾（如果非空），以便准确匹配目录
    if prefix and not prefix.endswith("/"):
        prefix += "/"

    print(f"从 gs://{bucket_name}/{prefix} 下载结果...")
    
    # 如果指定了full_download，则禁用增量下载
    incremental = not args.full_download
    if args.full_download:
        print("启用完整下载模式，将下载所有文件")
    else:
        print("启用增量下载模式，只下载新文件")
    
    download_results(bucket_name, prefix, args.output_dir, incremental)

if __name__ == "__main__":
    main()