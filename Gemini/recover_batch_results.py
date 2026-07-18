"""下载批量结果并从未完成请求生成可恢复输入。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

from google.cloud import storage

def _has_usable_response(item: Dict[str, object]) -> bool:
    """判断结果是否包含可供任务解析器使用的候选回答。"""
    response = item.get("response")
    if not isinstance(response, dict):
        return False
    candidates = response.get("candidates")
    return isinstance(candidates, list) and bool(candidates)

def _read_jsonl_ids(path: Path) -> Set[str]:
    """读取JSONL中的custom_id集合。"""
    ids: Set[str] = set()
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            custom_id = item.get("custom_id")
            if not custom_id:
                raise ValueError(f"{path} 第{line_number}行缺少custom_id")
            if custom_id in ids:
                raise ValueError(f"{path} 出现重复custom_id: {custom_id}")
            ids.add(custom_id)
    return ids

def _load_success_ids(success_files: Iterable[Path]) -> Set[str]:
    """读取已经过滤出的成功结果custom_id。"""
    success_ids: Set[str] = set()
    for path in success_files:
        with path.open("rb") as handle:
            for line_number, raw_line in enumerate(handle, 1):
                item = json.loads(raw_line)
                custom_id = item.get("custom_id")
                if not custom_id:
                    raise ValueError(f"{path} 第{line_number}行缺少custom_id")
                if custom_id in success_ids:
                    raise ValueError(f"成功结果出现重复custom_id: {custom_id}")
                success_ids.add(custom_id)
    return success_ids

def _stream_success_results(
    bucket_name: str,
    gcs_prefix: str,
    success_dir: Path,
    client: storage.Client,
) -> Dict[str, int]:
    """按GCS结果对象提取成功响应，已完成对象可安全续跑。"""
    success_dir.mkdir(parents=True, exist_ok=True)
    state_path = success_dir / ".download_state.json"
    state: Dict[str, object] = {}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    completed = state.get("completed_blobs", {})
    if not isinstance(completed, dict):
        raise ValueError(f"下载状态文件格式错误: {state_path}")

    blobs = sorted(client.list_blobs(bucket_name, prefix=gcs_prefix), key=lambda blob: blob.name)
    if not blobs:
        raise FileNotFoundError(f"未找到GCS结果对象: gs://{bucket_name}/{gcs_prefix}")

    total_rows = 0
    success_rows = 0
    non_success_rows = 0
    for index, blob in enumerate(blobs, 1):
        output_path = success_dir / f"successful_part_{index:03d}.jsonl"
        if blob.name in completed and output_path.exists():
            stats = completed[blob.name]
            total_rows += int(stats["total_rows"])
            success_rows += int(stats["success_rows"])
            non_success_rows += int(stats["non_success_rows"])
            print(f"跳过已完成结果对象 {index}/{len(blobs)}: {blob.name}", flush=True)
            continue

        partial_path = output_path.with_suffix(".jsonl.partial")
        if partial_path.exists():
            partial_path.unlink()
        blob_total = 0
        blob_success = 0
        blob_non_success = 0
        print(f"读取GCS结果对象 {index}/{len(blobs)}: {blob.name}", flush=True)
        with partial_path.open("wb") as output_handle:
            with blob.open("rb", chunk_size=8 * 1024 * 1024) as input_handle:
                for raw_line in input_handle:
                    if not raw_line.strip():
                        continue
                    item = json.loads(raw_line)
                    custom_id = item.get("custom_id")
                    if not custom_id:
                        raise ValueError(f"结果对象缺少custom_id: {blob.name}")
                    blob_total += 1
                    if _has_usable_response(item):
                        output_handle.write(raw_line if raw_line.endswith(b"\n") else raw_line + b"\n")
                        blob_success += 1
                    else:
                        blob_non_success += 1
        os.replace(partial_path, output_path)
        completed[blob.name] = {
            "output_file": output_path.name,
            "total_rows": blob_total,
            "success_rows": blob_success,
            "non_success_rows": blob_non_success,
        }
        state["completed_blobs"] = completed
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        total_rows += blob_total
        success_rows += blob_success
        non_success_rows += blob_non_success
        print(
            f"完成对象 {index}/{len(blobs)}: 总行={blob_total}, 成功={blob_success}, 未成功={blob_non_success}",
            flush=True,
        )

    return {
        "result_rows": total_rows,
        "successful_rows": success_rows,
        "non_success_rows": non_success_rows,
        "result_objects": len(blobs),
    }

def _generate_recovery_inputs(
    source_dir: Path,
    recovery_dir: Path,
    success_ids: Set[str],
    batch_size: int,
) -> Dict[str, int]:
    """按成功ID差集生成较小的恢复JSONL批次。"""
    recovery_dir.mkdir(parents=True, exist_ok=True)
    existing_files = list(recovery_dir.glob("*.jsonl"))
    if existing_files:
        raise FileExistsError(f"恢复目录已有JSONL，为避免覆盖请先确认: {recovery_dir}")

    source_files = sorted(source_dir.glob("*.jsonl"))
    if not source_files:
        raise FileNotFoundError(f"未找到原始JSONL: {source_dir}")

    original_ids: Set[str] = set()
    original_rows = 0
    recovery_rows = 0
    recovery_files = 0
    current_handle = None
    current_count = 0
    try:
        for source_path in source_files:
            print(f"扫描原始请求: {source_path.name}", flush=True)
            with source_path.open("rb") as source_handle:
                for line_number, raw_line in enumerate(source_handle, 1):
                    if not raw_line.strip():
                        continue
                    item = json.loads(raw_line)
                    custom_id = item.get("custom_id")
                    if not custom_id:
                        raise ValueError(f"{source_path} 第{line_number}行缺少custom_id")
                    if custom_id in original_ids:
                        raise ValueError(f"原始请求出现重复custom_id: {custom_id}")
                    original_ids.add(custom_id)
                    original_rows += 1
                    if custom_id in success_ids:
                        continue
                    if current_handle is None or current_count >= batch_size:
                        if current_handle is not None:
                            current_handle.close()
                        recovery_files += 1
                        current_count = 0
                        output_path = recovery_dir / f"WatermarkDetectTask_recovery_batch_{recovery_files:03d}.jsonl"
                        current_handle = output_path.open("wb")
                    current_handle.write(raw_line if raw_line.endswith(b"\n") else raw_line + b"\n")
                    current_count += 1
                    recovery_rows += 1
    finally:
        if current_handle is not None:
            current_handle.close()

    if original_ids & success_ids != success_ids:
        raise ValueError(f"成功结果中有{len(success_ids - original_ids)}个custom_id不在原始请求")
    if recovery_rows != original_rows - len(success_ids):
        raise ValueError("恢复输入数量与成功ID差集不一致")
    return {
        "original_rows": original_rows,
        "successful_rows": len(success_ids),
        "recovery_rows": recovery_rows,
        "recovery_files": recovery_files,
    }

def run_recovery(
    project_id: str,
    bucket_name: str,
    gcs_output_prefix: str,
    source_dir: Path,
    success_dir: Path,
    recovery_dir: Path,
    batch_size: int,
) -> Dict[str, object]:
    """执行结果筛选和恢复输入生成。"""
    client = storage.Client(project=project_id)
    result_stats = _stream_success_results(bucket_name, gcs_output_prefix, success_dir, client)
    success_files = sorted(success_dir.glob("successful_part_*.jsonl"))
    success_ids = _load_success_ids(success_files)
    recovery_stats = _generate_recovery_inputs(source_dir, recovery_dir, success_ids, batch_size)
    manifest = {
        "project_id": project_id,
        "gcs_output_prefix": f"gs://{bucket_name}/{gcs_output_prefix}",
        "source_dir": str(source_dir),
        "successful_output_dir": str(success_dir),
        "recovery_input_dir": str(recovery_dir),
        "batch_size": batch_size,
        "result_stats": result_stats,
        "recovery_stats": recovery_stats,
    }
    manifest_path = success_dir.parent / "recovery_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("恢复数据生成完成:", json.dumps(manifest, ensure_ascii=False), flush=True)
    return manifest

def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="提取成功批量结果并生成未完成请求恢复输入")
    parser.add_argument("--project", default="kokorolab")
    parser.add_argument("--bucket", default="demo-batch-bucket")
    parser.add_argument("--gcs_output_prefix", required=True)
    parser.add_argument("--source_dir", required=True)
    parser.add_argument("--success_dir", required=True)
    parser.add_argument("--recovery_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=50000)
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch_size必须大于0")
    run_recovery(
        project_id=args.project,
        bucket_name=args.bucket,
        gcs_output_prefix=args.gcs_output_prefix,
        source_dir=Path(args.source_dir),
        success_dir=Path(args.success_dir),
        recovery_dir=Path(args.recovery_dir),
        batch_size=args.batch_size,
    )

if __name__ == "__main__":
    main()
