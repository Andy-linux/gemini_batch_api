"""将多来源 R2 快照规范化为 Gemini Batch 输入 CSV。"""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse


OUTPUT_COLUMNS = [
    "custom_id",
    "post_id",
    "image_name",
    "image_index",
    "url",
]
REQUIRED_COLUMNS = ["post_id", "image_name", "image_index", "r2_url"]


def calculate_sha256(path: Path) -> str:
    """计算文件 SHA-256。

    Args:
        path: 文件路径

    Returns:
        十六进制 SHA-256 字符串
    """
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_image_bucket_map(mapping_path: Path) -> Dict[str, str]:
    """加载并校验 hostname 到 GCS 路径的映射。

    Args:
        mapping_path: JSON 映射配置路径

    Returns:
        规范化后的映射字典
    """
    raw_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    if not isinstance(raw_mapping, dict) or not raw_mapping:
        raise ValueError("映射配置必须是非空 JSON 对象")

    normalized: Dict[str, str] = {}
    for raw_hostname, raw_gcs_path in raw_mapping.items():
        hostname = str(raw_hostname).strip().lower()
        gcs_path = str(raw_gcs_path).strip()
        if not hostname:
            raise ValueError("映射配置包含空 hostname")
        if not gcs_path.startswith("gs://"):
            gcs_path = f"gs://{gcs_path.strip('/')}"
        if not urlparse(gcs_path).netloc:
            raise ValueError(f"无效的 GCS 映射: {raw_gcs_path}")
        normalized[hostname] = gcs_path.rstrip("/")
    return normalized


def _build_custom_id(row: Dict[str, str]) -> str:
    """根据 post_id 与 image_index 构造稳定 custom_id。"""
    post_id = str(row.get("post_id", "")).strip()
    image_index = str(row.get("image_index", "")).strip()
    if not post_id or not image_index:
        raise ValueError(
            f"post_id/image_index 不能为空: post_id={post_id!r}, "
            f"image_index={image_index!r}"
        )
    return f"{post_id}_{image_index}"


def prepare_mapped_input(
    input_path: Path,
    output_path: Path,
    mapping_path: Path,
    manifest_path: Path,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """流式规范化输入 CSV，并生成可审计清单。

    Args:
        input_path: 原始交付快照 CSV
        output_path: 规范化 CSV 输出路径
        mapping_path: hostname 到 GCS 路径的 JSON 配置
        manifest_path: 输出清单 JSON 路径
        overwrite: 是否允许覆盖已有输出，默认禁止

    Returns:
        清单字典

    Raises:
        FileExistsError: 目标已存在且未允许覆盖
        ValueError: 输入列、URL 或域名映射无效
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    mapping_path = Path(mapping_path)
    manifest_path = Path(manifest_path)

    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")
    if not mapping_path.exists():
        raise FileNotFoundError(f"映射配置不存在: {mapping_path}")

    for target in (output_path, manifest_path):
        if target.exists() and not overwrite:
            raise FileExistsError(f"目标文件已存在，拒绝覆盖: {target}")

    image_bucket_map = load_image_bucket_map(mapping_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")

    if temporary_output.exists():
        temporary_output.unlink()

    domain_counts: Counter[str] = Counter()
    row_count = 0

    try:
        with input_path.open("r", encoding="utf-8-sig", newline="") as source_file:
            reader = csv.DictReader(source_file)
            missing_columns = [
                column
                for column in REQUIRED_COLUMNS
                if column not in (reader.fieldnames or [])
            ]
            if missing_columns:
                raise ValueError(
                    f"输入 CSV 缺少必要列: {', '.join(missing_columns)}"
                )

            with temporary_output.open(
                "x",
                encoding="utf-8",
                newline="",
            ) as output_file:
                writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
                writer.writeheader()

                for source_row_number, row in enumerate(reader, start=2):
                    r2_url = str(row.get("r2_url", "")).strip()
                    parsed = urlparse(r2_url)
                    hostname = (parsed.hostname or "").lower()
                    if parsed.scheme not in {"http", "https"} or not hostname:
                        raise ValueError(
                            f"第 {source_row_number} 行 r2_url 无效: {r2_url!r}"
                        )
                    if hostname not in image_bucket_map:
                        raise ValueError(
                            f"第 {source_row_number} 行未配置域名映射: {hostname}"
                        )

                    writer.writerow(
                        {
                            "custom_id": _build_custom_id(row),
                            "post_id": str(row["post_id"]).strip(),
                            "image_name": str(row["image_name"]).strip(),
                            "image_index": str(row["image_index"]).strip(),
                            "url": r2_url,
                        }
                    )
                    domain_counts[hostname] += 1
                    row_count += 1

        if overwrite:
            os.replace(temporary_output, output_path)
        else:
            temporary_output.rename(output_path)

        manifest: Dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_path": str(input_path.resolve()),
            "output_path": str(output_path.resolve()),
            "source_sha256": calculate_sha256(input_path),
            "output_sha256": calculate_sha256(output_path),
            "row_count": row_count,
            "columns": OUTPUT_COLUMNS,
            "domain_counts": dict(sorted(domain_counts.items())),
            "image_bucket_map": image_bucket_map,
        }
        manifest_text = json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ) + "\n"
        manifest_temporary = manifest_path.with_suffix(
            manifest_path.suffix + ".tmp"
        )
        manifest_temporary.write_text(manifest_text, encoding="utf-8")
        if overwrite:
            os.replace(manifest_temporary, manifest_path)
        else:
            manifest_temporary.rename(manifest_path)
        return manifest
    except Exception:
        if temporary_output.exists():
            temporary_output.unlink()
        raise


def main() -> None:
    """解析命令行参数并生成规范化输入。"""
    parser = argparse.ArgumentParser(
        description="将多来源 R2 快照规范化为 Gemini Batch 输入 CSV。"
    )
    parser.add_argument("--input", required=True, help="原始交付快照 CSV")
    parser.add_argument("--output", required=True, help="规范化 CSV 输出路径")
    parser.add_argument("--mapping", required=True, help="域名到 GCS 路径的 JSON")
    parser.add_argument("--manifest", required=True, help="输出清单 JSON 路径")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖已有输出；默认拒绝覆盖",
    )
    args = parser.parse_args()

    manifest = prepare_mapped_input(
        input_path=Path(args.input),
        output_path=Path(args.output),
        mapping_path=Path(args.mapping),
        manifest_path=Path(args.manifest),
        overwrite=args.overwrite,
    )
    print(f"输入准备完成，共 {manifest['row_count']} 行。")
    for hostname, count in manifest["domain_counts"].items():
        print(
            f"  {hostname}: {count} -> "
            f"{manifest['image_bucket_map'][hostname]}"
        )
    print(f"输出文件: {manifest['output_path']}")
    print(f"清单文件: {Path(args.manifest).resolve()}")


if __name__ == "__main__":
    main()
