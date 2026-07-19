"""准备 Gallery 裁切管线所需的检测、metadata 与恢复输入。"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, TextIO, Tuple

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .tasks.watermark_detect import WatermarkDetectTask

DEFAULT_MERGED_RESULTS = Path(
    "Gemini/output/watermark_detect/"
    "gallery_first2_r2_20260716_merged/merged_results.jsonl"
)
DEFAULT_FIRST2 = Path(
    r"D:\workspace\2.5数据收集\gallery二次探索\out"
    r"\gallery_first2_r2_delivery_snapshot_20260716"
    r"\first2_r2_delivery_snapshot.parquet"
)
DEFAULT_SELECTED_IMAGES = Path(
    r"D:\workspace\2.5数据收集\gallery二次探索\out"
    r"\gallery_uncut_preferred_r2_inventory_20260716"
    r"\selected_uncut_images.parquet"
)
DEFAULT_FIRST_GROUP = Path(
    r"D:\workspace\2.5数据收集\gallery二次探索\out"
    r"\gallery_category_tag_cover_dataset_20260712\第一批结果整合"
    r"\gallery_category_tag_cover_first_batch_hits_20260716.parquet"
)
DEFAULT_MEDIASTAR_JSONL = Path(
    r"D:\workspace\数据核对\2.0-list\t2i\1media_items"
    r"\多语言media\1media_items_t2i.jsonl"
)
DEFAULT_OUTPUT_DIR = Path(
    "Gemini/output/watermark_detect/"
    "gallery_first2_r2_20260716_cut_inputs_20260720"
)
DEFAULT_RECOVERY_DIR = Path(
    "Gemini/jsonl/watermark_detect/"
    "gallery_first2_r2_20260716_recovery_v3"
)
POST_ID_PATTERN = re.compile(br'"post_id"\s*:\s*"([^"]+)"')
PARSED_SCHEMA = pa.schema(
    [
        pa.field("custom_id", pa.string(), nullable=False),
        pa.field("post_id", pa.string(), nullable=False),
        pa.field("image_index", pa.int32(), nullable=False),
        pa.field("has_watermark", pa.bool_(), nullable=False),
        pa.field("bboxes", pa.string(), nullable=False),
    ]
)

def _recovery_request(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """从结果行还原可重新提交的批量请求。"""
    custom_id = item.get("custom_id")
    request = item.get("request")
    if not custom_id or not isinstance(request, dict):
        return None
    return {"custom_id": str(custom_id), "request": request}

def _candidate_text(response: Dict[str, Any]) -> Optional[str]:
    """提取第一个候选回答的首个文本 part。"""
    candidates = response.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return None
    candidate = candidates[0]
    if not isinstance(candidate, dict):
        return None
    content = candidate.get("content")
    if not isinstance(content, dict):
        return None
    parts = content.get("parts")
    if not isinstance(parts, list):
        return None
    for part in parts:
        if not isinstance(part, dict):
            continue
        text = part.get("text")
        if isinstance(text, str) and text.strip():
            return text
    return None

def classify_result_item(
    item: Dict[str, Any], task: Optional[WatermarkDetectTask] = None
) -> Dict[str, Any]:
    """把一条 Gemini 返回分类为成功、反馈、API 失败或解析失败。

    Args:
        item: Gemini 批量结果行
        task: 可选的水印任务实例

    Returns:
        包含 kind、detection、recovery_request 和 error 的字典
    """
    custom_id = str(item.get("custom_id") or "").strip()
    recovery_request = _recovery_request(item)
    response = item.get("response")
    if not isinstance(response, dict):
        return {
            "kind": "api_failed",
            "custom_id": custom_id,
            "detection": None,
            "recovery_request": recovery_request,
            "error": str(item.get("status") or "response 缺失"),
        }

    candidates = response.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        if "promptFeedback" in response or "prompt_feedback" in response:
            kind = "prompt_feedback"
            error = "promptFeedback"
        else:
            kind = "api_failed"
            error = str(item.get("status") or "候选回答缺失")
        return {
            "kind": kind,
            "custom_id": custom_id,
            "detection": None,
            "recovery_request": recovery_request,
            "error": error,
        }

    text = _candidate_text(response)
    if text is None:
        return {
            "kind": "parse_failed",
            "custom_id": custom_id,
            "detection": None,
            "recovery_request": recovery_request,
            "error": "候选回答缺少文本",
        }

    parser = task or WatermarkDetectTask()
    try:
        parsed = parser.parse_response(text, {"custom_id": custom_id})
        if len(parsed) != 1:
            raise ValueError(f"解析结果数量异常: {len(parsed)}")
        parsed_item = parsed[0]
        has_watermark = parsed_item.get("has_watermark")
        bboxes = parsed_item.get("bboxes")
        if has_watermark is not True and has_watermark is not False:
            raise ValueError(f"has_watermark 非严格布尔值: {has_watermark!r}")
        if not isinstance(bboxes, list):
            raise ValueError("bboxes 不是列表")
        detection = {
            "custom_id": custom_id,
            "has_watermark": "true" if has_watermark else "false",
            "bboxes": json.dumps(bboxes, ensure_ascii=False, separators=(",", ":")),
        }
        return {
            "kind": "success",
            "custom_id": custom_id,
            "detection": detection,
            "recovery_request": None,
            "error": None,
        }
    except Exception as exc:
        return {
            "kind": "parse_failed",
            "custom_id": custom_id,
            "detection": None,
            "recovery_request": recovery_request,
            "error": str(exc),
        }

def complete_duplicate_sample_detections(
    detections: Dict[str, Dict[str, str]],
    sample_urls: Dict[str, str],
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, str]]:
    """为共享完全相同 URL 的缺失 0/1 身份复制已存在检测结果。

    Args:
        detections: custom_id 到检测 CSV 行的映射
        sample_urls: custom_id 到实际样本 URL 的映射

    Returns:
        补齐后的检测映射，以及新 custom_id 到来源 custom_id 的映射
    """
    completed = {key: dict(value) for key, value in detections.items()}
    source_by_url: Dict[str, str] = {}
    for custom_id in detections:
        url = sample_urls.get(custom_id)
        if url:
            source_by_url.setdefault(url, custom_id)

    copied: Dict[str, str] = {}
    for custom_id, url in sample_urls.items():
        if custom_id in completed:
            continue
        source_custom_id = source_by_url.get(url)
        if source_custom_id is None:
            continue
        copied_row = dict(completed[source_custom_id])
        copied_row["custom_id"] = custom_id
        completed[custom_id] = copied_row
        copied[custom_id] = source_custom_id
    return completed, copied

def resolve_post_split(post_id: str, first_ids: Set[str], media_ids: Set[str]) -> int:
    """按第一批、media、剩余的优先级返回 1/2/3。"""
    if post_id in first_ids:
        return 1
    if post_id in media_ids:
        return 2
    return 3

def is_current_deployment_route(post_id: str, image_index: int, url: str) -> bool:
    """判断 URL 是否与当前单域部署的固定模板完全一致。"""
    expected = f"https://data.example-media.test/{post_id}/{image_index}.webp"
    return url == expected

def has_contiguous_zero_based_indices(indices: Iterable[int]) -> bool:
    """判断图片索引是否从 0 开始连续且不重复。"""
    normalized = sorted(set(int(index) for index in indices))
    return bool(normalized) and normalized == list(range(len(normalized)))

def collect_jsonl_post_ids(
    path: Path, allowed_ids: Optional[Set[str]] = None
) -> Dict[str, Any]:
    """流式提取大型 JSONL 的 post_id，不解析其余大字段。

    Args:
        path: JSONL 文件路径
        allowed_ids: 可选的 post 白名单

    Returns:
        包含唯一 post_id 集合、总行数和缺失 post_id 行数的字典
    """
    post_ids: Set[str] = set()
    row_count = 0
    missing_post_id_rows = 0
    with path.open("rb") as handle:
        for raw_line in handle:
            if not raw_line.strip():
                continue
            row_count += 1
            match = POST_ID_PATTERN.search(raw_line[:512])
            if match is None:
                match = POST_ID_PATTERN.search(raw_line)
            if match is None:
                missing_post_id_rows += 1
                continue
            post_id = match.group(1).decode("utf-8").strip()
            if allowed_ids is None or post_id in allowed_ids:
                post_ids.add(post_id)
    return {
        "post_ids": post_ids,
        "row_count": row_count,
        "missing_post_id_rows": missing_post_id_rows,
    }

def _parse_custom_id(custom_id: str) -> Tuple[str, int]:
    """把 custom_id 解析为 post_id 和 image_index。"""
    if "_" not in custom_id:
        raise ValueError(f"custom_id 格式错误: {custom_id!r}")
    post_id, index_text = custom_id.rsplit("_", 1)
    if not post_id:
        raise ValueError(f"custom_id 缺少 post_id: {custom_id!r}")
    try:
        image_index = int(index_text)
    except ValueError as exc:
        raise ValueError(f"custom_id 图片索引错误: {custom_id!r}") from exc
    return post_id, image_index

def _open_recovery_partial(
    partial_dir: Path, file_index: int
) -> Tuple[TextIO, Path]:
    """创建一个恢复批次临时文件。"""
    path = partial_dir / (
        f"WatermarkDetectTask_recovery_batch_{file_index:03d}.jsonl.partial"
    )
    return path.open("w", encoding="utf-8", newline="\n"), path

def stream_parse_results(
    input_path: Path,
    parsed_path: Path,
    recovery_dir: Path,
    errors_path: Path,
    batch_size: int = 50000,
) -> Dict[str, int]:
    """流式解析合并结果，并生成成功 Parquet 与 recovery-v3 JSONL。

    Args:
        input_path: 合并的 Gemini 结果 JSONL
        parsed_path: 成功检测暂存 Parquet
        recovery_dir: 恢复请求输出目录
        errors_path: 失败分类明细 JSONL
        batch_size: 单个恢复 JSONL 的最大请求数

    Returns:
        结果分类统计
    """
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")
    for output_path in (parsed_path, errors_path):
        if output_path.exists():
            raise FileExistsError(f"输出已存在，为避免覆盖请先确认: {output_path}")
    recovery_dir.mkdir(parents=True, exist_ok=True)
    existing_recovery = list(recovery_dir.glob("*.jsonl"))
    if existing_recovery:
        raise FileExistsError(f"恢复目录已有 JSONL: {recovery_dir}")

    parsed_path.parent.mkdir(parents=True, exist_ok=True)
    errors_path.parent.mkdir(parents=True, exist_ok=True)
    parsed_partial = parsed_path.with_suffix(parsed_path.suffix + ".partial")
    errors_partial = errors_path.with_suffix(errors_path.suffix + ".partial")
    partial_dir = recovery_dir / ".partial"
    partial_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "result_rows": 0,
        "parsed_success_rows": 0,
        "prompt_feedback_rows": 0,
        "api_failed_rows": 0,
        "parse_failed_rows": 0,
        "recovery_rows": 0,
        "recovery_files": 0,
    }
    parsed_buffer: List[Dict[str, Any]] = []
    parquet_writer: Optional[pq.ParquetWriter] = None
    recovery_handle: Optional[TextIO] = None
    recovery_partial_paths: List[Path] = []
    current_recovery_rows = 0
    task = WatermarkDetectTask()

    def flush_parsed() -> None:
        nonlocal parquet_writer
        if not parsed_buffer:
            return
        if parquet_writer is None:
            parquet_writer = pq.ParquetWriter(
                parsed_partial, PARSED_SCHEMA, compression="zstd"
            )
        parquet_writer.write_table(pa.Table.from_pylist(parsed_buffer, PARSED_SCHEMA))
        parsed_buffer.clear()

    try:
        with input_path.open("r", encoding="utf-8") as input_handle, errors_partial.open(
            "w", encoding="utf-8", newline="\n"
        ) as error_handle:
            for line_number, line in enumerate(input_handle, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                stats["result_rows"] += 1
                result = classify_result_item(item, task)
                kind = str(result["kind"])
                if kind == "success":
                    detection = dict(result["detection"])
                    post_id, image_index = _parse_custom_id(detection["custom_id"])
                    parsed_buffer.append(
                        {
                            "custom_id": detection["custom_id"],
                            "post_id": post_id,
                            "image_index": image_index,
                            "has_watermark": detection["has_watermark"] == "true",
                            "bboxes": detection["bboxes"],
                        }
                    )
                    stats["parsed_success_rows"] += 1
                    if len(parsed_buffer) >= 50000:
                        flush_parsed()
                    continue

                if kind not in (
                    "prompt_feedback",
                    "api_failed",
                    "parse_failed",
                ):
                    raise ValueError(f"未知结果分类: {kind}")
                stats[f"{kind}_rows"] += 1
                recovery_request = result.get("recovery_request")
                if not isinstance(recovery_request, dict):
                    raise ValueError(
                        f"第 {line_number} 行无法还原恢复请求: {result.get('custom_id')}"
                    )
                if recovery_handle is None or current_recovery_rows >= batch_size:
                    if recovery_handle is not None:
                        recovery_handle.close()
                    stats["recovery_files"] += 1
                    recovery_handle, recovery_partial_path = _open_recovery_partial(
                        partial_dir, stats["recovery_files"]
                    )
                    recovery_partial_paths.append(recovery_partial_path)
                    current_recovery_rows = 0
                recovery_handle.write(
                    json.dumps(recovery_request, ensure_ascii=False) + "\n"
                )
                current_recovery_rows += 1
                stats["recovery_rows"] += 1
                error_handle.write(
                    json.dumps(
                        {
                            "custom_id": result.get("custom_id"),
                            "kind": kind,
                            "error": result.get("error"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        flush_parsed()
        if parquet_writer is None:
            pq.write_table(pa.Table.from_pylist([], PARSED_SCHEMA), parsed_partial)
        else:
            parquet_writer.close()
            parquet_writer = None
        if recovery_handle is not None:
            recovery_handle.close()
            recovery_handle = None

        os.replace(parsed_partial, parsed_path)
        os.replace(errors_partial, errors_path)
        for partial_path in recovery_partial_paths:
            final_name = partial_path.name.removesuffix(".partial")
            os.replace(partial_path, recovery_dir / final_name)
        try:
            partial_dir.rmdir()
        except OSError:
            pass
        return stats
    finally:
        if parquet_writer is not None:
            parquet_writer.close()
        if recovery_handle is not None:
            recovery_handle.close()

def _query_string_set(connection: duckdb.DuckDBPyConnection, query: str) -> Set[str]:
    """把单列 DuckDB 查询流式读取为字符串集合。"""
    values: Set[str] = set()
    reader = connection.execute(query).to_arrow_reader(100000)
    for batch in reader:
        for value in batch.column(0).to_pylist():
            if value is not None:
                values.add(str(value))
    return values

def _sql_path(path: Path) -> str:
    """转义 DuckDB SQL 字符串中的本地路径。"""
    return str(path.resolve()).replace("'", "''")

def _copy_query(
    connection: duckdb.DuckDBPyConnection,
    query: str,
    output_path: Path,
    output_format: str,
    header: bool = True,
) -> None:
    """使用 DuckDB COPY 写出查询结果。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    path_sql = _sql_path(output_path)
    if output_format == "csv":
        header_sql = "TRUE" if header else "FALSE"
        options = f"FORMAT CSV, HEADER {header_sql}"
    elif output_format == "parquet":
        options = "FORMAT PARQUET, COMPRESSION ZSTD"
    else:
        raise ValueError(f"不支持的输出格式: {output_format}")
    connection.execute(f"COPY ({query}) TO '{path_sql}' ({options})")

def build_cut_input_splits(
    parsed_path: Path,
    first2_path: Path,
    selected_images_path: Path,
    first_group_path: Path,
    media_jsonl_path: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    """构建三组裁切输入，并隔离当前部署不兼容的 post。

    Args:
        parsed_path: 已解析的 Gemini 检测 Parquet
        first2_path: 第一/第二张样本快照 Parquet
        selected_images_path: 实际非 cut R2 图片清单 Parquet
        first_group_path: 第一优先级名单 Parquet
        media_jsonl_path: 第二优先级多语言 media JSONL
        output_dir: 输出根目录

    Returns:
        生成清单和数量统计
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    target_names = [
        "split_1_first_batch_hits",
        "split_2_multilingual_media_items",
        "split_3_remaining",
        "manifest.json",
    ]
    for name in target_names:
        if (output_dir / name).exists():
            raise FileExistsError(f"输出已存在，为避免覆盖请先确认: {output_dir / name}")

    work_dir = output_dir / ".work"
    work_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = work_dir / "duckdb_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    connection.execute("SET threads=8")
    connection.execute(f"SET temp_directory='{_sql_path(temp_dir)}'")

    connection.from_parquet(str(first2_path)).create_view("raw_first2")
    connection.from_parquet(str(first_group_path)).create_view("raw_first_group")
    universe_ids = _query_string_set(
        connection, "SELECT DISTINCT post_id::VARCHAR FROM raw_first2"
    )
    first_ids = _query_string_set(
        connection,
        "SELECT DISTINCT post_id::VARCHAR FROM raw_first_group WHERE post_id IS NOT NULL",
    )
    first_ids.intersection_update(universe_ids)
    media_stats = collect_jsonl_post_ids(media_jsonl_path, universe_ids)
    media_ids = media_stats["post_ids"]

    sorted_universe = sorted(
        universe_ids,
        key=lambda value: (int(value) if value.isdigit() else 2**63, value),
    )
    split_ids = [resolve_post_split(post_id, first_ids, media_ids) for post_id in sorted_universe]
    split_table = pa.table(
        {
            "post_id": pa.array(sorted_universe, pa.string()),
            "split_id": pa.array(split_ids, pa.int8()),
        }
    )
    split_path = work_dir / "post_splits.parquet"
    pq.write_table(split_table, split_path, compression="zstd")

    connection.from_parquet(str(parsed_path)).create_view("parsed_detections")
    connection.from_parquet(str(selected_images_path)).create_view("selected_images")
    connection.from_parquet(str(split_path)).create_view("post_splits")

    connection.execute(
        """
        CREATE TEMP TABLE submitted_samples AS
        SELECT
            post_id::VARCHAR AS post_id,
            image_index::INTEGER AS image_index,
            post_id::VARCHAR || '_' || image_index::VARCHAR AS custom_id,
            r2_url
        FROM raw_first2
        """
    )
    connection.execute(
        """
        CREATE TEMP TABLE expected_samples AS
        SELECT
            post_id::VARCHAR AS post_id,
            image_index::INTEGER AS image_index,
            post_id::VARCHAR || '_' || image_index::VARCHAR AS custom_id,
            r2_url
        FROM selected_images
        WHERE image_index IN (0, 1)
        """
    )
    connection.execute(
        """
        CREATE TEMP TABLE url_detections AS
        SELECT
            s.r2_url,
            first(d.has_watermark) AS has_watermark,
            first(d.bboxes) AS bboxes
        FROM parsed_detections d
        JOIN submitted_samples s USING(custom_id)
        GROUP BY s.r2_url
        HAVING count(DISTINCT d.has_watermark::VARCHAR || '|' || d.bboxes) = 1
        """
    )
    connection.execute(
        """
        CREATE TEMP TABLE complete_detections AS
        SELECT
            e.custom_id,
            e.post_id,
            e.image_index,
            coalesce(d.has_watermark, u.has_watermark) AS has_watermark,
            coalesce(d.bboxes, u.bboxes) AS bboxes,
            CASE
                WHEN d.custom_id IS NOT NULL THEN 'exact'
                WHEN u.r2_url IS NOT NULL THEN 'duplicate_url_copy'
                ELSE NULL
            END AS detection_source
        FROM expected_samples e
        LEFT JOIN parsed_detections d USING(custom_id)
        LEFT JOIN url_detections u USING(r2_url)
        """
    )
    connection.execute(
        """
        CREATE TEMP TABLE image_profile AS
        WITH images AS (
            SELECT
                post_id::VARCHAR AS post_id,
                image_index::INTEGER AS image_index,
                r2_url,
                regexp_extract(r2_url, '^https://([^/]+)', 1) AS source_host
            FROM selected_images
        )
        SELECT
            post_id,
            count(*)::BIGINT AS image_count,
            count(DISTINCT image_index)::BIGINT AS distinct_image_count,
            min(image_index)::INTEGER AS min_image_index,
            max(image_index)::INTEGER AS max_image_index,
            (
                min(image_index) = 0
                AND count(*) = count(DISTINCT image_index)
                AND max(image_index) + 1 = count(*)
            ) AS contiguous,
            bool_and(
                r2_url = 'https://data.example-media.test/'
                    || post_id || '/' || image_index::VARCHAR || '.webp'
            ) AS default_route_compatible,
            count(DISTINCT source_host)::INTEGER AS source_host_count,
            string_agg(DISTINCT source_host, '|' ORDER BY source_host) AS source_hosts
        FROM images
        GROUP BY post_id
        """
    )
    connection.execute(
        """
        CREATE TEMP TABLE sample_profile AS
        SELECT
            e.post_id,
            count(*)::INTEGER AS expected_sample_count,
            count(c.has_watermark)::INTEGER AS successful_sample_count,
            count(*) FILTER (
                WHERE c.detection_source = 'duplicate_url_copy'
            )::INTEGER AS copied_sample_count
        FROM expected_samples e
        LEFT JOIN complete_detections c USING(custom_id)
        GROUP BY e.post_id
        """
    )
    connection.execute(
        """
        CREATE TEMP TABLE post_profile AS
        SELECT
            p.post_id,
            p.split_id,
            i.image_count,
            i.distinct_image_count,
            i.min_image_index,
            i.max_image_index,
            i.contiguous,
            i.default_route_compatible,
            i.source_host_count,
            i.source_hosts,
            coalesce(s.expected_sample_count, 0) AS expected_sample_count,
            coalesce(s.successful_sample_count, 0) AS successful_sample_count,
            coalesce(s.copied_sample_count, 0) AS copied_sample_count,
            (
                coalesce(s.expected_sample_count, 0) > 0
                AND coalesce(s.successful_sample_count, 0)
                    = coalesce(s.expected_sample_count, 0)
            ) AS detection_complete
        FROM post_splits p
        JOIN image_profile i USING(post_id)
        LEFT JOIN sample_profile s USING(post_id)
        """
    )

    split_names = {
        1: "split_1_first_batch_hits",
        2: "split_2_multilingual_media_items",
        3: "split_3_remaining",
    }
    split_counts: Dict[str, Dict[str, int]] = {}
    order_sql = "ORDER BY try_cast(p.post_id AS BIGINT), p.post_id"
    detection_order_sql = (
        "ORDER BY try_cast(p.post_id AS BIGINT), p.post_id, c.image_index"
    )
    for split_id, split_name in split_names.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=False)
        eligible = (
            f"p.split_id = {split_id} AND p.contiguous AND p.detection_complete"
        )
        detection_query = f"""
            SELECT c.custom_id, c.has_watermark, c.bboxes
            FROM complete_detections c
            JOIN post_profile p USING(post_id)
            WHERE {eligible}
            {detection_order_sql}
        """
        metadata_query = f"""
            SELECT p.post_id, p.image_count::INTEGER AS downloaded_count
            FROM post_profile p
            WHERE {eligible}
            {order_sql}
        """
        ids_query = f"""
            SELECT p.post_id
            FROM post_profile p
            WHERE {eligible}
            {order_sql}
        """
        routes_query = f"""
            SELECT
                p.post_id,
                p.image_count,
                p.contiguous,
                p.default_route_compatible,
                p.source_host_count,
                p.source_hosts,
                p.expected_sample_count,
                p.successful_sample_count,
                p.copied_sample_count,
                p.detection_complete
            FROM post_profile p
            WHERE p.split_id = {split_id}
            {order_sql}
        """
        _copy_query(
            connection,
            detection_query,
            split_dir / "watermark_detection.csv",
            "csv",
        )
        _copy_query(
            connection,
            metadata_query,
            split_dir / "post_metadata.parquet",
            "parquet",
        )
        _copy_query(
            connection, ids_query, split_dir / "post_ids.txt", "csv", header=False
        )
        _copy_query(
            connection,
            routes_query,
            split_dir / "source_routes.parquet",
            "parquet",
        )

        current_dir = split_dir / "current_deployment"
        current_dir.mkdir(parents=True, exist_ok=False)
        current_eligible = eligible + " AND p.default_route_compatible"
        _copy_query(
            connection,
            detection_query.replace(eligible, current_eligible),
            current_dir / "watermark_detection.csv",
            "csv",
        )
        _copy_query(
            connection,
            metadata_query.replace(eligible, current_eligible),
            current_dir / "post_metadata.parquet",
            "parquet",
        )
        _copy_query(
            connection,
            ids_query.replace(eligible, current_eligible),
            current_dir / "post_ids.txt",
            "csv",
            header=False,
        )
        all_routes_posts = connection.execute(
            f"SELECT count(*) FROM post_profile p WHERE {eligible}"
        ).fetchone()[0]
        current_posts = connection.execute(
            f"SELECT count(*) FROM post_profile p WHERE {current_eligible}"
        ).fetchone()[0]
        split_counts[str(split_id)] = {
            "all_routes_posts": int(all_routes_posts),
            "current_deployment_posts": int(current_posts),
        }

    quarantine_queries = {
        "noncontiguous_post_ids.txt": "NOT p.contiguous",
        "incomplete_detection_post_ids.txt": "NOT p.detection_complete",
        "routing_required_post_ids.txt": (
            "p.contiguous AND p.detection_complete AND NOT p.default_route_compatible"
        ),
    }
    quarantine_counts: Dict[str, int] = {}
    for filename, condition in quarantine_queries.items():
        query = f"""
            SELECT p.post_id FROM post_profile p
            WHERE {condition}
            {order_sql}
        """
        _copy_query(
            connection, query, output_dir / filename, "csv", header=False
        )
        quarantine_counts[filename] = int(
            connection.execute(
                f"SELECT count(*) FROM post_profile p WHERE {condition}"
            ).fetchone()[0]
        )

    profile_path = output_dir / "post_profile.parquet"
    _copy_query(
        connection,
        "SELECT * FROM post_profile ORDER BY try_cast(post_id AS BIGINT), post_id",
        profile_path,
        "parquet",
    )
    copied_samples = int(
        connection.execute(
            "SELECT count(*) FROM complete_detections WHERE detection_source='duplicate_url_copy'"
        ).fetchone()[0]
    )
    profile_posts = int(connection.execute("SELECT count(*) FROM post_profile").fetchone()[0])
    manifest: Dict[str, Any] = {
        "universe_posts": len(universe_ids),
        "profile_posts": profile_posts,
        "first_group_posts_in_universe": len(first_ids),
        "media_jsonl_rows": int(media_stats["row_count"]),
        "media_jsonl_missing_post_id_rows": int(
            media_stats["missing_post_id_rows"]
        ),
        "media_posts_in_universe": len(media_ids),
        "copied_duplicate_sample_rows": copied_samples,
        "split_counts": split_counts,
        "quarantine_counts": quarantine_counts,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    connection.close()
    return manifest

def run_preparation(
    merged_results_path: Path,
    first2_path: Path,
    selected_images_path: Path,
    first_group_path: Path,
    media_jsonl_path: Path,
    output_dir: Path,
    recovery_dir: Path,
    recovery_batch_size: int = 50000,
) -> Dict[str, Any]:
    """执行结果解析、第三批恢复输入生成和三组裁切输入构建。

    Args:
        merged_results_path: 两轮合并后的 Gemini 结果 JSONL
        first2_path: 已提交 0/1 样本快照 Parquet
        selected_images_path: 全量选中非 cut 图片 Parquet
        first_group_path: 第一优先级 post 名单 Parquet
        media_jsonl_path: 多语言 media JSONL
        output_dir: 三组裁切输入输出目录
        recovery_dir: 第三批恢复 JSONL 输出目录
        recovery_batch_size: 单个恢复 JSONL 的最大请求数

    Returns:
        解析统计与分组统计合并后的最终清单
    """
    required_inputs = {
        "两轮合并结果": merged_results_path,
        "0/1 样本快照": first2_path,
        "全量图片清单": selected_images_path,
        "第一优先级名单": first_group_path,
        "多语言 media 名单": media_jsonl_path,
    }
    missing = [
        f"{label}: {path}"
        for label, path in required_inputs.items()
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("缺少输入文件:\n" + "\n".join(missing))

    output_dir = output_dir.resolve()
    recovery_dir = recovery_dir.resolve()
    parsed_path = output_dir / ".work" / "parsed_detections.parquet"
    errors_path = output_dir / "failed_result_details.jsonl"

    print(f"开始解析 Gemini 合并结果: {merged_results_path}", flush=True)
    parse_stats = stream_parse_results(
        input_path=merged_results_path,
        parsed_path=parsed_path,
        recovery_dir=recovery_dir,
        errors_path=errors_path,
        batch_size=recovery_batch_size,
    )
    print(
        "Gemini 结果解析完成: "
        f"成功 {parse_stats['parsed_success_rows']:,}，"
        f"第三批待恢复 {parse_stats['recovery_rows']:,}",
        flush=True,
    )

    print("开始扫描外部名单、全量图片索引并构建三组输入。", flush=True)
    split_manifest = build_cut_input_splits(
        parsed_path=parsed_path,
        first2_path=first2_path,
        selected_images_path=selected_images_path,
        first_group_path=first_group_path,
        media_jsonl_path=media_jsonl_path,
        output_dir=output_dir,
    )
    final_manifest: Dict[str, Any] = dict(split_manifest)
    final_manifest["result_parsing"] = parse_stats
    final_manifest["paths"] = {
        "merged_results": str(merged_results_path.resolve()),
        "first2": str(first2_path.resolve()),
        "selected_images": str(selected_images_path.resolve()),
        "first_group": str(first_group_path.resolve()),
        "media_jsonl": str(media_jsonl_path.resolve()),
        "output_dir": str(output_dir),
        "recovery_dir": str(recovery_dir),
        "failed_result_details": str(errors_path),
        "parsed_detections": str(parsed_path),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_partial = manifest_path.with_suffix(".json.partial")
    manifest_partial.write_text(
        json.dumps(final_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(manifest_partial, manifest_path)
    print(f"全部输入已生成: {output_dir}", flush=True)
    return final_manifest

def build_argument_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="把两轮 Gemini 水印结果拆成三组裁切输入，并生成第三批恢复任务。"
    )
    parser.add_argument(
        "--merged-results",
        type=Path,
        default=DEFAULT_MERGED_RESULTS,
        help="两轮合并后的 merged_results.jsonl",
    )
    parser.add_argument(
        "--first2",
        type=Path,
        default=DEFAULT_FIRST2,
        help="0/1 样本快照 Parquet",
    )
    parser.add_argument(
        "--selected-images",
        type=Path,
        default=DEFAULT_SELECTED_IMAGES,
        help="全量选中非 cut 图片 Parquet",
    )
    parser.add_argument(
        "--first-group",
        type=Path,
        default=DEFAULT_FIRST_GROUP,
        help="第一优先级名单 Parquet",
    )
    parser.add_argument(
        "--media-jsonl",
        type=Path,
        default=DEFAULT_MEDIASTAR_JSONL,
        help="第二优先级多语言 media JSONL",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="三组裁切输入输出目录",
    )
    parser.add_argument(
        "--recovery-dir",
        type=Path,
        default=DEFAULT_RECOVERY_DIR,
        help="第三批恢复 JSONL 输出目录",
    )
    parser.add_argument(
        "--recovery-batch-size",
        type=int,
        default=50000,
        help="单个恢复 JSONL 最大请求数（默认 50000）",
    )
    return parser

def main() -> None:
    """执行命令行入口。"""
    args = build_argument_parser().parse_args()
    manifest = run_preparation(
        merged_results_path=args.merged_results,
        first2_path=args.first2,
        selected_images_path=args.selected_images,
        first_group_path=args.first_group,
        media_jsonl_path=args.media_jsonl,
        output_dir=args.output_dir,
        recovery_dir=args.recovery_dir,
        recovery_batch_size=args.recovery_batch_size,
    )
    print(
        json.dumps(
            {
                "split_counts": manifest["split_counts"],
                "quarantine_counts": manifest["quarantine_counts"],
                "result_parsing": manifest["result_parsing"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )

if __name__ == "__main__":
    main()
