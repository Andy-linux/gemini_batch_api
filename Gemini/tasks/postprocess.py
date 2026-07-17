"""
watermark 坐标后处理流程。

将模型原始响应字符串（约定 0-1000 坐标空间，顺序 y_min, x_min, y_max, x_max）
转换为归一化的 [0.0, 1.0] bbox 列表，并应用几何清洗规则：

1. 解析字符串 -> bbox 整数元组列表
2. 合并重叠 bbox
3. 边缘贴边扩展
4. 小框扩展
5. 长边方向额外扩展
6. 归一化到 [0, 1] 并保留 4 位小数

全链路统一使用 (y1, x1, y2, x2) 顺序。
"""

import logging
import re
from typing import List, Tuple


logger = logging.getLogger(__name__)


# 默认参数（与隔壁项目行为保持一致）
COORD_SCALE = 1000
EDGE_THRESHOLD = 50
SMALL_THRESHOLD = 50
SMALL_EXTENSION = 20
LONG_SIDE_EXTRA_EXTENSION = 10


BBox = Tuple[int, int, int, int]  # (y1, x1, y2, x2)，即 (y_min, x_min, y_max, x_max)


def parse_bbox_string(bbox_str: str) -> List[BBox]:
    """解析形如 "[(34, 12, 890, 567)]" 的字符串，顺序 (y_min, x_min, y_max, x_max)。"""
    if not bbox_str:
        return []

    text = bbox_str.strip()
    if text == "[]":
        return []

    try:
        tuples = re.findall(
            r"\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)",
            text,
        )
        bboxes = []
        for a, b, c, d in tuples:
            y1, x1, y2, x2 = int(a), int(b), int(c), int(d)
            if y1 > y2:
                y1, y2 = y2, y1
            if x1 > x2:
                x1, x2 = x2, x1
            bboxes.append((y1, x1, y2, x2))
        return bboxes
    except Exception as e:
        logger.warning("parse_bbox_string failed: %r | input=%r", e, bbox_str)
        return []


def _has_overlap(a: BBox, b: BBox) -> bool:
    # (y1, x1, y2, x2)
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _merge_two(a: BBox, b: BBox) -> BBox:
    # (y1, x1, y2, x2)
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def merge_overlapping(bboxes: List[BBox]) -> List[BBox]:
    """贪心聚类合并：只要重叠就持续合并。"""
    remaining = list(bboxes)
    merged = []

    while remaining:
        current = remaining.pop(0)
        changed = True
        while changed:
            changed = False
            still_remaining = []
            for other in remaining:
                if _has_overlap(current, other):
                    current = _merge_two(current, other)
                    changed = True
                else:
                    still_remaining.append(other)
            remaining = still_remaining
        merged.append(current)

    return merged


def expand_to_edge(bbox: BBox, threshold: int, max_coord: int) -> BBox:
    """如果靠近边缘，则扩展到边界。坐标顺序 (y1, x1, y2, x2)。"""
    y1, x1, y2, x2 = bbox
    if y1 <= threshold:
        y1 = 0
    if y2 >= max_coord - threshold:
        y2 = max_coord
    if x1 <= threshold:
        x1 = 0
    if x2 >= max_coord - threshold:
        x2 = max_coord
    return y1, x1, y2, x2


def expand_small(bbox: BBox, threshold: int, extension: int, max_coord: int) -> BBox:
    """对小框做扩展，避免过紧框选。坐标顺序 (y1, x1, y2, x2)。"""
    y1, x1, y2, x2 = bbox
    height = y2 - y1
    width = x2 - x1

    if height < threshold:
        y1 = max(0, y1 - extension)
        y2 = min(max_coord, y2 + extension)

    if width < threshold:
        x1 = max(0, x1 - extension)
        x2 = min(max_coord, x2 + extension)

    return y1, x1, y2, x2


def expand_long_side(bbox: BBox, extra_extension: int, max_coord: int) -> BBox:
    """沿长边方向额外扩展，提升细长水印覆盖率。坐标顺序 (y1, x1, y2, x2)。"""
    if extra_extension <= 0:
        return bbox

    y1, x1, y2, x2 = bbox
    height = y2 - y1
    width = x2 - x1

    if width > height:
        x1 = max(0, x1 - extra_extension)
        x2 = min(max_coord, x2 + extra_extension)
    elif height > width:
        y1 = max(0, y1 - extra_extension)
        y2 = min(max_coord, y2 + extra_extension)

    return y1, x1, y2, x2


def normalise(bbox: BBox, scale: int) -> List[float]:
    """将 0-scale 空间坐标归一化为 0-1，输出顺序 [y_min, x_min, y_max, x_max]。"""
    return [round(max(0.0, min(1.0, value / scale)), 4) for value in bbox]


def postprocess_bboxes(
    bbox_raw: str,
    coord_scale: int = COORD_SCALE,
    do_merge: bool = True,
    do_expand_to_edge: bool = True,
    edge_threshold: int = EDGE_THRESHOLD,
    do_expand_small: bool = True,
    small_threshold: int = SMALL_THRESHOLD,
    small_extension: int = SMALL_EXTENSION,
    do_expand_long_side: bool = True,
    long_side_extra_extension: int = LONG_SIDE_EXTRA_EXTENSION,
) -> Tuple[List[List[float]], bool]:
    """
    对单条原始 bbox 字符串执行完整后处理。

    Args:
        bbox_raw: 原始响应字符串，如 "[(34, 12, 890, 567)]" 或 "[]"，顺序 (y_min, x_min, y_max, x_max)
        coord_scale: 坐标空间尺度（默认 1000）
        do_merge: 是否合并重叠框
        do_expand_to_edge: 是否做贴边扩展
        edge_threshold: 贴边阈值
        do_expand_small: 是否做小框扩展
        small_threshold: 小框阈值
        small_extension: 小框扩展量
        do_expand_long_side: 是否做长边方向额外扩展
        long_side_extra_extension: 长边方向单边额外扩展量

    Returns:
        (bbox_norm, has_watermark)
        bbox_norm: [[y_min, x_min, y_max, x_max], ...]，范围 [0, 1]
        has_watermark: 是否检测到水印
    """
    if coord_scale <= 1:
        raise ValueError("coord_scale 必须大于 1")

    max_coord = coord_scale - 1

    # 1) Parse
    bboxes = parse_bbox_string(bbox_raw)
    if not bboxes:
        return [], False

    # 2) Merge
    if do_merge and len(bboxes) > 1:
        bboxes = merge_overlapping(bboxes)

    # 3) 4) 5) Adjust
    adjusted = []
    for bbox in bboxes:
        if do_expand_small:
            bbox = expand_small(bbox, small_threshold, small_extension, max_coord)
        if do_expand_long_side:
            bbox = expand_long_side(bbox, long_side_extra_extension, max_coord)
        if do_expand_to_edge:
            bbox = expand_to_edge(bbox, edge_threshold, max_coord)
        adjusted.append(bbox)

    # 6) Normalise
    bbox_norm = [normalise(b, coord_scale) for b in adjusted]
    return bbox_norm, True
