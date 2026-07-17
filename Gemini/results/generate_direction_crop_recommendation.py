"""按四方向独立计算裁切建议并生成示意图。"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch, Rectangle


def pick_chinese_font() -> str:
    """选择可用中文字体。"""
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Microsoft JhengHei",
        "STHeiti",
        "PingFang SC",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Zen Hei",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            return name
    return "DejaVu Sans"


def configure_matplotlib() -> str:
    """配置 Matplotlib 中文显示。"""
    font_name = pick_chinese_font()
    plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return font_name


def parse_bbox_cell(value: Any) -> List[Tuple[float, float, float, float]]:
    """解析 bboxes 单元格并返回 bbox 列表。"""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if not isinstance(value, str):
        return []
    text = value.strip()
    if not text or text == "[]":
        return []

    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return []

    def to_box(item: Any) -> Optional[Tuple[float, float, float, float]]:
        if not isinstance(item, (list, tuple)) or len(item) < 4:
            return None
        try:
            x1 = float(item[0])
            y1 = float(item[1])
            x2 = float(item[2])
            y2 = float(item[3])
            return (x1, y1, x2, y2)
        except Exception:
            return None

    one = to_box(parsed)
    if one is not None:
        return [one]

    boxes: List[Tuple[float, float, float, float]] = []
    if isinstance(parsed, (list, tuple)):
        for item in parsed:
            box = to_box(item)
            if box is not None:
                boxes.append(box)
    return boxes


def extract_direction_edge_clearance(
    csv_path: Path,
    dist_min: float = 0.40,
    dist_max: float = 0.50,
) -> Tuple[Dict[str, List[float]], int]:
    """提取四方向在 [dist_min, dist_max) 内样本的到边缘距离。"""
    raw_df = pd.read_csv(csv_path)
    clearance_by_direction: Dict[str, List[float]] = {
        "left": [],
        "right": [],
        "top": [],
        "bottom": [],
    }
    valid_count = 0

    for _, row in raw_df.iterrows():
        boxes = parse_bbox_cell(row.get("bboxes"))
        if not boxes:
            continue

        for x1, y1, x2, y2 in boxes:
            if not np.isfinite([x1, y1, x2, y2]).all():
                continue

            left = min(x1, x2)
            top = min(y1, y2)
            right = max(x1, x2)
            bottom = max(y1, y2)

            if right <= left or bottom <= top:
                continue
            if left < 0 or top < 0 or right > 1 or bottom > 1:
                continue

            cx = (left + right) / 2.0
            cy = (top + bottom) / 2.0
            valid_count += 1

            if cx < 0.5:
                left_dist = 0.5 - cx
                if dist_min <= left_dist < dist_max:
                    clearance_by_direction["left"].append(cx)
            else:
                right_dist = cx - 0.5
                if dist_min <= right_dist < dist_max:
                    clearance_by_direction["right"].append(1.0 - cx)

            if cy < 0.5:
                top_dist = 0.5 - cy
                if dist_min <= top_dist < dist_max:
                    clearance_by_direction["top"].append(cy)
            else:
                bottom_dist = cy - 0.5
                if dist_min <= bottom_dist < dist_max:
                    clearance_by_direction["bottom"].append(1.0 - cy)

    return clearance_by_direction, valid_count


def build_recommendation_tables(
    clearance_by_direction: Dict[str, List[float]],
    valid_count: int,
    targets: List[float],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """构建方向裁切建议长表和宽表。"""
    long_rows: List[Dict[str, Any]] = []
    wide_rows: List[Dict[str, Any]] = []
    ratio_map: Dict[str, float] = {}

    for direction in ["left", "right", "top", "bottom"]:
        values = np.array(clearance_by_direction.get(direction, []), dtype=float)
        dir_count = int(values.size)
        dir_ratio = float(dir_count / valid_count) if valid_count else 0.0
        ratio_map[direction] = dir_ratio

        wide_row: Dict[str, Any] = {
            "direction": direction,
            "direction_count_040_050": dir_count,
            "direction_ratio_of_all_valid": dir_ratio,
        }

        for target in targets:
            key = int(round(target * 100))
            if dir_count == 0:
                margin = np.nan
                achieved = 0.0
            else:
                margin = float(np.quantile(values, target))
                achieved = float((values <= margin).mean())

            removed_all = achieved * dir_ratio

            long_rows.append(
                {
                    "direction": direction,
                    "target_remove_within_direction": target,
                    "recommended_crop_margin": margin,
                    "achieved_remove_within_direction": achieved,
                    "removed_ratio_of_all_valid": removed_all,
                    "direction_count_040_050": dir_count,
                    "direction_ratio_of_all_valid": dir_ratio,
                }
            )

            wide_row[f"margin_for_remove_{key}"] = margin
            wide_row[f"achieved_remove_{key}"] = achieved
            wide_row[f"removed_all_{key}"] = removed_all

        wide_rows.append(wide_row)

    long_df = pd.DataFrame(long_rows)
    wide_df = pd.DataFrame(wide_rows)
    return long_df, wide_df, ratio_map


def _draw_direction_crop_band(
    ax: plt.Axes,
    direction: str,
    start: float,
    end: float,
    color: str,
) -> None:
    """按方向绘制 [start, end] 的裁切带。"""
    width = max(0.0, end - start)
    if width <= 0:
        return

    if direction == "left":
        rect = Rectangle((start, 0.0), width, 1.0, facecolor=color, edgecolor="none", alpha=0.75)
    elif direction == "right":
        rect = Rectangle((1.0 - end, 0.0), width, 1.0, facecolor=color, edgecolor="none", alpha=0.75)
    elif direction == "top":
        rect = Rectangle((0.0, start), 1.0, width, facecolor=color, edgecolor="none", alpha=0.75)
    else:
        rect = Rectangle((0.0, 1.0 - end), 1.0, width, facecolor=color, edgecolor="none", alpha=0.75)
    ax.add_patch(rect)


def draw_crop_effect_overview(
    wide_df: pd.DataFrame,
    ratio_map: Dict[str, float],
    output_path: Path,
    font_name: str,
    targets: List[float],
) -> None:
    """绘制四方向裁切示意总览图。"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 14), dpi=120)

    order = ["left", "right", "top", "bottom"]
    title_map = {
        "left": "Left（左）",
        "right": "Right（右）",
        "top": "Top（上）",
        "bottom": "Bottom（下）",
    }

    level_colors = ["#C6DBEF", "#6BAED6", "#2171B5"]
    level_labels = [
        "第1层：移除到70%",
        "第2层：移除70%-80%增量",
        "第3层：移除80%-90%增量",
    ]

    for idx, direction in enumerate(order):
        ax = axes[idx // 2, idx % 2]
        row_df = wide_df[wide_df["direction"] == direction]

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_facecolor("white")
        ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="none", edgecolor="#333333", linewidth=1.8))

        if row_df.empty:
            ax.set_title(f"{title_map[direction]}（无样本）", fontname=font_name)
            continue

        row = row_df.iloc[0]
        key70 = int(round(targets[0] * 100))
        key80 = int(round(targets[1] * 100))
        key90 = int(round(targets[2] * 100))

        m70 = float(row[f"margin_for_remove_{key70}"]) if pd.notna(row[f"margin_for_remove_{key70}"]) else 0.0
        m80 = float(row[f"margin_for_remove_{key80}"]) if pd.notna(row[f"margin_for_remove_{key80}"]) else 0.0
        m90 = float(row[f"margin_for_remove_{key90}"]) if pd.notna(row[f"margin_for_remove_{key90}"]) else 0.0

        margins = np.maximum.accumulate([0.0, m70, m80, m90])
        _draw_direction_crop_band(ax, direction, margins[0], margins[1], level_colors[0])
        _draw_direction_crop_band(ax, direction, margins[1], margins[2], level_colors[1])
        _draw_direction_crop_band(ax, direction, margins[2], margins[3], level_colors[2])

        ax.axhline(0.5, color="#777777", linewidth=1.0, linestyle="--")
        ax.axvline(0.5, color="#777777", linewidth=1.0, linestyle="--")

        direction_ratio = ratio_map.get(direction, 0.0)
        text_lines = [
            f"[0.40,0.50)占全部: {direction_ratio * 100:.2f}%",
            f"移除70%建议裁切: {m70 * 100:.2f}%",
            f"移除80%建议裁切: {m80 * 100:.2f}%",
            f"移除90%建议裁切: {m90 * 100:.2f}%",
        ]
        ax.text(
            0.02,
            0.98,
            "\n".join(text_lines),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            color="#1F1F1F",
            fontname=font_name,
            bbox={"facecolor": "white", "alpha": 0.86, "edgecolor": "#CCCCCC", "pad": 3},
        )

        ax.set_title(f"{title_map[direction]} 单侧裁切示意", fontsize=13, fontname=font_name, pad=8)
        ax.set_xlabel("归一化 X", fontname=font_name)
        ax.set_ylabel("归一化 Y（顶部=0）", fontname=font_name)
        ax.set_xticks([0.0, 0.1, 0.5, 0.9, 1.0])
        ax.set_yticks([0.0, 0.1, 0.5, 0.9, 1.0])

    legend_handles = [Patch(facecolor=level_colors[i], edgecolor="none", label=level_labels[i]) for i in range(3)]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.01),
        prop={"family": font_name, "size": 11},
    )
    fig.suptitle("四方向独立裁切建议示意（基于 [0.40,0.50) 区间）", fontsize=18, y=0.98, fontname=font_name)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(output_path, dpi=120, facecolor="white")
    plt.close(fig)


def build_markdown_report(
    output_path: Path,
    valid_count: int,
    wide_df: pd.DataFrame,
    targets: List[float],
) -> None:
    """生成方向独立裁切建议说明。"""
    lines: List[str] = []
    lines.append("# 四方向独立裁切建议（[0.40,0.50)）")
    lines.append("")
    lines.append("## 1. 统计口径")
    lines.append("- 仅使用方向距离位于 `[0.40,0.50)` 的样本（即靠近对应边缘的条带）。")
    lines.append("- 各方向独立计算分位数，不共享阈值。")
    lines.append(f"- 全部有效 bbox：{valid_count:,}。")
    lines.append("")

    key70 = int(round(targets[0] * 100))
    key80 = int(round(targets[1] * 100))
    key90 = int(round(targets[2] * 100))

    lines.append("## 2. 建议表（方向独立）")
    lines.append("| 方向 | 区间样本数 | 区间样本占全部 | 移除70%建议裁切 | 移除80%建议裁切 | 移除90%建议裁切 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    label_map = {"left": "Left（左）", "right": "Right（右）", "top": "Top（上）", "bottom": "Bottom（下）"}

    for direction in ["left", "right", "top", "bottom"]:
        row_df = wide_df[wide_df["direction"] == direction]
        if row_df.empty:
            continue
        row = row_df.iloc[0]
        lines.append(
            f"| {label_map[direction]} | {int(row['direction_count_040_050'])} | "
            f"{row['direction_ratio_of_all_valid'] * 100:.2f}% | "
            f"{row[f'margin_for_remove_{key70}'] * 100:.2f}% | "
            f"{row[f'margin_for_remove_{key80}'] * 100:.2f}% | "
            f"{row[f'margin_for_remove_{key90}'] * 100:.2f}% |"
        )

    lines.append("")
    lines.append("## 3. 使用提示")
    lines.append("- 表中裁切值是单侧裁切比例（相对图像宽/高），用于单方向策略比较。")
    lines.append("- 若要更保守，可先使用 70% 行；若要更激进去除边缘水印，可参考 80% 或 90% 行。")
    lines.append("- 实施前建议在业务样本上做主观质量抽检，确认可接受的内容损失。")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """主流程：生成方向独立裁切建议表和示意图。"""
    base_dir = Path(__file__).resolve().parent
    source_csv = base_dir / "watermark_detect_channels_001.csv"

    output_long_csv = base_dir / "watermark_direction_crop_recommendation_long.csv"
    output_wide_csv = base_dir / "watermark_direction_crop_recommendation.csv"
    output_png = base_dir / "watermark_direction_crop_effect_demo.png"
    output_md = base_dir / "watermark_direction_crop_recommendation.md"

    targets = [0.70, 0.80, 0.90]
    font_name = configure_matplotlib()

    clearance_by_direction, valid_count = extract_direction_edge_clearance(source_csv, dist_min=0.40, dist_max=0.50)
    if valid_count <= 0:
        raise ValueError("未解析到有效 bbox，无法生成方向裁切建议。")

    long_df, wide_df, ratio_map = build_recommendation_tables(clearance_by_direction, valid_count, targets)

    long_df = long_df.round(
        {
            "target_remove_within_direction": 2,
            "recommended_crop_margin": 6,
            "achieved_remove_within_direction": 6,
            "removed_ratio_of_all_valid": 6,
            "direction_ratio_of_all_valid": 6,
        }
    )
    wide_df = wide_df.round(
        {
            "direction_ratio_of_all_valid": 6,
            "margin_for_remove_70": 6,
            "achieved_remove_70": 6,
            "removed_all_70": 6,
            "margin_for_remove_80": 6,
            "achieved_remove_80": 6,
            "removed_all_80": 6,
            "margin_for_remove_90": 6,
            "achieved_remove_90": 6,
            "removed_all_90": 6,
        }
    )

    long_df.to_csv(output_long_csv, index=False, encoding="utf-8-sig")
    wide_df.to_csv(output_wide_csv, index=False, encoding="utf-8-sig")

    draw_crop_effect_overview(
        wide_df=wide_df,
        ratio_map=ratio_map,
        output_path=output_png,
        font_name=font_name,
        targets=targets,
    )

    build_markdown_report(
        output_path=output_md,
        valid_count=valid_count,
        wide_df=wide_df,
        targets=targets,
    )

    print(f"中文字体: {font_name}")
    print(f"有效 bbox 总数: {valid_count}")
    print(f"已生成: {output_wide_csv}")
    print(f"已生成: {output_long_csv}")
    print(f"已生成: {output_png}")
    print(f"已生成: {output_md}")


if __name__ == "__main__":
    main()
