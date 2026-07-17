"""按四方向拆分统计 [0.40,0.50) 并生成方向白图与汇总报告。"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors, font_manager
from matplotlib.patches import Rectangle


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
    """解析 bboxes 单元格并返回候选 bbox 列表。"""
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


def extract_direction_distances(csv_path: Path) -> Tuple[Dict[str, List[float]], int]:
    """提取四方向距离并返回有效 bbox 总数。"""
    raw_df = pd.read_csv(csv_path)
    direction_values: Dict[str, List[float]] = {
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
                direction_values["left"].append(0.5 - cx)
            else:
                direction_values["right"].append(cx - 0.5)

            if cy < 0.5:
                direction_values["top"].append(0.5 - cy)
            else:
                direction_values["bottom"].append(cy - 0.5)

    return direction_values, valid_count


def build_direction_bucket_table(series: pd.Series, direction: str, total_valid: int) -> pd.DataFrame:
    """构建单方向 [0.40,0.50) 的 0.01 分桶统计。"""
    bins = np.arange(0.40, 0.50 + 1e-9, 0.01)
    rows: List[Dict[str, Any]] = []

    in_range_mask = (series >= 0.40) & (series < 0.50)
    range_count = int(in_range_mask.sum())

    for bin_left, bin_right in zip(bins[:-1], bins[1:]):
        mask = (series >= bin_left) & (series < bin_right)
        count = int(mask.sum())
        pct_of_all = float(count / total_valid) if total_valid else 0.0
        pct_in_direction_range = float(count / range_count) if range_count else 0.0
        rows.append(
            {
                "direction": direction,
                "bin_left": bin_left,
                "bin_right": bin_right,
                "count": count,
                "pct_of_all_valid": pct_of_all,
                "pct_within_direction_040_050": pct_in_direction_range,
            }
        )

    out_df = pd.DataFrame(rows)
    return out_df


def _draw_single_direction_band(
    ax: plt.Axes,
    table_df: pd.DataFrame,
    direction: str,
    cmap: colors.Colormap,
    norm: colors.Normalize,
    font_name: str,
) -> None:
    """在指定坐标轴上绘制单方向条带。"""
    display_df = table_df.sort_values("bin_left", ascending=False)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_facecolor("white")

    for _, row in display_df.iterrows():
        bin_left = float(row["bin_left"])
        bin_right = float(row["bin_right"])
        ratio = float(row["pct_within_direction_040_050"])
        color = cmap(norm(ratio))

        if direction == "left":
            x = 0.5 - bin_right
            width = bin_right - bin_left
            y = 0.0
            height = 1.0
        elif direction == "right":
            x = 0.5 + bin_left
            width = bin_right - bin_left
            y = 0.0
            height = 1.0
        elif direction == "top":
            x = 0.0
            width = 1.0
            y = 0.5 - bin_right
            height = bin_right - bin_left
        else:
            x = 0.0
            width = 1.0
            y = 0.5 + bin_left
            height = bin_right - bin_left

        ax.add_patch(Rectangle((x, y), width, height, facecolor=color, edgecolor="none"))

    # 参考线与边界线
    ax.axhline(0.5, color="#666666", linewidth=1.1, linestyle="--")
    ax.axvline(0.5, color="#666666", linewidth=1.1, linestyle="--")
    for edge in np.arange(0.40, 0.50 + 1e-9, 0.01):
        if direction in ("left", "right"):
            if direction == "left":
                ax.axvline(0.5 - edge, color="#B0B0B0", linewidth=0.7, linestyle=":")
            else:
                ax.axvline(0.5 + edge, color="#B0B0B0", linewidth=0.7, linestyle=":")
        else:
            if direction == "top":
                ax.axhline(0.5 - edge, color="#B0B0B0", linewidth=0.7, linestyle=":")
            else:
                ax.axhline(0.5 + edge, color="#B0B0B0", linewidth=0.7, linestyle=":")

    direction_title = {
        "left": "左侧条带",
        "right": "右侧条带",
        "top": "上侧条带",
        "bottom": "下侧条带",
    }
    ax.set_title(f"{direction_title[direction]} [0.40,0.50)", fontsize=13, fontname=font_name, pad=10)
    ax.set_xlabel("归一化 X", fontname=font_name)
    ax.set_ylabel("归一化 Y", fontname=font_name)
    ax.set_xticks([0.0, 0.1, 0.5, 0.9, 1.0])
    ax.set_yticks([0.0, 0.1, 0.5, 0.9, 1.0])


def draw_direction_whiteband(
    table_df: pd.DataFrame,
    direction: str,
    output_path: Path,
    font_name: str,
    vmax: float,
    image_size: int = 1024,
) -> None:
    """绘制单方向白图。"""
    fig = plt.figure(figsize=(image_size / 100, image_size / 100), dpi=100)
    ax = fig.add_subplot(111)

    cmap = plt.colormaps["YlOrRd"]
    norm = colors.Normalize(vmin=0.0, vmax=vmax if vmax > 0 else 1.0)

    _draw_single_direction_band(ax, table_df, direction, cmap, norm, font_name)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("区间内占比 pct_within_direction_040_050", fontname=font_name)

    fig.savefig(output_path, dpi=100, facecolor="white")
    plt.close(fig)


def draw_4way_overview(
    direction_tables: Dict[str, pd.DataFrame],
    total_ratio_by_direction: Dict[str, float],
    output_path: Path,
    font_name: str,
    vmax: float,
) -> None:
    """绘制四方向 2x2 总览图。"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 14), dpi=100)
    cmap = plt.colormaps["YlOrRd"]
    norm = colors.Normalize(vmin=0.0, vmax=vmax if vmax > 0 else 1.0)

    order = ["left", "right", "top", "bottom"]
    title_map = {
        "left": "Left（左）",
        "right": "Right（右）",
        "top": "Top（上）",
        "bottom": "Bottom（下）",
    }

    for idx, direction in enumerate(order):
        ax = axes[idx // 2, idx % 2]
        table_df = direction_tables[direction]
        _draw_single_direction_band(ax, table_df, direction, cmap, norm, font_name)
        total_ratio = total_ratio_by_direction[direction]
        ax.text(
            0.02,
            0.02,
            f"[{title_map[direction]}] [0.40,0.50) 占全部有效 bbox: {total_ratio * 100:.2f}%",
            transform=ax.transAxes,
            fontsize=10,
            color="#333333",
            ha="left",
            va="bottom",
            fontname=font_name,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#CCCCCC"},
        )

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.024, pad=0.02)
    cbar.set_label("统一色标：pct_within_direction_040_050", fontname=font_name)

    fig.suptitle("四方向白图对比（[0.40,0.50) 单侧条带）", fontsize=18, fontname=font_name, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=100, facecolor="white")
    plt.close(fig)


def _top_two_bins_text(table_df: pd.DataFrame) -> List[str]:
    """返回方向内占比最高的两个子区间文本。"""
    top2 = table_df.sort_values(["count", "pct_within_direction_040_050"], ascending=False).head(2)
    rows: List[str] = []
    for _, row in top2.iterrows():
        rows.append(
            f"[{row['bin_left']:.2f},{row['bin_right']:.2f})"
            f"（count={int(row['count'])}, 方向内占比={row['pct_within_direction_040_050'] * 100:.2f}%, "
            f"占全部={row['pct_of_all_valid'] * 100:.2f}%）"
        )
    return rows


def build_report(
    output_path: Path,
    valid_count: int,
    direction_tables: Dict[str, pd.DataFrame],
    total_ratio_by_direction: Dict[str, float],
) -> None:
    """生成四方向拆分说明文档。"""
    lines: List[str] = []
    lines.append("# 水印四方向拆分统计（[0.40,0.50)）")
    lines.append("")
    lines.append("## 1. 样本规模")
    lines.append(f"- 有效 bbox 总数：{valid_count:,}")
    lines.append("")
    lines.append("## 2. 四方向 [0.40,0.50) 总占比（分母=全部有效 bbox）")
    lines.append(f"- Left（左）：{total_ratio_by_direction['left'] * 100:.2f}%")
    lines.append(f"- Right（右）：{total_ratio_by_direction['right'] * 100:.2f}%")
    lines.append(f"- Top（上）：{total_ratio_by_direction['top'] * 100:.2f}%")
    lines.append(f"- Bottom（下）：{total_ratio_by_direction['bottom'] * 100:.2f}%")
    lines.append("")

    lines.append("## 3. 每个方向最突出的 2 个子区间")
    for direction in ["left", "right", "top", "bottom"]:
        label = {
            "left": "Left（左）",
            "right": "Right（右）",
            "top": "Top（上）",
            "bottom": "Bottom（下）",
        }[direction]
        lines.append(f"- {label}：")
        for row_text in _top_two_bins_text(direction_tables[direction]):
            lines.append(f"  - {row_text}")
    lines.append("")

    risk_rank = sorted(total_ratio_by_direction.items(), key=lambda x: x[1], reverse=True)
    max_dir = risk_rank[0][0]
    min_dir = risk_rank[-1][0]
    name_map = {"left": "左", "right": "右", "top": "上", "bottom": "下"}

    lines.append("## 4. 裁切取舍提示")
    lines.append(
        f"- 在 [0.40,0.50) 外侧条带中，{name_map[max_dir]}方向占比最高，说明该方向更可能聚集边缘水印，"
        "若优先做单侧裁切，建议先关注该方向。"
    )
    lines.append(
        f"- {name_map[min_dir]}方向占比最低，作为首轮裁切策略时风险相对更低，"
        "可作为保守方案或后置策略。"
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """主流程：输出四方向 CSV、单图、总览图与报告。"""
    base_dir = Path(__file__).resolve().parent
    source_csv = base_dir / "watermark_detect_channels_001.csv"

    output_csv_by_direction = {
        "left": base_dir / "watermark_direction_left_bucket_040_050.csv",
        "right": base_dir / "watermark_direction_right_bucket_040_050.csv",
        "top": base_dir / "watermark_direction_top_bucket_040_050.csv",
        "bottom": base_dir / "watermark_direction_bottom_bucket_040_050.csv",
    }

    output_png_by_direction = {
        "left": base_dir / "watermark_direction_left_whiteband_040_050.png",
        "right": base_dir / "watermark_direction_right_whiteband_040_050.png",
        "top": base_dir / "watermark_direction_top_whiteband_040_050.png",
        "bottom": base_dir / "watermark_direction_bottom_whiteband_040_050.png",
    }

    all_csv = base_dir / "watermark_direction_bucket_040_050_all.csv"
    overview_png = base_dir / "watermark_direction_4way_whiteband_040_050.png"
    report_md = base_dir / "watermark_direction_split_040_050_report.md"

    font_name = configure_matplotlib()
    direction_values, valid_count = extract_direction_distances(source_csv)
    if valid_count <= 0:
        raise ValueError("未解析到有效 bbox，无法生成四方向统计。")

    direction_tables: Dict[str, pd.DataFrame] = {}
    for direction, values in direction_values.items():
        series = pd.Series(values, dtype=float)
        table_df = build_direction_bucket_table(series, direction, valid_count)
        table_df = table_df.round(
            {
                "bin_left": 2,
                "bin_right": 2,
                "pct_of_all_valid": 6,
                "pct_within_direction_040_050": 6,
            }
        )
        direction_tables[direction] = table_df
        table_df.to_csv(output_csv_by_direction[direction], index=False, encoding="utf-8-sig")

    all_df = pd.concat(
        [direction_tables["left"], direction_tables["right"], direction_tables["top"], direction_tables["bottom"]],
        ignore_index=True,
    )
    all_df.to_csv(all_csv, index=False, encoding="utf-8-sig")

    total_ratio_by_direction: Dict[str, float] = {}
    for direction in ["left", "right", "top", "bottom"]:
        total_ratio_by_direction[direction] = float(direction_tables[direction]["pct_of_all_valid"].sum())

    all_within_values: List[float] = []
    for direction in ["left", "right", "top", "bottom"]:
        all_within_values.extend(direction_tables[direction]["pct_within_direction_040_050"].tolist())
    vmax = float(max(all_within_values)) if all_within_values else 1.0

    for direction in ["left", "right", "top", "bottom"]:
        draw_direction_whiteband(
            table_df=direction_tables[direction],
            direction=direction,
            output_path=output_png_by_direction[direction],
            font_name=font_name,
            vmax=vmax,
            image_size=1024,
        )

    draw_4way_overview(
        direction_tables=direction_tables,
        total_ratio_by_direction=total_ratio_by_direction,
        output_path=overview_png,
        font_name=font_name,
        vmax=vmax,
    )

    build_report(
        output_path=report_md,
        valid_count=valid_count,
        direction_tables=direction_tables,
        total_ratio_by_direction=total_ratio_by_direction,
    )

    print(f"中文字体: {font_name}")
    print(f"有效 bbox 总数: {valid_count}")
    for direction in ["left", "right", "top", "bottom"]:
        print(f"{direction} [0.40,0.50) 占比: {total_ratio_by_direction[direction] * 100:.2f}%")
        print(f"已生成: {output_csv_by_direction[direction]}")
        print(f"已生成: {output_png_by_direction[direction]}")
    print(f"已生成: {all_csv}")
    print(f"已生成: {overview_png}")
    print(f"已生成: {report_md}")


if __name__ == "__main__":
    main()
