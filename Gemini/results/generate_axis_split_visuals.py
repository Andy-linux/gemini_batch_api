"""按 X/Y 轴分开统计 [0.40,0.50) 区间并生成白图示意。"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors, font_manager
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
    """解析 bboxes 单元格，返回 bbox 列表。"""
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


def extract_axis_distances(csv_path: Path) -> Tuple[pd.Series, pd.Series]:
    """提取全部有效 bbox 的 dx 与 dy。"""
    raw_df = pd.read_csv(csv_path)
    dx_values: List[float] = []
    dy_values: List[float] = []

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

            cx = (left + right) / 2
            cy = (top + bottom) / 2
            dx_values.append(abs(cx - 0.5))
            dy_values.append(abs(cy - 0.5))

    return pd.Series(dx_values, dtype=float), pd.Series(dy_values, dtype=float)


def build_axis_bucket_table(series: pd.Series, axis_name: str) -> pd.DataFrame:
    """构建单轴 [0.40,0.50) 的 0.01 分桶统计。"""
    bins = np.arange(0.40, 0.50 + 1e-9, 0.01)
    rows: List[Dict[str, Any]] = []

    total_valid = int(len(series))
    in_range_mask = (series >= 0.40) & (series < 0.50)
    range_count = int(in_range_mask.sum())

    for left, right in zip(bins[:-1], bins[1:]):
        mask = (series >= left) & (series < right)
        count = int(mask.sum())
        pct_of_all = float(count / total_valid) if total_valid else 0.0
        pct_in_range = float(count / range_count) if range_count else 0.0
        rows.append(
            {
                "axis": axis_name,
                "bin_left": left,
                "bin_right": right,
                "count": count,
                "pct_of_all_valid": pct_of_all,
                "pct_within_040_050": pct_in_range,
            }
        )

    out_df = pd.DataFrame(rows)
    return out_df


def draw_axis_whiteband(
    table_df: pd.DataFrame,
    output_path: Path,
    axis: str,
    font_name: str,
    image_size: int = 1024,
) -> None:
    """绘制按轴拆分的白图条带示意。"""
    fig = plt.figure(figsize=(image_size / 100, image_size / 100), dpi=100)
    ax = fig.add_subplot(111)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_facecolor("white")

    display_df = table_df.sort_values("bin_left", ascending=False).copy()
    values = display_df["pct_within_040_050"].to_numpy(dtype=float)
    vmax = float(values.max()) if len(values) else 0.0
    norm = colors.Normalize(vmin=0.0, vmax=vmax if vmax > 0 else 1.0)
    cmap = plt.colormaps["YlOrRd"]

    for _, row in display_df.iterrows():
        left = float(row["bin_left"])
        right = float(row["bin_right"])
        ratio = float(row["pct_within_040_050"])
        color = cmap(norm(ratio))

        if axis == "vertical":
            y1 = 0.5 - right
            h = right - left
            ax.add_patch(Rectangle((0.0, y1), 1.0, h, facecolor=color, edgecolor="none"))
            y2 = 0.5 + left
            ax.add_patch(Rectangle((0.0, y2), 1.0, h, facecolor=color, edgecolor="none"))
        else:
            x1 = 0.5 - right
            w = right - left
            ax.add_patch(Rectangle((x1, 0.0), w, 1.0, facecolor=color, edgecolor="none"))
            x2 = 0.5 + left
            ax.add_patch(Rectangle((x2, 0.0), w, 1.0, facecolor=color, edgecolor="none"))

    # 中心参考线
    ax.axhline(0.5, color="#666666", linewidth=1.1, linestyle="--")
    ax.axvline(0.5, color="#666666", linewidth=1.1, linestyle="--")

    # 区间边界线
    edge_values = np.arange(0.40, 0.50 + 1e-9, 0.01)
    for d in edge_values:
        if axis == "vertical":
            ax.axhline(0.5 - d, color="#B0B0B0", linewidth=0.7, linestyle=":")
            ax.axhline(0.5 + d, color="#B0B0B0", linewidth=0.7, linestyle=":")
        else:
            ax.axvline(0.5 - d, color="#B0B0B0", linewidth=0.7, linestyle=":")
            ax.axvline(0.5 + d, color="#B0B0B0", linewidth=0.7, linestyle=":")

    # 图例
    legend_count = min(5, len(display_df))
    legend_df = display_df.sort_values("pct_within_040_050", ascending=False).head(legend_count)
    legend_items: List[Patch] = []
    for _, row in legend_df.iterrows():
        ratio = float(row["pct_within_040_050"])
        color = cmap(norm(ratio))
        label = f"[{row['bin_left']:.2f},{row['bin_right']:.2f}) : {ratio * 100:.2f}%"
        legend_items.append(Patch(facecolor=color, edgecolor="none", label=label))

    if axis == "vertical":
        title = "竖向条带白图（dy，区间 [0.40,0.50)）"
        subtitle = "仅展示上下对称条带；颜色表示区间内占比"
    else:
        title = "横向条带白图（dx，区间 [0.40,0.50)）"
        subtitle = "仅展示左右对称条带；颜色表示区间内占比"

    ax.set_title(f"{title}\n{subtitle}", fontsize=14, pad=12, fontname=font_name)
    ax.set_xticks([0.0, 0.1, 0.5, 0.9, 1.0])
    ax.set_yticks([0.0, 0.1, 0.5, 0.9, 1.0])
    ax.set_xlabel("归一化 X", fontname=font_name)
    ax.set_ylabel("归一化 Y", fontname=font_name)

    if legend_items:
        ax.legend(handles=legend_items, title="占比最高的子区间", loc="lower center", prop={"family": font_name, "size": 9})

    fig.savefig(output_path, dpi=100, facecolor="white")
    plt.close(fig)


def build_report(
    output_path: Path,
    valid_count: int,
    vertical_df: pd.DataFrame,
    horizontal_df: pd.DataFrame,
) -> None:
    """生成按轴拆分统计报告。"""
    vertical_total = float(vertical_df["pct_of_all_valid"].sum())
    horizontal_total = float(horizontal_df["pct_of_all_valid"].sum())

    merged = vertical_df.merge(
        horizontal_df,
        on=["bin_left", "bin_right"],
        suffixes=("_vertical", "_horizontal"),
    )
    merged["gap_pct_point"] = (merged["pct_of_all_valid_vertical"] - merged["pct_of_all_valid_horizontal"]).abs() * 100
    top_gap_df = merged.sort_values("gap_pct_point", ascending=False).head(3)

    lines: List[str] = []
    lines.append("# [0.40,0.50) 轴向拆分统计说明")
    lines.append("")
    lines.append("## 1. 样本规模")
    lines.append(f"- 有效 bbox 总数：{valid_count:,}")
    lines.append("")
    lines.append("## 2. 轴向总占比对比（分母=全部有效 bbox）")
    lines.append(f"- 竖向 dy 在 [0.40,0.50) 的总占比：{vertical_total * 100:.2f}%")
    lines.append(f"- 横向 dx 在 [0.40,0.50) 的总占比：{horizontal_total * 100:.2f}%")
    lines.append("")
    lines.append("## 3. 子区间差异（按绝对差值排序，单位=百分点）")
    lines.append("| 子区间 | 竖向占比 | 横向占比 | 绝对差值 |")
    lines.append("|---|---:|---:|---:|")
    for _, row in top_gap_df.iterrows():
        lines.append(
            f"| [{row['bin_left']:.2f},{row['bin_right']:.2f}) | "
            f"{row['pct_of_all_valid_vertical'] * 100:.2f}% | "
            f"{row['pct_of_all_valid_horizontal'] * 100:.2f}% | "
            f"{row['gap_pct_point']:.2f} |"
        )
    lines.append("")
    lines.append("## 4. 为什么要分开统计，而不是继续用合并指标 d")
    lines.append(
        "- 合并指标 `d=max(|cx-0.5|,|cy-0.5|)` 只保留“离中心有多远”，会把方向信息折叠掉。"
    )
    lines.append(
        "- 当样本在 X 方向和 Y 方向的聚集强度不一致时，d 可能给出相近结果，但无法说明差异来自横向还是竖向。"
    )
    lines.append(
        "- 本次拆分为 `dx` 与 `dy` 后，可直接看到左右条带与上下条带的占比差异，避免方向性信息损失。"
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """主流程。"""
    base_dir = Path(__file__).resolve().parent
    source_csv = base_dir / "watermark_detect_channels_001.csv"

    vertical_csv = base_dir / "watermark_axis_vertical_bucket_040_050.csv"
    horizontal_csv = base_dir / "watermark_axis_horizontal_bucket_040_050.csv"
    vertical_png = base_dir / "watermark_axis_vertical_whiteband_040_050.png"
    horizontal_png = base_dir / "watermark_axis_horizontal_whiteband_040_050.png"
    report_md = base_dir / "watermark_axis_split_040_050_report.md"

    font_name = configure_matplotlib()
    dx_series, dy_series = extract_axis_distances(source_csv)

    if dx_series.empty or dy_series.empty:
        raise ValueError("未解析到有效 bbox，无法生成轴向拆分统计。")

    vertical_df = build_axis_bucket_table(dy_series, axis_name="vertical")
    horizontal_df = build_axis_bucket_table(dx_series, axis_name="horizontal")

    vertical_df = vertical_df.round(
        {
            "bin_left": 2,
            "bin_right": 2,
            "pct_of_all_valid": 6,
            "pct_within_040_050": 6,
        }
    )
    horizontal_df = horizontal_df.round(
        {
            "bin_left": 2,
            "bin_right": 2,
            "pct_of_all_valid": 6,
            "pct_within_040_050": 6,
        }
    )

    vertical_df.to_csv(vertical_csv, index=False, encoding="utf-8-sig")
    horizontal_df.to_csv(horizontal_csv, index=False, encoding="utf-8-sig")

    draw_axis_whiteband(vertical_df, vertical_png, axis="vertical", font_name=font_name, image_size=1024)
    draw_axis_whiteband(horizontal_df, horizontal_png, axis="horizontal", font_name=font_name, image_size=1024)

    build_report(
        output_path=report_md,
        valid_count=len(dx_series),
        vertical_df=vertical_df,
        horizontal_df=horizontal_df,
    )

    print(f"中文字体: {font_name}")
    print(f"有效 bbox 数: {len(dx_series)}")
    print(f"已生成: {vertical_csv}")
    print(f"已生成: {horizontal_csv}")
    print(f"已生成: {vertical_png}")
    print(f"已生成: {horizontal_png}")
    print(f"已生成: {report_md}")


if __name__ == "__main__":
    main()
