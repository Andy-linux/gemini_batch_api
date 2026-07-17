"""按水印范围生成热力分布并叠加 [0.40,0.50) 十分桶细线框。"""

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
    """解析 bboxes 单元格，返回 (y1, x1, y2, x2) 列表。"""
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
            y1 = float(item[0])
            x1 = float(item[1])
            y2 = float(item[2])
            x2 = float(item[3])
            return (y1, x1, y2, x2)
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


def load_valid_boxes(csv_path: Path) -> List[Tuple[float, float, float, float]]:
    """加载并清洗有效 bbox，输出 (left, top, right, bottom)。"""
    raw_df = pd.read_csv(csv_path)
    valid_boxes: List[Tuple[float, float, float, float]] = []

    for _, row in raw_df.iterrows():
        boxes = parse_bbox_cell(row.get("bboxes"))
        if not boxes:
            continue

        for y1, x1, y2, x2 in boxes:
            if not np.isfinite([y1, x1, y2, x2]).all():
                continue

            top = min(y1, y2)
            left = min(x1, x2)
            bottom = max(y1, y2)
            right = max(x1, x2)

            if right <= left or bottom <= top:
                continue
            if left < 0 or top < 0 or right > 1 or bottom > 1:
                continue

            valid_boxes.append((left, top, right, bottom))

    return valid_boxes


def build_occupancy_grid(valid_boxes: List[Tuple[float, float, float, float]], grid_size: int = 512) -> np.ndarray:
    """将 bbox 范围累积为热力网格（覆盖计数）。"""
    diff = np.zeros((grid_size + 1, grid_size + 1), dtype=np.int32)

    for left, top, right, bottom in valid_boxes:
        x1 = int(np.floor(left * grid_size))
        y1 = int(np.floor(top * grid_size))
        x2 = int(np.ceil(right * grid_size))
        y2 = int(np.ceil(bottom * grid_size))

        x1 = max(0, min(x1, grid_size - 1))
        y1 = max(0, min(y1, grid_size - 1))
        x2 = max(x1 + 1, min(x2, grid_size))
        y2 = max(y1 + 1, min(y2, grid_size))

        diff[y1, x1] += 1
        diff[y2, x1] -= 1
        diff[y1, x2] -= 1
        diff[y2, x2] += 1

    heat = diff.cumsum(axis=0).cumsum(axis=1)
    return heat[:-1, :-1].astype(np.float64)


def build_bucket_stats(heat: np.ndarray) -> pd.DataFrame:
    """按 d∈[0.40,0.50) 的 0.01 分桶统计热力占比。"""
    grid_size = heat.shape[0]
    coord = (np.arange(grid_size) + 0.5) / grid_size
    xx, yy = np.meshgrid(coord, coord)
    d_map = np.maximum(np.abs(xx - 0.5), np.abs(yy - 0.5))

    edges = np.arange(0.40, 0.50 + 1e-9, 0.01)
    total_heat = float(heat.sum())
    rows: List[Dict[str, Any]] = []

    for left, right in zip(edges[:-1], edges[1:]):
        mask = (d_map >= left) & (d_map < right)
        area_px = int(mask.sum())
        heat_sum = float(heat[mask].sum())
        mean_heat = float(heat_sum / area_px) if area_px else 0.0
        ratio_total = float(heat_sum / total_heat) if total_heat > 0 else 0.0
        rows.append(
            {
                "bucket": f"[{left:.2f},{right:.2f})",
                "bin_left": left,
                "bin_right": right,
                "area_px": area_px,
                "heat_sum": heat_sum,
                "mean_heat": mean_heat,
                "ratio_of_total_heat": ratio_total,
            }
        )

    out_df = pd.DataFrame(rows)
    out_df["cum_ratio_outer_in"] = out_df["ratio_of_total_heat"][::-1].cumsum()[::-1]
    return out_df


def draw_heatmap_with_bucket_frames(
    heat: np.ndarray,
    bucket_df: pd.DataFrame,
    output_path: Path,
    font_name: str,
) -> None:
    """绘制方形热力图并叠加 [0.40,0.50) 十分桶细线框。"""
    fig = plt.figure(figsize=(13, 10), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.58], wspace=0.08)
    ax = fig.add_subplot(gs[0, 0])
    ax_info = fig.add_subplot(gs[0, 1])
    ax_info.axis("off")

    vmax = np.percentile(heat, 99.5) if float(heat.max()) > 0 else 1.0
    cmap = colors.LinearSegmentedColormap.from_list(
        "low_focus_white",
        [
            (0.00, "#FFFFFF"),
            (0.10, "#EEF8FF"),
            (0.24, "#D8EFFF"),
            (0.40, "#A9D8FF"),
            (0.58, "#6FB9F0"),
            (0.76, "#2F8CD8"),
            (0.90, "#F39C12"),
            (1.00, "#D7301F"),
        ],
    )
    norm = colors.PowerNorm(gamma=0.55, vmin=0.0, vmax=vmax)

    im = ax.imshow(
        heat,
        cmap=cmap,
        norm=norm,
        origin="upper",
        extent=(0.0, 1.0, 1.0, 0.0),
        interpolation="nearest",
    )

    # 叠加 [0.40,0.50) 分10桶的边界线（共11条同心方框边界）
    edge_values = np.arange(0.40, 0.50 + 1e-9, 0.01)
    edge_colors = [
        "#00B8FF",
        "#00E5FF",
        "#00FFCC",
        "#00FF66",
        "#7DFF00",
        "#C8FF00",
        "#FFE600",
        "#FFB300",
        "#FF7A00",
        "#FF3D00",
        "#FF0054",
    ]
    edge_color_map = {round(float(d), 2): edge_colors[i] for i, d in enumerate(edge_values)}

    for d in edge_values:
        line_color = edge_color_map.get(round(float(d), 2), "#FFFFFF")
        rect = Rectangle(
            (0.5 - d, 0.5 - d),
            2 * d,
            2 * d,
            fill=False,
            edgecolor=line_color,
            linewidth=0.55,
            alpha=0.95,
        )
        ax.add_patch(rect)
        ax.text(
            0.5 + d - 0.004,
            0.5 - d + 0.004,
            f"d={d:.2f}",
            fontsize=7,
            color=line_color,
            ha="right",
            va="bottom",
            fontname=font_name,
            bbox={"facecolor": "#101010", "alpha": 0.20, "edgecolor": "none", "pad": 0.6},
        )

    # 最外边界单独强调
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, fill=False, edgecolor="#FFFFFF", linewidth=1.2, alpha=0.9))

    ax.set_title("水印范围热力分布（叠加 [0.40,0.50) 十分桶细线框）", fontsize=14, pad=10, fontname=font_name)
    ax.set_xlabel("归一化 X", fontname=font_name)
    ax.set_ylabel("归一化 Y（顶部=0）", fontname=font_name)
    ax.set_xticks([0.0, 0.1, 0.5, 0.9, 1.0])
    ax.set_yticks([0.0, 0.1, 0.5, 0.9, 1.0])

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("覆盖热度（低占比增强显示）", fontname=font_name)

    # 右侧信息面板：列出 10 个分桶区间与对应占比
    show_df = bucket_df.sort_values("bin_left", ascending=False).reset_index(drop=True)
    ax_info.text(0.02, 0.97, "分桶区间与热力占比", fontsize=13, weight="bold", va="top", fontname=font_name)
    ax_info.text(0.02, 0.93, "区间: 占总热力（外向内累计）", fontsize=10.5, color="#333333", va="top", fontname=font_name)

    y = 0.88
    for _, row in show_df.iterrows():
        interval = str(row["bucket"])
        ratio = float(row["ratio_of_total_heat"]) * 100
        cum_outer = float(row["cum_ratio_outer_in"]) * 100
        interval_color = edge_color_map.get(round(float(row["bin_left"]), 2), "#1F1F1F")
        ax_info.text(
            0.03,
            y,
            f"{interval}: {ratio:5.2f}%   (累计 {cum_outer:5.2f}%)",
            fontsize=10.2,
            color=interval_color,
            va="top",
            fontname=font_name,
        )
        y -= 0.072

    ax_info.text(0.02, 0.14, "坐标顺序确认：", fontsize=11, weight="bold", va="top", fontname=font_name)
    ax_info.text(
        0.03,
        0.10,
        "源数据 bboxes = [y_min, x_min, y_max, x_max]\n"
        "绘图映射为 left=x_min, top=y_min, right=x_max, bottom=y_max",
        fontsize=10,
        color="#333333",
        va="top",
        fontname=font_name,
    )

    fig.subplots_adjust(left=0.05, right=0.96, bottom=0.06, top=0.93, wspace=0.08)
    plt.savefig(output_path, dpi=220, facecolor="white")
    plt.close(fig)


def build_report(output_path: Path, valid_count: int, bucket_df: pd.DataFrame) -> None:
    """输出简要说明。"""
    show_df = bucket_df.sort_values("bin_left", ascending=False).copy()
    lines: List[str] = []
    lines.append("# 水印范围热力图（叠加 [0.40,0.50) 十分桶）")
    lines.append("")
    lines.append("## 1. 统计口径")
    lines.append(f"- 有效 bbox 数：{valid_count:,}。")
    lines.append("- 热力值为 bbox 在网格上的覆盖计数（不是中心点计数）。")
    lines.append("- 同心方框为 d 区间边界，d=max(|x-0.5|,|y-0.5|)。")
    lines.append("- 坐标顺序已按项目定义使用：`[y_min, x_min, y_max, x_max]`。")
    lines.append("- 绘图映射关系：left=x_min, top=y_min, right=x_max, bottom=y_max。")
    lines.append("")
    lines.append("## 2. [0.40,0.50) 分桶热力贡献（全部10桶）")
    for _, row in show_df.iterrows():
        lines.append(f"- {row['bucket']}：{row['ratio_of_total_heat'] * 100:.2f}%")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """主流程。"""
    base_dir = Path(__file__).resolve().parent
    source_csv = base_dir / "watermark_detect_channels_001.csv"

    output_png = base_dir / "watermark_range_heatmap_040_050_bins.png"
    output_csv = base_dir / "watermark_range_heatmap_bucket_040_050.csv"
    output_md = base_dir / "watermark_range_heatmap_040_050_bins_report.md"

    font_name = configure_matplotlib()
    valid_boxes = load_valid_boxes(source_csv)
    if not valid_boxes:
        raise ValueError("未解析到有效 bbox，无法生成热力图。")

    heat = build_occupancy_grid(valid_boxes, grid_size=512)
    bucket_df = build_bucket_stats(heat)
    bucket_df = bucket_df.round(
        {
            "bin_left": 2,
            "bin_right": 2,
            "heat_sum": 2,
            "mean_heat": 6,
            "ratio_of_total_heat": 6,
            "cum_ratio_outer_in": 6,
        }
    )

    bucket_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    draw_heatmap_with_bucket_frames(heat, bucket_df, output_png, font_name)
    build_report(output_md, valid_count=len(valid_boxes), bucket_df=bucket_df)

    print(f"中文字体: {font_name}")
    print(f"有效 bbox 数: {len(valid_boxes)}")
    print(f"已生成: {output_png}")
    print(f"已生成: {output_csv}")
    print(f"已生成: {output_md}")


if __name__ == "__main__":
    main()
