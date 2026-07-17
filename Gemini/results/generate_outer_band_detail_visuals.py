"""针对 [0.45,0.50) 与 [0.40,0.45) 细分统计并生成示意图。"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw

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
    """配置 Matplotlib 中文渲染。"""
    font_name = pick_chinese_font()
    plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return font_name

def parse_bbox_cell(value: Any) -> List[Tuple[float, float, float, float]]:
    """解析 bboxes 单元格。"""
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

def extract_d_values(csv_path: Path, center_threshold: float) -> pd.Series:
    """提取 d 值并按中心阈值过滤。"""
    raw_df = pd.read_csv(csv_path)
    d_values: List[float] = []

    for _, row in raw_df.iterrows():
        boxes = parse_bbox_cell(row.get("bboxes"))
        if not boxes:
            continue

        for x1, y1, x2, y2 in boxes:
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
            d = max(abs(cx - 0.5), abs(cy - 0.5))
            if d >= center_threshold:
                d_values.append(d)

    return pd.Series(d_values)

def interval_ratio(series: pd.Series, low: float, high: float) -> Tuple[int, float]:
    """计算区间计数和占比。"""
    mask = (series >= low) & (series < high)
    count = int(mask.sum())
    ratio = float(count / len(series)) if len(series) else 0.0
    return count, ratio

def build_detail_table(d_series: pd.Series) -> pd.DataFrame:
    """构建 [0.40,0.45) 细分统计表。"""
    total = int(len(d_series))
    parent_count, parent_ratio = interval_ratio(d_series, 0.40, 0.45)

    rows: List[Dict[str, Any]] = []
    main_count, main_ratio = interval_ratio(d_series, 0.45, 0.50)
    rows.append(
        {
            "level": "main",
            "bucket": "[0.45,0.50)",
            "bin_left": 0.45,
            "bin_right": 0.50,
            "count": main_count,
            "ratio_total": main_ratio,
            "ratio_in_040_045": np.nan,
        }
    )
    rows.append(
        {
            "level": "main",
            "bucket": "[0.40,0.45)",
            "bin_left": 0.40,
            "bin_right": 0.45,
            "count": parent_count,
            "ratio_total": parent_ratio,
            "ratio_in_040_045": 1.0,
        }
    )

    sub_edges = [0.40, 0.41, 0.42, 0.43, 0.44, 0.45]
    for left, right in zip(sub_edges[:-1], sub_edges[1:]):
        count, ratio = interval_ratio(d_series, left, right)
        ratio_in_parent = float(count / parent_count) if parent_count else 0.0
        rows.append(
            {
                "level": "sub",
                "bucket": f"[{left:.2f},{right:.2f})",
                "bin_left": left,
                "bin_right": right,
                "count": count,
                "ratio_total": ratio,
                "ratio_in_040_045": ratio_in_parent,
            }
        )

    out_df = pd.DataFrame(rows)
    out_df["total_count"] = total
    out_df = out_df[
        [
            "level",
            "bucket",
            "bin_left",
            "bin_right",
            "count",
            "total_count",
            "ratio_total",
            "ratio_in_040_045",
        ]
    ]
    return out_df

def draw_interval_ring(ax: Any, a: float, b: float, color: str, alpha: float, line_w: float) -> None:
    """在白图上绘制同心方环。"""
    outer_x = 0.5 - b
    outer_y = 0.5 - b
    outer_w = 2 * b
    outer_h = 2 * b
    inner_x = 0.5 - a
    inner_y = 0.5 - a
    inner_w = 2 * a
    inner_h = 2 * a

    ax.add_patch(
        Rectangle(
            (outer_x, outer_y),
            outer_w,
            outer_h,
            facecolor=color,
            edgecolor=color,
            alpha=alpha,
            linewidth=line_w,
        )
    )
    ax.add_patch(Rectangle((inner_x, inner_y), inner_w, inner_h, facecolor="white", edgecolor="none"))

def draw_white_square_detail(detail_df: pd.DataFrame, output_path: Path, font_name: str) -> None:
    """绘制针对两层+细分层的白图示意。"""
    main_045 = float(detail_df[detail_df["bucket"] == "[0.45,0.50)"]["ratio_total"].iloc[0])
    main_040 = float(detail_df[detail_df["bucket"] == "[0.40,0.45)"]["ratio_total"].iloc[0])

    sub_df = detail_df[detail_df["level"] == "sub"].sort_values("bin_left", ascending=False).copy()

    fig = plt.figure(figsize=(14, 8), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.16)
    ax_square = fig.add_subplot(gs[0, 0])
    ax_info = fig.add_subplot(gs[0, 1])

    ax_square.set_facecolor("white")

    # 主层 [0.45,0.50)
    draw_interval_ring(ax_square, 0.45, 0.50, color="#D7301F", alpha=0.36, line_w=2.0)

    # 细分 [0.40,0.45)
    sub_colors = {
        "[0.44,0.45)": "#FC8D59",
        "[0.43,0.44)": "#FDAE6B",
        "[0.42,0.43)": "#FDD49E",
        "[0.41,0.42)": "#9ECAE1",
        "[0.40,0.41)": "#6BAED6",
    }

    for _, row in sub_df.iterrows():
        bucket = str(row["bucket"])
        draw_interval_ring(
            ax_square,
            a=float(row["bin_left"]),
            b=float(row["bin_right"]),
            color=sub_colors.get(bucket, "#74C476"),
            alpha=0.48,
            line_w=1.8,
        )

    # 边界线
    boundary_values = [0.45, 0.44, 0.43, 0.42, 0.41, 0.40]
    boundary_colors = ["#B30000", "#E6550D", "#FD8D3C", "#FDD0A2", "#3182BD", "#08519C"]
    for d_val, color in zip(boundary_values, boundary_colors):
        x0 = 0.5 - d_val
        y0 = 0.5 - d_val
        w = 2 * d_val
        ax_square.add_patch(Rectangle((x0, y0), w, w, fill=False, edgecolor=color, linewidth=2.0))

    ax_square.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor="#B30000", linewidth=2.4))

    ax_square.set_xlim(0, 1)
    ax_square.set_ylim(0, 1)
    ax_square.set_aspect("equal")
    ax_square.set_xticks([0, 0.1, 0.5, 0.9, 1.0])
    ax_square.set_yticks([0, 0.1, 0.5, 0.9, 1.0])
    ax_square.grid(alpha=0.22, linestyle=":")
    ax_square.set_xlabel("归一化 X", fontname=font_name)
    ax_square.set_ylabel("归一化 Y", fontname=font_name)
    ax_square.set_title("白图示意：外层与 [0.40,0.45) 细分区间", fontsize=15, pad=10, fontname=font_name)

    # 右侧信息面板
    ax_info.axis("off")
    y = 0.96
    ax_info.text(0.02, y, "区间占比（基于剔除中心离散值后的样本）", fontsize=14, weight="bold", fontname=font_name)
    y -= 0.08
    ax_info.text(0.03, y, f"[0.45,0.50)：{main_045 * 100:.2f}%", fontsize=13, color="#B30000", fontname=font_name)
    y -= 0.06
    ax_info.text(0.03, y, f"[0.40,0.45)：{main_040 * 100:.2f}%", fontsize=13, color="#08519C", fontname=font_name)
    y -= 0.08
    ax_info.text(0.02, y, "[0.40,0.45) 细分（每层 0.01）", fontsize=13, weight="bold", fontname=font_name)
    y -= 0.06

    for _, row in sub_df.iterrows():
        bucket = str(row["bucket"])
        c = sub_colors.get(bucket, "#333333")
        ratio_total = float(row["ratio_total"]) * 100
        ratio_parent = float(row["ratio_in_040_045"]) * 100
        ax_info.text(
            0.03,
            y,
            f"{bucket}: {ratio_total:.2f}%  （占9.60%中的 {ratio_parent:.2f}%）",
            fontsize=11.5,
            color=c,
            fontname=font_name,
        )
        y -= 0.053

    y -= 0.01
    ax_info.text(0.02, y, "反向边界框：", fontsize=12.5, weight="bold", fontname=font_name)
    y -= 0.055
    ax_info.text(0.03, y, "前2层累计 [0.40,0.50)：97.03%", fontsize=11.5, fontname=font_name)
    y -= 0.045
    ax_info.text(0.03, y, "中心保留框 = [0.10,0.10]~[0.90,0.90]", fontsize=11.5, fontname=font_name)
    y -= 0.060
    ax_info.text(0.03, y, "前3层累计 [0.35,0.50)：98.50%", fontsize=11.5, fontname=font_name)
    y -= 0.045
    ax_info.text(0.03, y, "中心保留框 = [0.15,0.15]~[0.85,0.85]", fontsize=11.5, fontname=font_name)

    fig.suptitle("水印外层分布细分示意", fontsize=18, y=0.98, fontname=font_name)
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.08, top=0.91, wspace=0.15)
    fig.savefig(output_path, dpi=220, facecolor="white")
    plt.close(fig)

def rect_from_d(d_half: float, width: int, height: int) -> Tuple[int, int, int, int]:
    """将 d 半径转换为像素矩形。"""
    left = int(round((0.5 - d_half) * width))
    top = int(round((0.5 - d_half) * height))
    right = int(round((0.5 + d_half) * width)) - 1
    bottom = int(round((0.5 + d_half) * height)) - 1
    left = max(0, min(left, width - 1))
    top = max(0, min(top, height - 1))
    right = max(0, min(right, width - 1))
    bottom = max(0, min(bottom, height - 1))
    return left, top, right, bottom

def draw_detail_boxes_on_viz(src_dir: Path, out_dir: Path) -> None:
    """在可视化图上叠加两层+细分框（无文字）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(list(src_dir.glob("*_viz.jpg")) + list(src_dir.glob("*_viz.png")))
    images = images[:5]

    line_defs: List[Tuple[float, Tuple[int, int, int]]] = [
        (0.50, (179, 0, 0)),
        (0.45, (211, 47, 47)),
        (0.44, (239, 108, 0)),
        (0.43, (245, 124, 0)),
        (0.42, (253, 174, 107)),
        (0.41, (113, 174, 225)),
        (0.40, (8, 81, 156)),
    ]

    for path in images:
        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        line_w = max(3, int(min(width, height) * 0.004))

        for d_val, color in line_defs:
            rect = rect_from_d(d_val, width, height)
            draw.rectangle(rect, outline=color, width=line_w)

        out_path = out_dir / f"{path.stem}_d_045_040045_detail.jpg"
        image.save(out_path, quality=95)

def main() -> None:
    """主流程。"""
    base_results = Path(r"D:\workspace\gemini_batch_api\Gemini\results")
    source_csv = base_results / "watermark_detect_channels_001.csv"
    detail_csv = base_results / "watermark_bucket_040_045_detail.csv"
    detail_png = base_results / "watermark_occupancy_square_045_040045_detail.png"

    viz_dir = Path(r"D:\workspace\yolo11-watermark\api\output\viz")
    viz_out_dir = viz_dir / "interval_overlay_045_040045_detail"

    font_name = configure_matplotlib()

    d_series = extract_d_values(source_csv, center_threshold=0.2425)
    detail_df = build_detail_table(d_series)

    detail_df = detail_df.round({"bin_left": 4, "bin_right": 4, "ratio_total": 6, "ratio_in_040_045": 6})
    detail_df.to_csv(detail_csv, index=False, encoding="utf-8-sig")

    draw_white_square_detail(detail_df, detail_png, font_name)
    draw_detail_boxes_on_viz(viz_dir, viz_out_dir)

    print(f"中文字体: {font_name}")
    print(f"已生成: {detail_csv}")
    print(f"已生成: {detail_png}")
    print(f"已生成目录: {viz_out_dir}")

if __name__ == "__main__":
    main()
