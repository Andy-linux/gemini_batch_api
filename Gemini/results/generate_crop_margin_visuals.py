"""生成裁切边距推荐表与分桶示意图。"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Rectangle


def pick_chinese_font() -> str:
    """选择可用的中文字体。"""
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
    """配置 Matplotlib 的中文显示。"""
    font_name = pick_chinese_font()
    plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return font_name


def infer_channel(custom_id: str) -> str:
    """从 custom_id 推断 channel。"""
    if not isinstance(custom_id, str):
        return "UNKNOWN"
    stripped = custom_id.strip()
    if not stripped:
        return "UNKNOWN"
    m = re.match(r"^(.*)_\d+$", stripped)
    if m:
        channel = m.group(1).strip()
        return channel if channel else stripped
    return stripped


def parse_bbox_cell(value: Any) -> List[Tuple[float, float, float, float]]:
    """解析 bbox 字段，返回框列表。"""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text or text == "[]":
            return []
        try:
            parsed = ast.literal_eval(text)
        except Exception:
            return []
    else:
        parsed = value

    boxes: List[Tuple[float, float, float, float]] = []

    def as_box(item: Any) -> Optional[Tuple[float, float, float, float]]:
        if isinstance(item, (list, tuple)) and len(item) >= 4:
            try:
                x1 = float(item[0])
                y1 = float(item[1])
                x2 = float(item[2])
                y2 = float(item[3])
                return (x1, y1, x2, y2)
            except Exception:
                return None
        return None

    one_box = as_box(parsed)
    if one_box is not None:
        return [one_box]

    if isinstance(parsed, (list, tuple)):
        for item in parsed:
            box = as_box(item)
            if box is not None:
                boxes.append(box)

    return boxes


def load_threshold_from_report(report_path: Path, default: float = 0.15) -> float:
    """从历史报告中读取中心离散值阈值。"""
    if not report_path.exists():
        return default
    text = report_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"t\s*=\s*([0-9]*\.?[0-9]+)", text)
    if not m:
        return default
    try:
        t = float(m.group(1))
        if 0.0 <= t < 0.5:
            return t
    except Exception:
        pass
    return default


def build_bbox_dataframe(csv_path: Path) -> pd.DataFrame:
    """解析原始 CSV 并构建 bbox 明细。"""
    raw_df = pd.read_csv(csv_path)
    records: List[Dict[str, Any]] = []

    for _, row in raw_df.iterrows():
        channel = infer_channel(str(row.get("custom_id", "")))
        boxes = parse_bbox_cell(row.get("bboxes"))
        if not boxes:
            continue

        for x1, y1, x2, y2 in boxes:
            left = min(x1, x2)
            top = min(y1, y2)
            right = max(x1, x2)
            bottom = max(y1, y2)

            if not np.isfinite([left, top, right, bottom]).all():
                continue
            if right <= left or bottom <= top:
                continue

            # 此数据源以归一化坐标为主；越界值直接跳过
            if left < 0 or top < 0 or right > 1 or bottom > 1:
                continue

            width = right - left
            height = bottom - top
            cx = (left + right) / 2
            cy = (top + bottom) / 2
            d = max(abs(cx - 0.5), abs(cy - 0.5))
            edge_clearance = min(left, top, 1 - right, 1 - bottom)

            records.append(
                {
                    "channel": channel,
                    "left": left,
                    "top": top,
                    "right": right,
                    "bottom": bottom,
                    "width": width,
                    "height": height,
                    "cx": cx,
                    "cy": cy,
                    "d": d,
                    "edge_clearance": edge_clearance,
                }
            )

    return pd.DataFrame(records)


def build_bucket_table(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """构建 d 分桶统计表。"""
    bins = np.linspace(0, 0.5, 11)
    labels = [f"[{bins[i]:.2f},{bins[i + 1]:.2f})" for i in range(len(bins) - 1)]
    bucket = pd.cut(filtered_df["d"], bins=bins, labels=labels, include_lowest=True, right=False)
    counts = bucket.value_counts(sort=False).reindex(labels, fill_value=0)
    total = int(counts.sum())
    ratio = counts / total if total else counts

    bucket_df = pd.DataFrame(
        {
            "bucket": labels,
            "bin_left": bins[:-1],
            "bin_right": bins[1:],
            "count": counts.values,
            "ratio": ratio.values,
        }
    )
    bucket_df["cum_ratio_center_out"] = bucket_df["ratio"].cumsum()
    bucket_df["cum_ratio_outer_in"] = bucket_df["ratio"][::-1].cumsum()[::-1]
    return bucket_df


def quantile_value(series: pd.Series, q: float) -> float:
    """安全分位数计算。"""
    if series.empty:
        return 0.0
    return float(series.quantile(q))


def build_overall_recommendation(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """构建全量裁切边距推荐表。"""
    keep_rates = [0.90, 0.95, 0.99]
    rows: List[Dict[str, Any]] = []

    for keep in keep_rates:
        strict_margin = quantile_value(filtered_df["edge_clearance"], 1.0 - keep)
        strict_achieve = float((filtered_df["edge_clearance"] >= strict_margin).mean())

        d_quantile = quantile_value(filtered_df["d"], keep)
        center_margin = max(0.0, 0.5 - d_quantile)
        center_achieve = float((filtered_df["d"] <= (0.5 - center_margin)).mean())

        rows.append(
            {
                "口径": "bbox完整保留",
                "目标保留率": keep,
                "建议最大裁切边距": strict_margin,
                "理论达成占比": strict_achieve,
                "备注": "四边等比例裁切后，bbox 必须完全保留",
            }
        )
        rows.append(
            {
                "口径": "仅保留水印中心",
                "目标保留率": keep,
                "建议最大裁切边距": center_margin,
                "理论达成占比": center_achieve,
                "备注": "允许 bbox 被截断，但中心点需在裁切后画面内",
            }
        )

    rec_df = pd.DataFrame(rows)
    return rec_df


def build_channel_recommendation(filtered_df: pd.DataFrame, min_count: int = 10) -> pd.DataFrame:
    """构建按 channel 的裁切边距推荐表。"""
    keep_rates = [0.90, 0.95, 0.99]
    records: List[Dict[str, Any]] = []

    grouped = filtered_df.groupby("channel", dropna=False)
    for channel, grp in grouped:
        count = int(len(grp))
        if count < min_count:
            continue

        row: Dict[str, Any] = {
            "channel": channel,
            "样本数": count,
        }

        for keep in keep_rates:
            key_pct = str(int(keep * 100))
            strict_margin = quantile_value(grp["edge_clearance"], 1.0 - keep)
            center_margin = max(0.0, 0.5 - quantile_value(grp["d"], keep))
            row[f"bbox完整保留_{key_pct}"] = strict_margin
            row[f"仅保留中心_{key_pct}"] = center_margin

        records.append(row)

    out_df = pd.DataFrame(records)
    if out_df.empty:
        return out_df
    out_df = out_df.sort_values(["样本数", "channel"], ascending=[False, True]).reset_index(drop=True)
    return out_df


def plot_occupancy_square(
    bucket_df: pd.DataFrame,
    threshold_t: float,
    output_path: Path,
    font_name: str,
) -> None:
    """绘制白底分区占比示意图。"""
    nonzero = bucket_df[bucket_df["count"] > 0].copy()
    nonzero = nonzero.sort_values("bin_left", ascending=False).reset_index(drop=True)

    color_list = [
        "#B30000",
        "#E34A33",
        "#FC8D59",
        "#FDBB84",
        "#2B8CBE",
        "#74A9CF",
        "#A6BDDB",
        "#D0D1E6",
        "#9E9AC8",
        "#6A51A3",
    ]

    fig = plt.figure(figsize=(14, 8), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.15)
    ax_square = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    # 左图：白底同心方环
    ax_square.set_facecolor("white")
    ax_square.add_patch(Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#222222", linewidth=2.0))

    for idx, row in nonzero.iterrows():
        left = float(row["bin_left"])
        right = float(row["bin_right"])
        ratio = float(row["ratio"])
        color = color_list[idx % len(color_list)]

        outer_x = 0.5 - right
        outer_y = 0.5 - right
        outer_w = 2 * right
        outer_h = 2 * right

        inner_x = 0.5 - left
        inner_y = 0.5 - left
        inner_w = 2 * left
        inner_h = 2 * left

        ax_square.add_patch(
            Rectangle(
                (outer_x, outer_y),
                outer_w,
                outer_h,
                facecolor=color,
                edgecolor=color,
                alpha=0.35,
                linewidth=2.0,
            )
        )
        ax_square.add_patch(
            Rectangle(
                (inner_x, inner_y),
                inner_w,
                inner_h,
                facecolor="white",
                edgecolor="none",
            )
        )

        text_y = min(0.985, 0.5 + right - 0.012)
        ax_square.text(
            0.98,
            text_y,
            f"{row['bucket']}：{ratio * 100:.2f}%",
            ha="right",
            va="center",
            fontsize=10,
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.5},
            fontname=font_name,
        )

    # 中央离散值剔除区
    c_left = 0.5 - threshold_t
    c_size = 2 * threshold_t
    ax_square.add_patch(
        Rectangle(
            (c_left, c_left),
            c_size,
            c_size,
            facecolor="#F3F3F3",
            edgecolor="#666666",
            linestyle="--",
            linewidth=1.5,
            hatch="///",
            alpha=0.45,
        )
    )
    ax_square.text(
        0.5,
        0.5,
        f"中心离散剔除区\nd < {threshold_t:.4f}",
        ha="center",
        va="center",
        fontsize=11,
        color="#444444",
        fontname=font_name,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.9, "pad": 3.0},
    )

    ax_square.set_xlim(0, 1)
    ax_square.set_ylim(0, 1)
    ax_square.set_aspect("equal")
    ax_square.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_square.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_square.grid(alpha=0.25, linestyle=":")
    ax_square.set_xlabel("归一化 X", fontname=font_name)
    ax_square.set_ylabel("归一化 Y", fontname=font_name)
    ax_square.set_title("白图分区占比示意（同心方环）", fontsize=15, pad=12, fontname=font_name)

    # 右图：桶占比条形图（由外向内）
    bar_df = nonzero.copy()
    bar_df["ratio_pct"] = bar_df["ratio"] * 100
    y_labels = [str(v) for v in bar_df["bucket"]]
    y = np.arange(len(bar_df))

    ax_bar.barh(y, bar_df["ratio_pct"], color=[color_list[i % len(color_list)] for i in range(len(bar_df))], alpha=0.82)
    for yi, v in enumerate(bar_df["ratio_pct"]):
        ax_bar.text(v + 0.25, yi, f"{v:.2f}%", va="center", fontsize=10, fontname=font_name)

    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(y_labels, fontname=font_name)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("占比（%）", fontname=font_name)
    ax_bar.set_title("分桶占比（由外向内）", fontsize=14, pad=10, fontname=font_name)
    ax_bar.grid(axis="x", alpha=0.25, linestyle=":")

    fig.suptitle("水印出现区间占比与空间分布示意", fontsize=18, y=0.98, fontname=font_name)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.08, top=0.90, wspace=0.18)
    fig.savefig(output_path, dpi=220, facecolor="white")
    plt.close(fig)


def plot_margin_recommendation(rec_df: pd.DataFrame, output_path: Path, font_name: str) -> None:
    """绘制裁切边距推荐对比图。"""
    df = rec_df.copy()
    keep_labels = ["90%", "95%", "99%"]
    keep_values = [0.90, 0.95, 0.99]

    strict = [float(df[(df["口径"] == "bbox完整保留") & (df["目标保留率"] == k)]["建议最大裁切边距"].iloc[0]) for k in keep_values]
    center = [float(df[(df["口径"] == "仅保留水印中心") & (df["目标保留率"] == k)]["建议最大裁切边距"].iloc[0]) for k in keep_values]

    x = np.arange(len(keep_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6), dpi=220)
    b1 = ax.bar(x - width / 2, strict, width, label="bbox完整保留", color="#5DA5DA", alpha=0.88)
    b2 = ax.bar(x + width / 2, center, width, label="仅保留水印中心", color="#F17CB0", alpha=0.88)

    for bars in [b1, b2]:
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 0.0006,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontname=font_name,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(keep_labels, fontname=font_name)
    ax.set_ylabel("建议最大裁切边距（归一化）", fontname=font_name)
    ax.set_xlabel("目标保留率", fontname=font_name)
    ax.set_title("裁切边距推荐（两种口径）", fontsize=15, pad=12, fontname=font_name)
    ax.legend(prop={"family": font_name, "size": 11})
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.set_ylim(0, max(center) * 1.25 if max(center) > 0 else 0.02)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, facecolor="white")
    plt.close(fig)


def build_markdown_report(
    output_path: Path,
    threshold_t: float,
    raw_count: int,
    filtered_count: int,
    rec_df: pd.DataFrame,
    font_name: str,
) -> None:
    """生成补充报告。"""
    lines: List[str] = []
    lines.append("# 裁切边距推荐补充说明")
    lines.append("")
    lines.append("## 1. 中央离散值剔除")
    lines.append(f"- 使用阈值 `d < {threshold_t:.4f}` 作为中央离散值剔除区。")
    lines.append(f"- 原始有效 bbox 数：{raw_count:,}。")
    lines.append(f"- 剔除后用于策略统计的 bbox 数：{filtered_count:,}。")
    lines.append("")
    lines.append("## 2. 裁切边距推荐表（全量）")
    lines.append("| 口径 | 目标保留率 | 建议最大裁切边距 | 理论达成占比 |")
    lines.append("|---|---:|---:|---:|")
    for _, row in rec_df.iterrows():
        lines.append(
            f"| {row['口径']} | {row['目标保留率'] * 100:.0f}% | "
            f"{row['建议最大裁切边距']:.4f} | {row['理论达成占比'] * 100:.2f}% |"
        )
    lines.append("")
    lines.append("## 3. 图像文件")
    lines.append("- `watermark_occupancy_square_overall.png`：白图分桶分区域示意图（含多层颜色标注）。")
    lines.append("- `watermark_crop_margin_recommendation.png`：90/95/99 保留率的裁切边距推荐对比图。")
    lines.append("")
    lines.append("## 4. 中文显示")
    lines.append(f"- 本次图表字体使用：`{font_name}`，确保中文标签正常显示。")
    lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """主流程。"""
    base_dir = Path(__file__).resolve().parent
    source_csv = base_dir / "watermark_detect_channels_001.csv"
    report_path = base_dir / "watermark_analysis_report.md"

    output_bucket = base_dir / "watermark_bucket_overall.csv"
    output_recommendation = base_dir / "watermark_crop_margin_recommendation.csv"
    output_recommendation_by_channel = base_dir / "watermark_crop_margin_recommendation_by_channel.csv"
    output_square_png = base_dir / "watermark_occupancy_square_overall.png"
    output_margin_png = base_dir / "watermark_crop_margin_recommendation.png"
    output_markdown = base_dir / "watermark_crop_margin_recommendation.md"

    font_name = configure_matplotlib()

    bbox_df = build_bbox_dataframe(source_csv)
    if bbox_df.empty:
        raise ValueError("未解析到有效 bbox，无法生成裁切策略。")

    threshold_t = load_threshold_from_report(report_path, default=0.15)
    filtered_df = bbox_df[bbox_df["d"] >= threshold_t].copy()

    bucket_df = build_bucket_table(filtered_df)
    rec_df = build_overall_recommendation(filtered_df)
    rec_by_channel_df = build_channel_recommendation(filtered_df, min_count=10)

    # 覆盖写入输出
    bucket_df = bucket_df.round(
        {
            "bin_left": 4,
            "bin_right": 4,
            "ratio": 6,
            "cum_ratio_center_out": 6,
            "cum_ratio_outer_in": 6,
        }
    )
    rec_df = rec_df.round({"目标保留率": 4, "建议最大裁切边距": 4, "理论达成占比": 4})
    if not rec_by_channel_df.empty:
        number_cols = [c for c in rec_by_channel_df.columns if c != "channel" and c != "样本数"]
        rec_by_channel_df[number_cols] = rec_by_channel_df[number_cols].round(4)

    bucket_df.to_csv(output_bucket, index=False, encoding="utf-8-sig")
    rec_df.to_csv(output_recommendation, index=False, encoding="utf-8-sig")
    rec_by_channel_df.to_csv(output_recommendation_by_channel, index=False, encoding="utf-8-sig")

    plot_occupancy_square(bucket_df, threshold_t, output_square_png, font_name)
    plot_margin_recommendation(rec_df, output_margin_png, font_name)
    build_markdown_report(
        output_markdown,
        threshold_t,
        raw_count=len(bbox_df),
        filtered_count=len(filtered_df),
        rec_df=rec_df,
        font_name=font_name,
    )

    print(f"中文字体: {font_name}")
    print(f"已生成: {output_recommendation}")
    print(f"已生成: {output_recommendation_by_channel}")
    print(f"已生成: {output_square_png}")
    print(f"已生成: {output_margin_png}")
    print(f"已生成: {output_markdown}")


if __name__ == "__main__":
    main()
