"""在示例图上绘制 d 分桶区间与累计区间示意。"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw

INTERVALS: List[Tuple[float, Tuple[int, int, int]]] = [
    (0.45, (211, 47, 47)),
    (0.40, (245, 124, 0)),
    (0.35, (56, 142, 60)),
]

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

def draw_annotations(img: Image.Image, out_path: Path) -> None:
    """在图上仅绘制区间边界框（无文字）。"""
    vis = img.convert("RGB")
    draw = ImageDraw.Draw(vis)
    width, height = vis.size

    border_w = max(3, int(min(width, height) * 0.004))
    draw.rectangle((0, 0, width - 1, height - 1), outline=(211, 47, 47), width=border_w)

    for d_val, color in INTERVALS:
        rect = rect_from_d(d_val, width, height)
        draw.rectangle(rect, outline=color, width=border_w)

    vis.save(out_path, quality=95)

def main() -> None:
    """主函数。"""
    src_dir = Path(r"D:\workspace\yolo11-watermark\api\output\viz")
    out_dir = src_dir / "interval_overlay_3bins"
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(list(src_dir.glob("*.jpg")) + list(src_dir.glob("*.png")))
    if len(image_paths) == 0:
        raise ValueError(f"目录下未找到图片: {src_dir}")

    for path in image_paths[:5]:
        img = Image.open(path)
        output_name = path.stem + "_d_interval_3bins.jpg"
        out_path = out_dir / output_name
        draw_annotations(img, out_path)
        print(f"已生成: {out_path}")

if __name__ == "__main__":
    main()
