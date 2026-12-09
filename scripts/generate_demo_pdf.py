"""Generate ``samples/demo_mixed_report.pdf`` — a 3-page M2 stress fixture.

The PDF intentionally contains every hard case the pipeline must handle:
light decorative frames, dashed data boxes, independently bordered table
cells, solid arrow heads / trajectory dots, a complex vector+text formula
block, an embedded PNG line-art flowchart, and a grayscale gradient image.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence, Tuple

import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = PROJECT_ROOT / "samples"
ASSETS_DIR = SAMPLES_DIR / "assets"
OUTPUT_PDF = SAMPLES_DIR / "demo_mixed_report.pdf"

MM = 72.0 / 25.4          # mm -> PDF points
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"

DARK = (0.10, 0.10, 0.10)
MID = (0.35, 0.35, 0.35)
LIGHT = (0.86, 0.86, 0.86)


class Canvas:
    def __init__(self, doc: fitz.Document):
        self.doc = doc
        self.page = doc.new_page(width=210.0 * MM, height=297.0 * MM)
        self.page.insert_font(fontname="msyh", fontfile=FONT_PATH)
        self.font = fitz.Font(fontfile=FONT_PATH)

    # -- text --------------------------------------------------------------
    def text_width(self, text: str, size_pt: float) -> float:
        return self.font.text_length(text, fontsize=size_pt) * 25.4 / 72.0

    def text(self, x: float, y: float, text: str, size: float = 9.0,
             color: Tuple[float, float, float] = DARK, align: str = "left"):
        if align == "center":
            x -= self.text_width(text, size) / 2.0
        elif align == "right":
            x -= self.text_width(text, size)
        self.page.insert_text(
            (x * MM, y * MM), text, fontsize=size, fontname="msyh", color=color
        )

    def text_fit(self, x: float, y: float, text: str, size: float, max_width: float,
                 color=DARK, align: str = "left"):
        fitted = size
        width = self.text_width(text, fitted)
        if width > max_width > 0:
            fitted = max(4.0, fitted * max_width / width)
        self.text(x, y, text, fitted, color=color, align=align)

    def textbox(self, x0: float, y0: float, x1: float, y1: float, text: str,
                size: float = 9.0, color=DARK, lineheight: float = 1.35) -> float:
        return self.page.insert_textbox(
            fitz.Rect(x0 * MM, y0 * MM, x1 * MM, y1 * MM),
            text,
            fontsize=size,
            fontname="msyh",
            color=color,
            lineheight=lineheight,
            align=fitz.TEXT_ALIGN_LEFT,
        )

    # -- shapes ------------------------------------------------------------
    def line(self, x0: float, y0: float, x1: float, y1: float,
             color=MID, width: float = 0.5, dashes: str | None = None):
        kwargs = dict(color=color, width=width)
        if dashes:
            kwargs["dashes"] = dashes
        self.page.draw_line((x0 * MM, y0 * MM), (x1 * MM, y1 * MM), **kwargs)

    def rect(self, x0: float, y0: float, x1: float, y1: float,
             color=MID, width: float = 0.5, fill=None, dashes: str | None = None):
        kwargs = dict(color=color, width=width, fill=fill, radius=None)
        if dashes:
            kwargs["dashes"] = dashes
        self.page.draw_rect(fitz.Rect(x0 * MM, y0 * MM, x1 * MM, y1 * MM), **kwargs)

    def box(self, x0: float, y0: float, x1: float, y1: float, label: str,
            size: float = 8.0, fill=(0.94, 0.94, 0.94)):
        self.rect(x0, y0, x1, y1, color=(0.22, 0.22, 0.22), width=0.65, fill=fill)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        fitted = size
        width = self.text_width(label, fitted)
        available = (x1 - x0) - 3.0
        if width > available > 0:
            fitted = max(4.0, fitted * available / width)
        self.text(cx, cy + fitted * 25.4 / 72.0 * 0.36, label, fitted, align="center")

    def arrow(self, x0: float, y0: float, x1: float, y1: float,
              width: float = 0.55, head_len: float = 3.6, head_width: float = 1.4,
              color=(0.12, 0.12, 0.12)):
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return
        ux, uy = dx / length, dy / length
        base_x, base_y = x1 - ux * head_len, y1 - uy * head_len
        px, py = -uy, ux
        self.line(x0, y0, base_x, base_y, color=color, width=width)
        self.page.draw_polyline(
            [
                (x1 * MM, y1 * MM),
                ((base_x + px * head_width / 2) * MM, (base_y + py * head_width / 2) * MM),
                ((base_x - px * head_width / 2) * MM, (base_y - py * head_width / 2) * MM),
            ],
            fill=color,
            color=None,
            closePath=True,
        )

    def circle(self, cx: float, cy: float, radius: float,
               color=MID, width: float = 0.6, fill=None):
        self.page.draw_circle(
            (cx * MM, cy * MM), radius * MM, color=color, width=width, fill=fill
        )

    def filled_dot(self, cx: float, cy: float, radius: float = 1.5):
        self.page.draw_circle(
            (cx * MM, cy * MM), radius * MM, color=None, fill=(0.12, 0.12, 0.12)
        )


# ---------------------------------------------------------------------------
# Raster assets
# ---------------------------------------------------------------------------
def make_flowchart_png(path: Path) -> None:
    width, height = 1600, 1000
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype(FONT_PATH, 44, index=0)
        small = ImageFont.truetype(FONT_PATH, 30, index=0)
    except Exception:
        font = ImageFont.load_default()
        small = font
    draw.text((60, 40), "嵌入式 PNG 线稿流程", fill="black", font=font)
    boxes = [
        (60, 360, 340, 600, "图像采集"),
        (420, 360, 700, 600, "二值化"),
        (780, 360, 1060, 600, "骨架化"),
        (1140, 360, 1420, 600, "G-code"),
    ]
    for x0, y0, x1, y1, label in boxes:
        draw.rectangle([x0, y0, x1, y1], outline="black", width=6)
        text_box = draw.textbbox((0, 0), label, font=font)
        tw, th = text_box[2] - text_box[0], text_box[3] - text_box[1]
        draw.text(
            ((x0 + x1 - tw) / 2, (y0 + y1 - th) / 2 - 8),
            label,
            fill="black",
            font=font,
        )
    for index in range(len(boxes) - 1):
        _, _, x1, y1, _ = boxes[index]
        x0 = boxes[index + 1][0]
        mid_y = 480
        draw.line([x1, mid_y, x0 - 26, mid_y], fill="black", width=5)
        draw.polygon(
            [(x0 - 4, mid_y), (x0 - 30, mid_y - 14), (x0 - 30, mid_y + 14)],
            fill="black",
        )
    draw.line([200, 600, 200, 760, 900, 760, 900, 600], fill="black", width=5)
    draw.polygon([(900, 596), (886, 622), (914, 622)], fill="black")
    draw.text((300, 780), "反馈：局部重采样后再输出", fill="black", font=small)
    image.save(path)


def make_gradient_png(path: Path) -> None:
    width, height = 600, 400
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)
    horizontal = 35.0 + 210.0 * x
    vertical = 18.0 * np.sin(2.0 * math.pi * y)[:, None] * (1.0 - x)[None, :]
    data = np.clip(horizontal[None, :] + vertical, 0, 255).astype(np.uint8)
    rgb = np.stack([data, data, data], axis=2)
    Image.fromarray(rgb, mode="RGB").save(path)


# ---------------------------------------------------------------------------
# Page builders
# ---------------------------------------------------------------------------
def build_page_1(doc: fitz.Document) -> None:
    canvas = Canvas(doc)

    # Light decorative outer frame (must be filtered out).
    canvas.rect(12, 12, 198, 285, color=(0.86, 0.86, 0.86), width=1.0)

    canvas.text(20, 29, "工业机器人关节结构与示教操作实验报告", 15.5, DARK)
    canvas.text(
        20,
        37,
        "实验编号：IR-2024-05     班级：机器人工程 2101     姓名：__________",
        8.5,
        MID,
    )
    canvas.line(20, 41, 190, 41, color=(0.30, 0.30, 0.30), width=0.55)

    # ---- 3-level Visio-style flowchart ---------------------------------
    canvas.box(75, 44, 135, 56, "机器人机械主体", 8.6, fill=(0.88, 0.90, 0.94))
    level2 = [
        (10, 64, 50, 76, "基座"),
        (54, 64, 94, 76, "腰部"),
        (98, 64, 138, 76, "臂部"),
        (142, 64, 182, 76, "手腕"),
    ]
    for x0, y0, x1, y1, label in level2:
        canvas.box(x0, y0, x1, y1, label, 8.2)

    # root -> level-2 bus
    canvas.line(105, 56, 105, 60, color=(0.18, 0.18, 0.18), width=0.55)
    canvas.line(30, 60, 162, 60, color=(0.18, 0.18, 0.18), width=0.55)
    for x0, _, x1, _, _ in level2:
        cx = (x0 + x1) / 2.0
        canvas.arrow(cx, 60, cx, 64)

    level3 = [
        (10, 88, 37, 102, "小臂"),
        (40.4, 88, 67.4, 102, "大臂"),
        (70.8, 88, 97.8, 102, "手腕主体"),
        (101.2, 88, 128.2, 102, "J4轴：手腕回转"),
        (131.6, 88, 158.6, 102, "J5轴：手腕摆动"),
        (162.0, 88, 189.0, 102, "J6轴：手部回转"),
    ]
    for x0, y0, x1, y1, label in level3:
        canvas.box(x0, y0, x1, y1, label, 6.3)

    canvas.line(162, 76, 162, 82, color=(0.18, 0.18, 0.18), width=0.55)
    canvas.line(23.5, 82, 175.5, 82, color=(0.18, 0.18, 0.18), width=0.55)
    for x0, _, x1, _, _ in level3:
        cx = (x0 + x1) / 2.0
        canvas.arrow(cx, 82, cx, 88)

    # ---- Mixed Chinese/English body text ------------------------------
    body = (
        "实验目的：掌握六自由度工业机器人关节坐标系的定义，熟悉示教器 DEADMAN 使能开关、"
        "COORD 坐标系切换与 SHIFT 组合键的操作流程，并记录各关节轴角度。\n"
        "实验步骤：1) 按住 DEADMAN 使能开关，等待伺服上电；2) 按 COORD 切换至关节坐标系；"
        "3) 配合 SHIFT 键点动各轴，观察 J5 = -90° 时的腕部姿态。\n"
        "速度倍率：+% 提高倍率，-% 降低倍率。X, Y, Z 为笛卡尔坐标方向，J1~J6 为关节轴编号。\n"
        "注意事项：示教过程中保持安全距离，严禁在自动模式下进入机器人工作范围。"
    )
    remaining = canvas.textbox(20, 110, 190, 190, body, size=9.0, lineheight=1.35)
    if remaining < 0:
        raise RuntimeError("page 1 body text overflowed its box")

    # ---- Two gray dashed data boxes -----------------------------------
    canvas.rect(20, 196, 190, 218, color=(0.38, 0.38, 0.38), width=0.45,
                fill=(0.94, 0.94, 0.94), dashes="[3 3] 0")
    canvas.text(24, 209, "[此处填写现场实测关节角度数据 J1~J6]", 9.0, (0.25, 0.25, 0.25))

    canvas.rect(20, 222, 190, 244, color=(0.38, 0.38, 0.38), width=0.45,
                fill=(0.94, 0.94, 0.94), dashes="[3 3] 0")
    canvas.text(24, 231, "备注：记录示教器死区、坐标切换与速度倍率设置。", 8.6, (0.25, 0.25, 0.25))
    canvas.text(24, 240, "[此处填写异常现象与处理措施]", 8.6, (0.25, 0.25, 0.25))

    # ---- Footer (must be removed) -------------------------------------
    canvas.line(20, 282, 190, 282, color=(0.45, 0.45, 0.45), width=0.45)
    canvas.text(20, 289, "工业机器人技术实验报告 Page 1 of 3", 8.5, (0.45, 0.45, 0.45))


def build_page_2(doc: fitz.Document) -> None:
    canvas = Canvas(doc)
    canvas.text(20, 28, "设备与操作记录表 / 关节轨迹图", 14.0, DARK)
    canvas.line(20, 32, 190, 32, color=(0.55, 0.55, 0.55), width=0.45)

    # ---- Table: every cell draws its own four borders (overlap test) ---
    columns = [20.0, 76.667, 133.333, 190.0]
    row_height = 14.0
    table_top = 40.0
    rows = [
        ("设备名称", "型号规格", "操作要点"),
        ("工业机器人", "IRB 1200-7/0.7", "DEADMAN 使能后点动"),
        ("示教器", "FlexPendant", "COORD 切换坐标系"),
        ("控制柜", "IRC5 Compact", "检查急停回路"),
        ("末端工具", "气动夹爪", "确认气路压力"),
    ]
    # light header shading (must be filtered as a light fill)
    canvas.rect(columns[0], table_top, columns[-1], table_top + row_height,
                color=None, fill=(0.90, 0.90, 0.90))
    for row_index, row in enumerate(rows):
        y0 = table_top + row_index * row_height
        y1 = y0 + row_height
        for column_index, value in enumerate(row):
            x0 = columns[column_index]
            x1 = columns[column_index + 1]
            # Independent borders for every cell.
            canvas.line(x0, y0, x1, y0, color=(0.20, 0.20, 0.20), width=0.45)
            canvas.line(x0, y1, x1, y1, color=(0.20, 0.20, 0.20), width=0.45)
            canvas.line(x0, y0, x0, y1, color=(0.20, 0.20, 0.20), width=0.45)
            canvas.line(x1, y0, x1, y1, color=(0.20, 0.20, 0.20), width=0.45)
            size = 8.6 if row_index == 0 else 8.2
            canvas.text_fit(x0 + 2.8, y0 + 9.2, value, size, (x1 - x0) - 5.0,
                            color=DARK)

    # ---- Left: triangular trajectory ----------------------------------
    canvas.text(20, 121, "三角形轨迹（X-Y）", 9.0, DARK)
    origin = (30.0, 200.0)
    canvas.arrow(origin[0], origin[1], 94.0, origin[1])
    canvas.arrow(origin[0], origin[1], origin[0], 133.0)
    canvas.text(95.5, 202, "X", 7.5, MID)
    canvas.text(27.0, 130.5, "Y", 7.5, MID)
    triangle = [(40.0, 192.0), (58.0, 146.0), (80.0, 188.0)]
    canvas.page.draw_polyline(
        [(x * MM, y * MM) for x, y in triangle] + [(triangle[0][0] * MM, triangle[0][1] * MM)],
        color=(0.15, 0.15, 0.15),
        width=0.65,
    )
    for point in triangle:
        canvas.filled_dot(*point, radius=1.5)
    canvas.text(33, 207, "P[2] 点1(原点)", 6.2, DARK)
    canvas.text(60, 143, "P[3] 点2", 6.2, DARK)
    canvas.text(73, 197, "P[4] 点3", 6.2, DARK)

    # ---- Right: circular trajectory -----------------------------------
    canvas.text(110, 121, "圆形轨迹（X-Y）", 9.0, DARK)
    origin_r = (120.0, 200.0)
    canvas.arrow(origin_r[0], origin_r[1], 184.0, origin_r[1])
    canvas.arrow(origin_r[0], origin_r[1], origin_r[0], 133.0)
    canvas.text(185.5, 202, "X", 7.5, MID)
    canvas.text(117.0, 130.5, "Y", 7.5, MID)
    canvas.circle(151.0, 172.0, 24.0, color=(0.15, 0.15, 0.15), width=0.65)
    dots = [
        (151.0, 148.0, "起点"),
        (175.0, 172.0, "中间点1"),
        (151.0, 196.0, "过渡点"),
        (127.0, 172.0, "中间点2"),
    ]
    for x, y, _ in dots:
        canvas.filled_dot(x, y, radius=1.5)
    canvas.text(155, 145, "起点", 6.2, DARK)
    canvas.text(167, 169, "中间点1", 6.2, DARK)
    canvas.text(155, 200, "过渡点", 6.2, DARK)
    canvas.text(107, 169, "中间点2", 6.2, DARK)

    canvas.text(20, 224, "注：表格相邻单元格边框独立绘制，用于验证重叠线段去重；坐标系箭头与轨迹点为深色实心小图形。",
                7.6, MID)


def build_page_3(doc: fitz.Document, flowchart_png: Path, gradient_png: Path) -> None:
    canvas = Canvas(doc)
    canvas.text(20, 27, "复杂数学公式与嵌入式位图混排", 14.0, DARK)
    canvas.line(20, 31, 190, 31, color=(0.55, 0.55, 0.55), width=0.45)

    intro = (
        "复杂数学公式不强转手写体：以下公式块保留原字体，并在 350 DPI 局部渲染后做原位单线化，"
        "确保分式、积分、求和与 3×3 变换矩阵精准不错位。"
    )
    remaining = canvas.textbox(20, 36, 190, 54, intro, size=9.0, lineheight=1.35)
    if remaining < 0:
        raise RuntimeError("page 3 intro overflowed")

    # ---- Formula block (text + vector fraction / radical / matrix) -----
    canvas.text(26, 82, "∂v", 12.0, DARK)
    canvas.line(22, 87, 46, 87, color=(0.12, 0.12, 0.12), width=0.65)
    canvas.text(28, 97, "∂t", 12.0, DARK)

    canvas.text(56, 100, "∫", 24.0, DARK)
    canvas.text(49, 83, "0", 7.0, DARK)
    canvas.text(62, 79, "T", 7.0, DARK)
    canvas.text(67, 99, "f(t) dt", 11.0, DARK)

    canvas.text(100, 100, "∑", 22.0, DARK)
    canvas.text(94, 83, "i=1", 7.0, DARK)
    canvas.text(108, 79, "n", 7.0, DARK)
    canvas.text(114, 99, "x", 11.0, DARK)
    canvas.text(120, 102, "i", 7.0, DARK)

    canvas.text(130, 100, "√", 16.0, DARK)
    canvas.line(138, 84, 167, 84, color=(0.12, 0.12, 0.12), width=0.65)
    canvas.text(138, 99, "a² + b²", 10.0, DARK)

    # 3x3 homogeneous transform matrix with vector brackets
    matrix_left, matrix_right = 24.0, 76.0
    matrix_top, matrix_bottom = 105.0, 137.0
    canvas.line(matrix_left, matrix_top, matrix_left, matrix_bottom, color=DARK, width=0.7)
    canvas.line(matrix_left, matrix_top, matrix_left + 3.0, matrix_top, color=DARK, width=0.7)
    canvas.line(matrix_left, matrix_bottom, matrix_left + 3.0, matrix_bottom, color=DARK, width=0.7)
    canvas.line(matrix_right, matrix_top, matrix_right, matrix_bottom, color=DARK, width=0.7)
    canvas.line(matrix_right - 3.0, matrix_top, matrix_right, matrix_top, color=DARK, width=0.7)
    canvas.line(matrix_right - 3.0, matrix_bottom, matrix_right, matrix_bottom, color=DARK, width=0.7)
    for row in range(3):
        for column in range(3):
            canvas.text(
                29.0 + column * 16.0,
                115.0 + row * 10.0,
                f"R{row + 1}{column + 1}",
                8.0,
                DARK,
            )

    canvas.text(20, 147, "公式块：分式 / 积分 / 求和 / 3×3 变换矩阵（保留原字体并单线化）",
                7.6, MID)

    # ---- Embedded PNG line-art + gradient -----------------------------
    canvas.page.insert_image(
        fitz.Rect(20 * MM, 155 * MM, 118 * MM, 217 * MM),
        filename=str(flowchart_png),
    )
    canvas.page.insert_image(
        fitz.Rect(128 * MM, 163 * MM, 178 * MM, 199 * MM),
        filename=str(gradient_png),
    )
    canvas.text(20, 222, "图 3-1 PNG 线稿流程图（位图骨架化）", 7.2, MID)
    canvas.text(128, 222, "图 3-2 灰度渐变（交叉排线）", 7.2, MID)


def main() -> Path:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    flowchart_png = ASSETS_DIR / "flowchart_lineart.png"
    gradient_png = ASSETS_DIR / "gradient_gray.png"
    make_flowchart_png(flowchart_png)
    make_gradient_png(gradient_png)

    doc = fitz.open()
    doc.set_metadata(
        {
            "title": "Hybrid PDF Plotter M2 Demo",
            "author": "hybrid_pdf_plotter",
            "subject": "Mixed PDF conversion stress fixture",
        }
    )
    build_page_1(doc)
    build_page_2(doc)
    build_page_3(doc, flowchart_png, gradient_png)
    try:
        doc.subset_fonts()
    except Exception:
        # Font subsetting is an optimisation only; the PDF is still valid.
        pass
    doc.save(str(OUTPUT_PDF), garbage=3, deflate=True)
    doc.close()
    print(f"wrote {OUTPUT_PDF}")
    return OUTPUT_PDF


if __name__ == "__main__":
    main()
