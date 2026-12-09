"""Generate a clean, large-font A4 PDF with the complete Taylor expansion formulas
for testing Hybrid PDF Plotter's formula + handwriting pipeline."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PDF = PROJECT_ROOT / "samples" / "taylor_formula_test.pdf"


def build_taylor_pdf(output_path: Path = OUTPUT_PDF) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Standard TrueType embedding (type 42) so PyMuPDF extracts crisp text & vector
    # fraction bars and triggers formula_engine cleanly.
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # Standard A4 portrait: 210 x 297 mm -> inches
    fig = plt.figure(figsize=(210.0 / 25.4, 297.0 / 25.4), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 210.0)
    ax.set_ylim(297.0, 0.0)  # top-left origin in mm
    ax.axis("off")

    # Title (y >= 24 mm so header filter never touches it)
    ax.text(
        105.0,
        28.0,
        "泰勒展开公式测试（Taylor Series Expansion）",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
        color="#000000",
    )
    ax.plot([16.0, 194.0], [36.0, 36.0], color="#000000", linewidth=0.9)

    # Section 1: General Taylor formula with remainder
    ax.text(16.0, 46.0, "一、一般形式的泰勒展开公式（在 x0 处展开）", fontsize=13.5, fontweight="bold", color="#000000")

    ax.text(
        18.0,
        68.0,
        r"$f(x) = f(x_0) + f'(x_0)(x-x_0) + \frac{f''(x_0)}{2!}(x-x_0)^2 + \cdots + \frac{f^{(n)}(x_0)}{n!}(x-x_0)^n + R_n(x)$",
        fontsize=13.0,
        color="#000000",
        va="center",
    )

    ax.text(
        18.0,
        92.0,
        r"$f(x) = \sum_{k=0}^{n} \frac{f^{(k)}(x_0)}{k!}(x - x_0)^k + R_n(x)$",
        fontsize=15.0,
        color="#000000",
        va="center",
    )

    # Section 2: Lagrange & Peano remainders
    ax.text(16.0, 114.0, "二、余项表达式（拉格朗日余项与佩亚诺余项）", fontsize=13.5, fontweight="bold", color="#000000")

    ax.text(
        18.0,
        134.0,
        r"$R_n(x) = \frac{f^{(n+1)}(\xi)}{(n+1)!}(x - x_0)^{n+1}, \quad \xi \in (x_0, x)$",
        fontsize=14.0,
        color="#000000",
        va="center",
    )
    ax.text(
        18.0,
        154.0,
        r"$R_n(x) = o\left((x - x_0)^n\right) \quad (x \to x_0)$",
        fontsize=14.0,
        color="#000000",
        va="center",
    )

    # Section 3: Common Maclaurin series (x0 = 0)
    ax.text(16.0, 174.0, "三、常用初等函数的麦克劳林展开（x0 = 0）", fontsize=13.5, fontweight="bold", color="#000000")

    maclaurin = [
        (194.0, r"$e^x = \sum_{n=0}^{\infty} \frac{x^n}{n!} = 1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \cdots + \frac{x^n}{n!} + o(x^n)$"),
        (216.0, r"$\sin x = \sum_{n=0}^{\infty} \frac{(-1)^n}{(2n+1)!} x^{2n+1} = x - \frac{x^3}{3!} + \frac{x^5}{5!} - \cdots + o(x^{2n+1})$"),
        (238.0, r"$\cos x = \sum_{n=0}^{\infty} \frac{(-1)^n}{(2n)!} x^{2n} = 1 - \frac{x^2}{2!} + \frac{x^4}{4!} - \cdots + o(x^{2n})$"),
        (260.0, r"$\ln(1+x) = \sum_{n=1}^{\infty} \frac{(-1)^{n-1}}{n} x^n = x - \frac{x^2}{2} + \frac{x^3}{3} - \cdots + o(x^n) \quad (-1 < x \leq 1)$"),
    ]
    for y_mm, expr in maclaurin:
        ax.text(18.0, y_mm, expr, fontsize=12.5, color="#000000", va="center")

    fig.savefig(str(output_path), format="pdf")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    path = build_taylor_pdf()
    print(f"wrote {path}")
