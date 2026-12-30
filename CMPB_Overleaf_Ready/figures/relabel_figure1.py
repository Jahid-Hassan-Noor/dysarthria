"""Relabel the raster-backed study-design figure without changing its data.

Run from any directory with bundled/system Poppler and Pillow available.
The original is preserved as Figure_1_v4_optimized_source.pdf.
"""
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "Figure_1_v4_optimized_source.pdf"
TARGET = HERE / "Figure_1_v4_optimized.pdf"
SCALE = 2  # Coordinates below use the 1800 x 1400 inspection raster.
FONT = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
BOLD = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")


def font(size, bold=False):
    return ImageFont.truetype(str(BOLD if bold else FONT), size * SCALE)


def xy(point):
    return tuple(round(v * SCALE) for v in point)


with tempfile.TemporaryDirectory() as directory:
    raster = Path(directory) / "figure"
    subprocess.run([
        "pdftoppm", "-f", "1", "-l", "1", "-singlefile", "-scale-to-x",
        str(1800 * SCALE), "-scale-to-y", str(1400 * SCALE), "-png",
        str(SOURCE), str(raster),
    ], check=True)
    image = Image.open(raster.with_suffix(".png")).convert("RGB")
    draw = ImageDraw.Draw(image)

    # Sample each background row from blank space in the same card. This
    # preserves the subtle original gradients under the replaced labels.
    def clear(x0, y0, x1, y1, sample_x):
        for y in range(y0 * SCALE, y1 * SCALE):
            color = image.getpixel((sample_x * SCALE, y))
            draw.line((x0 * SCALE, y, x1 * SCALE, y), fill=color)

    green = (46, 87, 88)
    navy = (29, 39, 55)
    brown = (125, 56, 32)

    # Panel C: rename the two inference levels precisely.
    clear(501, 851, 890, 903, 890)
    draw.ellipse(xy((499, 852, 542, 895)), fill=green)
    draw.text(xy((513, 855)), "2", font=font(29, True), fill="white")
    draw.text(xy((549, 854)), "Numerically matches?", font=font(27, True), fill=green)
    clear(973, 850, 1351, 1012, 1348)
    draw.ellipse(xy((974, 851, 1017, 894)), fill=green)
    draw.text(xy((988, 854)), "3", font=font(29, True), fill="white")
    draw.text(xy((1030, 851)), "Response under", font=font(26, True), fill=green)
    draw.text(xy((1030, 881)), "restricted or", font=font(26, True), fill=green)
    draw.text(xy((1030, 911)), "processed input?", font=font(26, True), fill=green)
    draw.text(xy((989, 955)), "Does the locked detector", font=font(21), fill=navy)
    draw.text(xy((989, 981)), "respond to altered input?", font=font(21), fill=navy)
    clear(991, 1323, 1342, 1358, 1347)
    draw.text(xy((1001, 1328)), "hypothetical rate-response ratio F",
              font=font(18), fill=navy)

    # Panel B: the lock describes this run, with earlier author exposure.
    clear(740, 695, 1033, 739, 1110)
    draw.rounded_rectangle(xy((690, 690, 1090, 734)), radius=14*SCALE,
                           fill=(253, 244, 238), outline=(206, 130, 81), width=2*SCALE)
    draw.text(xy((713, 694)), "UA-Speech scored after lock for this run;",
              font=font(17, True), fill=navy)
    draw.text(xy((733, 714)), "authors had earlier corpus exposure",
              font=font(17, True), fill=navy)
    clear(1620, 590, 1750, 675, 1747)
    draw.text(xy((1630, 593)), "fixed-model", font=font(21), fill=navy)
    draw.text(xy((1630, 620)), "transfer", font=font(21), fill=navy)
    draw.text(xy((1630, 647)), "ROC-AUC", font=font(21), fill=navy)

    image.save(TARGET, "PDF", resolution=1800*SCALE/11.025, title="Study design")
print(TARGET)
