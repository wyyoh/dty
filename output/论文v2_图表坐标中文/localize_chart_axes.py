from __future__ import annotations

import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw, ImageFont


BASE_DOCX = Path(r"E:\研究生\dty\shiyan_v3\output\论文v2_批注修改\论文v2_批注修改版.docx")
OUT_DIR = Path(r"E:\研究生\dty\shiyan_v3\output\论文v2_图表坐标中文")
OUT_DOCX = OUT_DIR / "论文v2_图表坐标中文修改版.docx"
MEDIA_DIR = OUT_DIR / "media"

SIMHEI = Path(r"C:\Windows\Fonts\simhei.ttf")
TIMES = Path(r"C:\Windows\Fonts\times.ttf")


def font(size: int, chinese: bool = True) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(SIMHEI if chinese else TIMES), size)


def centered_text(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, fnt, fill="black") -> None:
    bbox = draw.textbbox((0, 0), text, font=fnt)
    x = box[0] + (box[2] - box[0] - (bbox[2] - bbox[0])) / 2
    y = box[1] + (box[3] - box[1] - (bbox[3] - bbox[1])) / 2
    draw.text((x, y), text, font=fnt, fill=fill)


def vertical_label(image: Image.Image, text: str, x: int, y0: int, y1: int, size: int = 22) -> None:
    fnt = font(size)
    label_bbox = ImageDraw.Draw(Image.new("RGBA", (10, 10))).textbbox((0, 0), text, font=fnt)
    label = Image.new("RGBA", (label_bbox[2] - label_bbox[0] + 10, label_bbox[3] - label_bbox[1] + 10), (255, 255, 255, 0))
    d = ImageDraw.Draw(label)
    d.text((5, 5), text, font=fnt, fill=(0, 0, 0, 255))
    rotated = label.rotate(90, expand=True)
    y = y0 + (y1 - y0 - rotated.height) // 2
    image.paste(rotated.convert("RGB"), (x, y), rotated)


def localize_line_chart(
    src: Path,
    dst: Path,
    title: str,
    xlabel: str,
    ylabel: str = "传输时延 (s)",
    title_size: int = 19,
    label_size: int = 18,
) -> None:
    image = Image.open(src).convert("RGB")
    w, h = image.size
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 0, w, int(h * 0.085)), fill="white")
    centered_text(draw, (0, 0, w, int(h * 0.085)), title, font(title_size))

    draw.rectangle((0, int(h * 0.925), w, h), fill="white")
    centered_text(draw, (0, int(h * 0.925), w, h), xlabel, font(label_size))

    draw.rectangle((0, int(h * 0.16), 36, int(h * 0.82)), fill="white")
    vertical_label(image, ylabel, 3, int(h * 0.16), int(h * 0.82), size=16)
    image.save(dst)


def localize_security_level_chart(src: Path, dst: Path) -> None:
    image = Image.open(src).convert("RGB")
    w, h = image.size
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 0, w, int(h * 0.09)), fill="white")
    centered_text(draw, (0, 0, w, int(h * 0.09)), "安全等级与传输时延关系", font(19))

    draw.rectangle((0, int(h * 0.875), w, h), fill="white")
    tick_font = font(15)
    label_font = font(17)
    for x, text in [(0.13, "等级1"), (0.42, "等级2"), (0.71, "等级3")]:
        centered_text(draw, (int(w * x) - 55, int(h * 0.88), int(w * x) + 55, int(h * 0.93)), text, tick_font)
    centered_text(draw, (0, int(h * 0.935), w, h), "安全等级", label_font)

    draw.rectangle((0, int(h * 0.16), 34, int(h * 0.83)), fill="white")
    vertical_label(image, "传输时延 (s)", 2, int(h * 0.16), int(h * 0.83), size=15)
    image.save(dst)


def localize_ablation_chart(src: Path, dst: Path) -> None:
    image = Image.open(src).convert("RGB")
    w, h = image.size
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 0, w, int(h * 0.08)), fill="white")
    centered_text(draw, (0, 0, w, int(h * 0.08)), "消融实验", font(24))

    draw.rectangle((0, int(h * 0.825), w, h), fill="white")
    tick_font = font(18)
    for x, text in [(0.19, "ACFE"), (0.42, "仅压缩"), (0.65, "仅分片"), (0.88, "仅加密")]:
        centered_text(draw, (int(w * x) - 70, int(h * 0.84), int(w * x) + 70, int(h * 0.895)), text, tick_font)
    centered_text(draw, (0, int(h * 0.925), w, h), "方案", font(21))

    draw.rectangle((3, int(h * 0.18), 52, int(h * 0.78)), fill="white")
    vertical_label(image, "传输时延 (s)", 14, int(h * 0.18), int(h * 0.78), size=25)
    image.save(dst)


def localize_boxplot_ticks(src: Path, dst: Path) -> None:
    image = Image.open(src).convert("RGB")
    w, h = image.size
    draw = ImageDraw.Draw(image)

    # The axis title is already Chinese; replace only the English tick labels.
    draw.rectangle((int(w * 0.12), int(h * 0.86), int(w * 0.90), int(h * 0.925)), fill="white")
    tick_font = font(16)
    for x, text in [(0.25, "等级1"), (0.50, "等级2"), (0.75, "等级3")]:
        centered_text(draw, (int(w * x) - 55, int(h * 0.865), int(w * x) + 55, int(h * 0.915)), text, tick_font)
    image.save(dst)


def extract_media() -> None:
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    with ZipFile(BASE_DOCX) as z:
        for name in z.namelist():
            if name.startswith("word/media/image") and name.lower().endswith(".png"):
                target = MEDIA_DIR / Path(name).name
                target.write_bytes(z.read(name))


def create_localized_images() -> dict[str, Path]:
    replacements: dict[str, Path] = {}

    specs = {
        "image2.png": ("丢包率与传输时延关系", "丢包率"),
        "image3.png": ("文件大小与传输时延关系", "文件大小 (MB)"),
        "image4.png": ("小文件大小与传输时延关系", "小文件大小 (KB)"),
        "image5.png": ("往返时延与传输时延关系", "往返时延 RTT (ms)"),
    }
    for name, (title, xlabel) in specs.items():
        out = MEDIA_DIR / name.replace(".png", "_cn.png")
        localize_line_chart(MEDIA_DIR / name, out, title, xlabel)
        replacements[f"word/media/{name}"] = out

    out6 = MEDIA_DIR / "image6_cn.png"
    localize_security_level_chart(MEDIA_DIR / "image6.png", out6)
    replacements["word/media/image6.png"] = out6

    out7 = MEDIA_DIR / "image7_cn.png"
    localize_ablation_chart(MEDIA_DIR / "image7.png", out7)
    replacements["word/media/image7.png"] = out7

    out32 = MEDIA_DIR / "image32_cn.png"
    localize_boxplot_ticks(MEDIA_DIR / "image32.png", out32)
    replacements["word/media/image32.png"] = out32
    return replacements


def repack_docx(replacements: dict[str, Path]) -> None:
    tmp = OUT_DOCX.with_suffix(".tmp.docx")
    with ZipFile(BASE_DOCX, "r") as zin, ZipFile(tmp, "w", compression=ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename in replacements:
                zout.write(replacements[item.filename], item.filename)
            else:
                zout.writestr(item, zin.read(item.filename))
    shutil.move(tmp, OUT_DOCX)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    extract_media()
    replacements = create_localized_images()
    repack_docx(replacements)
    print(OUT_DOCX)
    for name, path in replacements.items():
        print(name, "=>", path.name)


if __name__ == "__main__":
    main()
