"""第二章第一节示例：解析 PDF——先检查有没有文字层；没有，就把页面渲染成图片再做 OCR。

数据：国务院公报 2026 年第 16 号 PDF 的第 31–33 页（data/C2/gazette_2026_16_p31-33.pdf）。
OCR 结果缓存到 data/C2/cache/（已加入 .gitignore），下一个脚本 04_pdf_layout.py 会用到。

运行（在项目根目录）：uv run python code/C2/04_parse_pdf.py
"""

import json
import time
from collections import Counter
from pathlib import Path

import pypdfium2 as pdfium
from pypdf import PdfReader
from rapidocr import RapidOCR

ROOT = Path(__file__).resolve().parents[2]  # code/C2/xxx.py 向上两级是项目根目录
PDF = ROOT / "data" / "C2" / "gazette_2026_16_p31-33.pdf"
CACHE_DIR = ROOT / "data" / "C2" / "cache"
SCALE = 2  # 渲染倍率：1 倍是 72 DPI，2 倍是 144 DPI


def inspect_text_layer(path=PDF):
    """对每一页：直接抽文字，并统计页面内容里“写文字”和“画路径”的指令各有多少。"""
    reader = PdfReader(path)
    for no, page in enumerate(reader.pages, 1):
        text = page.extract_text()
        ops = Counter(op for _, op in page.get_contents().operations)
        fonts = page["/Resources"].get("/Font")
        print(f"第 {no} 页：extract_text() 得到 {len(text.strip())} 个字符；字体：{'有' if fonts else '无'}；"
              f"文字指令 Tj/TJ {ops[b'Tj'] + ops[b'TJ']} 个；路径指令 m/l/c {ops[b'm'] + ops[b'l'] + ops[b'c']} 个")


def ocr_pdf(path=PDF, scale=SCALE, use_cls=True):
    """逐页渲染成图片，交给 RapidOCR；每个文本框保留四个角的坐标、文字和置信度。

    use_cls：是否启用方向分类（判断每一行是否倒置，倒置的先转正再识别），RapidOCR 默认启用。
    """
    engine = RapidOCR(params={"Global.log_level": "warning", "Global.use_cls": use_cls})
    pages = []
    for no, page in enumerate(pdfium.PdfDocument(path), 1):
        image = page.render(scale=scale).to_pil()
        start = time.perf_counter()
        result = engine(image)
        boxes = [
            {"box": [[round(x), round(y)] for x, y in box.tolist()], "text": text, "score": round(float(score), 3)}
            for box, text, score in zip(result.boxes, result.txts, result.scores)
        ]
        pages.append({"page": no, "width": image.width, "height": image.height,
                      "seconds": round(time.perf_counter() - start, 1), "boxes": boxes})
    return pages


def load_ocr(path=PDF, scale=SCALE, use_cls=True):
    """有缓存就读缓存，否则运行 OCR 并写入缓存。不同参数的结果分开缓存。"""
    cache = CACHE_DIR / f"ocr_{path.stem}_x{scale}_cls{int(use_cls)}.json"
    if not cache.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(ocr_pdf(path, scale, use_cls), ensure_ascii=False), encoding="utf-8")
    return json.loads(cache.read_text(encoding="utf-8"))


if __name__ == "__main__":
    print("== 1. 先检查文字层 ==")
    inspect_text_layer()

    print("\n== 2. 渲染成图片，再做 OCR（RapidOCR 默认参数）==")
    cache = CACHE_DIR / f"ocr_{PDF.stem}_x{SCALE}_cls1.json"
    cache.unlink(missing_ok=True)  # 每次重新识别，以便看到真实耗时
    pages = load_ocr()
    for p in pages:
        scores = [b["score"] for b in p["boxes"]]
        chars = sum(len(b["text"]) for b in p["boxes"])
        print(f"第 {p['page']} 页：图片 {p['width']}×{p['height']}，识别 {p['seconds']} 秒，"
              f"{len(p['boxes'])} 个文本框，{chars} 个字，最低置信度 {min(scores):.3f}")
    print(f"结果已缓存：{cache.relative_to(ROOT)}")

    print("\n== 3. 按 OCR 返回的顺序直接拼接（第 1 页前 12 个文本框）==")
    for b in pages[0]["boxes"][:12]:
        (x0, y0), (x1, _) = b["box"][0], b["box"][1]
        print(f"x={x0:4d}–{x1:4d} y={y0:4d}  {b['text']}")
