"""第二章第一节示例：查看 RapidOCR 的中间结果，确认第 1 页题注第一行是在哪一步丢掉的。

注意：这里替换的 run_ocr_steps 是 RapidOCR 3.10.0 的内部方法，换版本后可能不可用。
运行（在项目根目录）：uv run python code/C2/04_debug_cls.py
"""

from importlib import import_module

import pypdfium2 as pdfium
from rapidocr import RapidOCR

pdf_demo = import_module("04_parse_pdf")

image = pdfium.PdfDocument(pdf_demo.PDF)[0].render(scale=pdf_demo.SCALE).to_pil()
engine = RapidOCR(params={"Global.log_level": "warning"})
original_steps = engine.run_ocr_steps


def spy(img, op_record):
    """先照常执行检测、方向分类、识别三步，再把中间结果打印出来。"""
    det, cls, rec, crops = original_steps(img, op_record)
    print(f"检测：找到 {len(det.boxes)} 个文本框")
    for i, box in enumerate(det.boxes):
        if 330 < box[0][1] < 370:  # 题注第一行在 2 倍渲染图上的高度范围
            label, score = cls.cls_res[i]
            print(f"y={int(box[0][1])} 的文本框 → 方向分类：{label} 度（置信度 {score:.2f}）→ 识别：{rec.txts[i]!r}")
    return det, cls, rec, crops


engine.run_ocr_steps = spy
result = engine(image)
print(f"方向分类的翻转阈值 cls_thresh = {engine.cfg.Cls.cls_thresh}")
print(f"最终输出：{len(result.txts)} 个文本框（识别结果为空的框被丢弃）")
