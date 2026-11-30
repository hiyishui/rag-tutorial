"""第二章第一节示例：把三种格式的解析结果统一包装成 LangChain 的 Document，作为下一节“分块”的输入。

复用本节前面的脚本：04_parse_html.py、04_parse_pdf.py、04_pdf_layout.py、04_parse_docx.py。
运行（在项目根目录）：uv run python code/C2/04_loaders.py
"""

import re
from importlib import import_module
from pathlib import Path

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[2]  # code/C2/xxx.py 向上两级是项目根目录
html_demo = import_module("04_parse_html")
pdf_demo = import_module("04_parse_pdf")
layout_demo = import_module("04_pdf_layout")
docx_demo = import_module("04_parse_docx")


class GovHtmlLoader(BaseLoader):
    """中国政府网的法规页面：按 id 取正文容器，元数据取自题注和 <meta> 标签。"""

    def __init__(self, url=html_demo.URL, cache=html_demo.CACHE):
        self.url, self.cache = url, cache

    def lazy_load(self):
        html = html_demo.fetch_html(self.url, self.cache)
        paragraphs = html_demo.article_paragraphs(html)
        metadata = {**html_demo.page_metadata(html, paragraphs), "source": self.url, "format": "html"}
        yield Document(page_content="\n".join(paragraphs[2:]), metadata=metadata)


class OcrPdfLoader(BaseLoader):
    """没有文字层的 PDF：渲染成图片做 OCR，再还原版面。关闭方向分类，原因见 04_pdf_layout.py。"""

    def __init__(self, path=pdf_demo.PDF):
        self.path = path

    def lazy_load(self):
        paragraphs = layout_demo.to_paragraphs(pdf_demo.load_ocr(self.path, use_cls=False))
        metadata = {"title": paragraphs[0], "source": str(self.path.relative_to(ROOT)),
                    **html_demo.note_dates(paragraphs[1]), "format": "pdf", "parser": "rapidocr"}
        yield Document(page_content="\n".join(paragraphs[2:]), metadata=metadata)


class DocxLawLoader(BaseLoader):
    """Word 版法规：正文段落合成一个 Document；表格里的每条记录单独成为一个 Document。"""

    def __init__(self, path=docx_demo.DOCX):
        self.path = path

    def lazy_load(self):
        blocks = docx_demo.parse_docx(self.path)
        paragraphs = [text for kind, text in blocks if kind == "paragraph"]
        effective = re.search(rf"自({html_demo.DATE})起施行", "".join(paragraphs))
        base = {"title": paragraphs[0], "source": str(self.path.relative_to(ROOT)),
                "effective": effective.group(1) if effective else None, "format": "docx"}
        yield Document(page_content="\n".join(paragraphs[2:]), metadata={**base, "block": "text"})
        for kind, text in blocks:
            if kind == "table_row":
                yield Document(page_content=text, metadata={**base, "block": "table_row"})


if __name__ == "__main__":
    all_docs = []
    for loader in [GovHtmlLoader(), OcrPdfLoader(), DocxLawLoader()]:
        docs = loader.load()  # BaseLoader.load() 就是 list(self.lazy_load())
        all_docs += docs
        print(f"== {type(loader).__name__}：{len(docs)} 个 Document，共 {sum(len(d.page_content) for d in docs)} 字 ==")
        print(f"metadata：{docs[0].metadata}")
        print(f"page_content 开头：{docs[0].page_content[:40]}…")
        if len(docs) > 1:
            print(f"最后一个 Document：{docs[-1].page_content}")
        print()

    html_doc, pdf_doc = all_docs[0], all_docs[1]
    same = re.sub(r"\s+", "", html_doc.page_content) == re.sub(r"\s+", "", pdf_doc.page_content)
    print(f"合计 {len(all_docs)} 个 Document；网页版与 PDF 版正文（去掉空白后）完全相同：{'是' if same else '否'}")
