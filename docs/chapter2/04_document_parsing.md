# 第一节 文档加载与解析

第一章的知识库是整理好的纯文本，真实资料却是网页、PDF 和 Word 文件。本节解决 RAG 的第一步：把这些原始文件变成**干净的正文和有用的元数据**。结论先说在前面：解析没有万能的工具，而且出错时往往不报错。同一部《超龄劳动者基本权益保障暂行规定》，交给通用的网页正文抽取库，只得到 62 个字符的导航栏；用 pypdf 抽它的 PDF 版，一个字也抽不出来；同一套延迟退休对照表，直接读 Word 表格，大部分数值都会重复一遍。所以本节的路线是：每种格式先看清它的坑，再选方法，最后用可信版本或常识核对结果。

读完本节，你能判断一个 PDF 有没有文字层，从网页里稳妥地取出正文，正确读取 Word 表格里的合并单元格，并把三种来源统一包装成 LangChain 的 `Document`。按步骤操作大约需要 30 分钟。

## 一、问题与动机

### 1.1 要解决的问题

**文档加载（loading）是把文件读进程序；文档解析（parsing）是从读进来的内容里取出正文、结构和元数据。** 两步通常写在一起。LangChain 把完成这两步的组件叫文档加载器（document loader），它输出一组 `Document`：`page_content` 放正文，`metadata` 放标题、来源、日期这类描述信息（[第一章第三节](../chapter1/03_langchain_rag.md)用过）。

这一步值得单独讲一节，是因为后面的分块、嵌入、检索、生成都以解析结果为输入。解析时混进去的导航栏、页脚，会被当成知识检索出来；解析时丢掉的一行字，后面任何环节都补不回来。

```mermaid
flowchart TB
    A["原始文件<br/>HTML · PDF · DOCX"] --> B["加载<br/>读文件或下载网页"]
    B --> C["解析<br/>取出正文、段落、表格"]
    C --> D["清洗与核对<br/>去掉噪声，对照可信版本"]
    D --> E["Document 列表<br/>正文 + 元数据"]
    E --> F["下一节：分块"]
```

本节用三份官方文件，来源登记在 [data/README.md](https://github.com/hiyishui/rag-tutorial/blob/main/data/README.md)：

| 格式 | 文件 | 来源 | 特点 |
|---|---|---|---|
| HTML | 《超龄劳动者基本权益保障暂行规定》网页 | 中国政府网的国务院公报栏目，脚本首次运行时下载 | 页面结构不规范 |
| PDF | 同一部规定：国务院公报 2026 年第 16 号 PDF 的第 31–33 页 | `data/C2/gazette_2026_16_p31-33.pdf` | 没有文字层，双栏排版 |
| DOCX | 《全国人民代表大会常务委员会关于实施渐进式延迟法定退休年龄的决定》 | `data/C2/retirement_age_decision.docx`，从国家法律法规数据库手动下载（该站禁止自动采集） | 附件是带合并单元格的对照表 |

HTML 和 PDF 是同一部规定的两个版本，正好可以互相核对。DOCX 里的决定，是这部规定第一条写明的制定依据。

### 1.2 为什么不能简单处理

最省事的做法，是每种格式找一个现成函数直接调用。下面是实测结果，第二部分会逐一复现：

| 格式 | 最省事的做法 | 实测结果 |
|---|---|---|
| HTML | 用正则删掉所有标签 | 6818 个字符，混着脚本代码 `function goSearch(event) { var…`、导航和页脚 |
| HTML | 交给通用正文抽取库 trafilatura | 62 个字符，全是导航栏，正文一条也没有 |
| PDF | pypdf 的 `extract_text()` | 三页都是 0 个字符 |
| DOCX | python-docx 的 `doc.paragraphs` | 6 张表格里的 10191 个字一个也没读到 |
| DOCX | 逐格读 `row.cells` | 一行 9 个值读出 15 格，大部分值重复出现 |

这 5 种做法没有一个报错。程序照常运行完，只是给出了错的、缺的或重复的文本。这就是解析的难点：**失败是静默的**。所以下面每种策略都配了核对手段：首尾条文是否都在、数量是否合理、能对照时逐字对比。

## 二、三种格式的解析策略

### 2.1 HTML：先找准正文在哪

**原理。** 网页是标签和文字交织成的一棵树：`<p>` 是段落，`<script>` 里是 JavaScript 代码，`<style>` 里是样式；正文之外还有导航、页脚、分享按钮。解析 HTML 要做三件事：去掉标签、找到正文，同时留住段落之间的分界（去掉的是标签本身，不是段落结构）。[04_parse_html.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C2/04_parse_html.py) 对同一个页面比较了四种方法：

```python
def by_regex(html):
    text = re.sub(r"<[^>]+>", " ", html)  # 删掉所有标签
    return re.sub(r"\s+", " ", text).strip()


def by_soup(html):
    return BeautifulSoup(html, "html.parser").get_text(" ", strip=True)


def by_trafilatura(html):
    return trafilatura.extract(html) or ""


def article_paragraphs(html):
    """按 id 找到正文容器，逐个 <p> 取文本，空段落跳过。"""
    container = BeautifulSoup(html, "html.parser").select_one("#UCAP-CONTENT")
    if container is None:  # 选不到时 select_one 返回 None：多半是网站改版了，直接报错比悄悄返回空结果好
        raise ValueError("页面里找不到 #UCAP-CONTENT")
    paragraphs = [p.get_text().strip() for p in container.find_all("p")]
    return [p for p in paragraphs if p]
```

- **A 正则**：删掉所有形如 `<…>` 的标签。
- **B BeautifulSoup**：把 HTML 解析成树，再取出全部文字。`html.parser` 是 Python 自带的解析器。
- **C trafilatura**：专门从网页中抽取正文和元数据的库[^1]，它根据标签、类名、文字密度等经验规则判断哪里是正文。
- **D 按 id 选容器**：CSS 选择器是网页里“选中某些元素”的写法，`#` 表示按 id 选，`#UCAP-CONTENT` 就是选中 id 为 `UCAP-CONTENT` 的元素，只取它里面的段落。要找这样的 id，可以在浏览器里对正文点右键、选“检查”，在开发者工具里看正文外层的元素。

运行 `uv run python code/C2/04_parse_html.py`。第一次运行会下载页面，缓存到 `data/C2/cache/`，之后直接读缓存。输出节选：

```text
== 2. 四种取正文的方法 ==
[A 正则删标签] 6818 字符；含第一条：是，含第二十四条：是
    开头：中华人民共和国人力资源和社会保障部 中华人民共和国国家卫生健…
    结尾：…0000000000000000000000000000")
[B BeautifulSoup 整页取文本] 3150 字符；含第一条：是，含第二十四条：是
    开头：中华人民共和国人力资源和社会保障部 中华人民共和国国家卫生健…
    结尾：…施渐进式延迟法定退休年龄的决定》及有关法律规定，制定本规定。
[C trafilatura 自动找正文] 62 字符；含第一条：否，含第二十四条：否
    开头：首页⏎|⏎简⏎|⏎繁⏎|⏎EN⏎|⏎登录⏎个人中心⏎退出⏎|…
    结尾：…箱⏎|⏎无障碍⏎EN⏎https://www.gov.cn/
[D 按 id 选正文容器] 2364 字符；含第一条：是，含第二十四条：是
    开头：超龄劳动者基本权益保障暂行规定⏎（2025年10月24日经人…
    结尾：…律法规规定。⏎第二十四条　本规定自2026年7月1日起施行。
A 里的脚本代码：function goSearch(event) { var…
B 里的脚本代码：无
```

输出里的 `⏎` 代表换行。逐个看：

- **A 混进了代码。** `<script>` 标签里的 JavaScript 是夹在两个标签之间的文字，正则删不掉，结果的最后 30 个字符都是统计脚本的参数。6818 个字符里，正文（D 的 2364 个）只占三分之一左右。
- **B 没有代码，但带着整页的“外壳”。** BeautifulSoup 的文档写明，使用 lxml（另一个常用的解析器）或 html.parser 解析时，`<script>`、`<style>`、`<template>` 里的内容不算文字[^2]。可 B 仍比 D 多出 786 个字符：页面标题、导航栏（首页 | 简 | 繁 | EN…）、面包屑（“首页 > 国务院公报 > 2026年第16号”这样的位置导航）、字号按钮、“相关稿件”、两遍页脚（含 ICP 备案号），末尾还有一段供分享用的隐藏摘要，内容和第一条重复。B 的结尾看起来像正文，其实就是这段摘要。这些文字进了知识库，就会被当成知识检索出来。
- **C 完全失败**，只抽到了导航栏。
- **D 首尾俱全**：从标题开始，到第二十四条结束。

> 问：trafilatura 是专门做这件事的库，为什么在这里失败？

脚本的第 3 部分查出了原因：

```text
== 3. C 为什么失败：页面中途多了一个 </html> ==
</html> 出现在第 [210, 520] 行；第 210 行的下一行是：<!--end header-->
解析后 <body> 里只剩 46 个字符；正文容器的父元素：[document]
删掉第 210 行后再交给 trafilatura：2364 字符；含第一条：是，含第二十四条：是
```

解析器读 HTML 时，会按标签的嵌套关系建一棵树：每个标签是一个节点，标签里面包着的元素是它的子节点。正常的页面里，最外层是 `<html>`，下面是 `<head>` 和 `<body>`，正文挂在 `<body>` 下面。`</html>` 表示整个网页到此结束，本该只出现在最后一行。这个页面的页头是用模板拼进来的（第 211 行的注释 `<!--end header-->` 标出了页头的结尾），模板自带一个 `</html>`，第 210 行就提前“结束”了网页。解析器遇到它，认为 `<html>` 和 `<body>` 都已经结束；后面的正文没有地方挂，只好挂在整棵树的根上。`[document]` 是 BeautifulSoup 给树根起的名字，代表整个文档：

```text
正常的页面：
[document]
└── <html>
    ├── <head>
    └── <body>
        ├── 页头（导航栏）
        └── <div class="content">：正文

这个页面（html.parser 解析后）：
[document]
├── <html>
│   ├── <head>
│   └── <body>：只剩页头的导航栏（46 个字符）
└── <div class="content">：正文被挂到了树根上
```

trafilatura 底层用的是另一个解析器 lxml，它把正文挂在 `<html>` 下面，同样在 `<body>` 之外。trafilatura 在 `<body>` 里只找到导航栏这点文字，就把它当成了正文。输出的最后一行是对照实验：删掉这个多余的 `</html>`，trafilatura 抽到 2364 个字符，和 D 一样完整，可见问题出在页面上，不在 trafilatura 的抽取能力上。D 能成功，是因为 `select_one` 在整棵树里按 id 查找，不管元素挂在哪里。

**真实网页经常不规范。浏览器能容错地把它显示出来，不代表解析库得到的结构和你在浏览器里看到的一样。** 这不是说 trafilatura 不好用：来源很多、没法逐站写规则时，通用抽取器仍然是首选。但它是在“猜”正文，猜错了不会报错，必须检查结果。这里一眼就能看出 62 个字符不对。

**保留段落边界。** 取文字时，换行加在哪里也有讲究：

```text
== 4. 换行加在哪里：get_text('\n') 与逐段落 ==
get_text('\n', strip=True)：60 行，第 3–4 行：['第一条', '为了保障超过法定退休年龄的劳动者的合法权益，明确用人单位与劳动者的权利和义务，根据《全国人民代表大会常务委员会关于实施渐进式延迟法定退休年龄的决定》及有关法律规定，制定本规定。']
逐个 <p> 取文本：36 段，第 3 段：第一条　为了保障超过法定退休年龄的劳动者的合法权益，明确用人…
```

网页里的条号是加粗的：`<p><strong>第一条</strong>　为了……</p>`。`get_text("\n", strip=True)` 在每一小段文字之间都插入换行，于是“第一条”和它的内容被拆成了两行；`strip=True` 还会去掉每一小段首尾的空白，条号后面的全角空格也跟着没了。`article_paragraphs` 逐个 `<p>` 取文字，只去掉整段首尾的空白，一段就是原文的一段。下一节按“条”切分时，这个区别直接决定切得对不对。

**元数据。** 除了正文，网页还带着能回答“这部规定什么时候生效、出自哪里”的信息：

```text
== 5. 结构与元数据 ==
title: 超龄劳动者基本权益保障暂行规定
source: https://www.gov.cn/gongbao/2026/issue_12786/202606/content_7071610.html
published: 2026年5月10日
effective: 2026年7月1日
issue: 2026年第16号
first_published_time: 2026-06-10-16:00:00
条文：24 条，从「第一条」到「第二十四条」；另有 10 段接在前一条后面，是该条的后续各款
```

公布和施行日期取自标题下方括号里的题注（“……令第56号公布　自2026年7月1日起施行”），刊期和网页发布时间取自页面的 `<meta>` 标签。[第一章第一节](../chapter1/01_what_is_rag.md)演示过，模型拿到过期资料就会给出过期答案；有了施行日期，后面才能判断条文是否有效。最后一行是核对：24 条从头到尾都在；另外 10 段是某一条的后续各款（一条法条可以分成几段，每段叫一“款”）。

**优劣。** HTML 是很好的来源：文字是现成的，段落、加粗这些结构都在。代价是每个网站的结构不同，选择器要逐个网站确定，网站改版后可能失效。失效分两种情况：选不到元素时，`select_one` 返回 `None`，`article_paragraphs` 会直接抛出 `ValueError`，容易发现；选到了别的元素时，程序照常运行，只能靠“首尾条文都在、条数对得上”这类检查发现。所以用了选择器，也要保留这些检查。

### 2.2 PDF：先查有没有文字层

**原理。** PDF 不是“文字加格式”，而是一份绘图指令清单，规定每一页在什么位置画什么[^3]。文字通常用“显示文字”的指令 `Tj`、`TJ` 画出，指令里带着字体和字符编码，抽取工具顺着编码就能还原出文字，这部分叫**文字层**。但同样的字形也可以当作图形来画：用 `m`（移动画笔）、`l`（画直线）、`c`（画曲线）勾出每个字的轮廓，再用 `f` 填充。排版时把文字“转曲”（转成曲线轮廓），或者把纸质文件扫描成图片，得到的 PDF 看上去和普通 PDF 一样，却没有文字层：画线指令里只记着线条从哪里画到哪里，没有“这是哪个字”的信息，抽取工具无从还原，只能像人眼一样去“看”。

[04_parse_pdf.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C2/04_parse_pdf.py) 第一步先查文字层：

```python
def inspect_text_layer(path=PDF):
    """对每一页：直接抽文字，并统计页面内容里“写文字”和“画路径”的指令各有多少。"""
    reader = PdfReader(path)
    for no, page in enumerate(reader.pages, 1):
        text = page.extract_text()
        ops = Counter(op for _, op in page.get_contents().operations)
        fonts = page["/Resources"].get("/Font")
        print(f"第 {no} 页：extract_text() 得到 {len(text.strip())} 个字符；字体：{'有' if fonts else '无'}；"
              f"文字指令 Tj/TJ {ops[b'Tj'] + ops[b'TJ']} 个；路径指令 m/l/c {ops[b'm'] + ops[b'l'] + ops[b'c']} 个")
```

`page.get_contents().operations` 是这一页的全部绘图指令，`Counter` 统计每种指令出现的次数。运行 `uv run python code/C2/04_parse_pdf.py`，第 1 部分的输出：

```text
== 1. 先检查文字层 ==
第 1 页：extract_text() 得到 0 个字符；字体：无；文字指令 Tj/TJ 0 个；路径指令 m/l/c 54920 个
第 2 页：extract_text() 得到 0 个字符；字体：无；文字指令 Tj/TJ 0 个；路径指令 m/l/c 69033 个
第 3 页：extract_text() 得到 0 个字符；字体：无；文字指令 Tj/TJ 0 个；路径指令 m/l/c 52859 个
```

三页都没有字体，没有一条文字指令，却各有五六万条画线指令：每个字都是“画”出来的。在阅读器里放大，这些字依然清晰，比扫描件更容易让人误以为能直接抽取。pypdf 的文档也提到，扫描件这类 PDF 抽出的文字可能是空的，这时要借助 OCR[^4]。

这段检查是为了看清本例的原因，并不是通用的判断方法：空白页可能没有内容，`get_contents()` 会返回 `None`，代码就会报错；文字和字体也可能放在页面引用的子对象 Form XObject 里（可以理解为嵌在页面里、能重复使用的一段绘图内容），这时只看页面自己的资源，可能看不到字体。批量判断时，用下面问答里的办法就够了。

> 问：怎样快速判断手上的 PDF 有没有文字层？

在阅读器里试着选中、复制一段文字：选不中，或者粘贴出来是空的，就说明没有可用的文字层。批量处理时，对每一页调用 `extract_text()`，字数明显偏少的页面再交给 OCR。

**渲染 + OCR。** 没有文字层，就只能像人一样“看”：先把页面渲染成图片，再做 **OCR**（光学字符识别，Optical Character Recognition），从图片里认出文字。本节用 pypdfium2 渲染、RapidOCR 识别：

- `page.render(scale=2)`：`scale` 是每个 PDF 单位（1/72 英寸）对应的像素数[^5]，2 倍就是 144 DPI（每英寸 144 个像素），A4 页面得到 1191×1684 像素的图片。
- RapidOCR 把百度飞桨 PaddleOCR 的模型转成了 ONNX 格式（一种通用的模型文件格式，不依赖训练时用的框架），用 onnxruntime（运行 ONNX 模型的推理库）在 CPU 上运行[^6]，不需要 GPU；默认模型直接打包在 `rapidocr` 安装包里（约 27 MB），安装后无需另外下载。它分三步处理：**检测**找出每一行文字的位置；**方向分类**判断这一行是否倒置（转了 180 度），倒置的先转正；**识别**把这一行的图片转成文字，并给出这一行的置信度（0 到 1，越高表示模型越有把握）。

核心是这几行（完整函数见 [04_parse_pdf.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C2/04_parse_pdf.py) 的 `ocr_pdf`）：

```python
    engine = RapidOCR(params={"Global.log_level": "warning", "Global.use_cls": use_cls})
    for no, page in enumerate(pdfium.PdfDocument(path), 1):
        image = page.render(scale=scale).to_pil()
        result = engine(image)
```

`use_cls` 控制是否启用方向分类，RapidOCR 默认启用。`result` 里的 `boxes`、`txts`、`scores` 分别是每个文本框的坐标、文字和置信度。每个文本框（box）是一行文字，坐标是它在图片上四个角的像素位置：x 从左往右增大，y 从上往下增大。脚本把结果缓存成 JSON，后面的脚本直接读取。输出的第 2、3 部分（识别耗时每次略有不同）：

```text
== 2. 渲染成图片，再做 OCR（RapidOCR 默认参数）==
第 1 页：图片 1191×1684，识别 1.1 秒，56 个文本框，998 个字，最低置信度 0.927
第 2 页：图片 1191×1684，识别 1.1 秒，72 个文本框，1268 个字，最低置信度 0.973
第 3 页：图片 1191×1684，识别 0.9 秒，59 个文本框，985 个字，最低置信度 0.867
结果已缓存：data/C2/cache/ocr_gazette_2026_16_p31-33_x2_cls1.json

== 3. 按 OCR 返回的顺序直接拼接（第 1 页前 12 个文本框）==
x= 133– 330 y= 115  国务院公报2026·16
x= 970–1060 y= 114  部门文件
x= 326– 865 y= 293  超龄劳动者基本权益保障暂行规定
x= 136–1057 y= 392  卫生健康委委务会议、2026年4月20日经应急管理部部务会议、2026年4月20
x= 138–1059 y= 438  日经税务总局局务会议、2026年4月8日经国家医保局局务会议审议通过2026
x= 135–1057 y= 485  年5月10日人力资源社会保障部、国家卫生健康委、应急管理部、税务总局、
x= 136– 762 y= 530  国家医保局令第56号公布自2026年7月1日起施行）
x= 176– 575 y= 604  第一条 为了保障超过法定退休年龄的劳动
x= 657–1056 y= 603  用人单位应当保障超龄劳动者获得劳动报
x= 134– 576 y= 642  者的合法权益，明确用人单位与劳动者的权利和
x= 615–1058 y= 642  酬、休息休假、劳动安全卫生、工伤保障等基本
x= 135– 576 y= 682  义务，根据《全国人民代表大会常务委员会关于
```

每页约 1 秒，置信度都在 0.86 以上，看起来不错。可按返回顺序拼起来是这样的：“第一条 为了保障超过法定退休年龄的劳动”后面紧跟“用人单位应当保障超龄劳动者获得劳动报”。公报是双栏排版，左栏 x 在 134–576，右栏在 615–1058，按“从上到下”排序时两栏的行交替出现，句子全乱了。页眉“国务院公报2026·16”“部门文件”也混在里面。还有一处更隐蔽的问题：标题（y=293）后面直接跳到 y=392，原文里题注的第一行“（2025年10月24日经……”不见了。

**版面还原。** [04_pdf_layout.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C2/04_pdf_layout.py) 用文本框的坐标把行重新排好、接成段落，规则有四条：

1. **去掉页眉页脚**：整个框落在页面最上方 9% 范围内的是页眉，落在最下方 8.8% 范围内的是页码（代码里写成 `HEADER = 0.09`、`FOOTER = 0.912`，都从页面顶端量起）。这两个比例是对照这份公报的版式定的。
2. **分栏**：跨过页面中线的行是通栏（标题、题注），其余的按在中线左边还是右边分到两栏。通栏把页面切成上下几段，每段先读完左栏，再读右栏。
3. **接段落**：行首比本栏左边界多出一个字以上（汉字近似方形，代码里用正文行高的中位数代替一个字的宽度），说明是段落首行缩进，开启新的一段；否则接在上一段末尾。这样，从左栏底部转到右栏顶部、从上一页转到下一页的段落都能接上。
4. **截断**：字号明显大于正文（框高超过正文行高中位数的 1.2 倍）的通栏行是标题。第 3 页右栏在第二十四条之后，紧接着就是下一部规章《民用航空空中交通管制员执照管理规则》，所以遇到第二个标题就停止。

第 2 条规则的代码如下，`column_of` 根据左右边界判断一行属于左栏、右栏还是通栏：

```python
def reading_order(lines, width):
    """跨过页面中线的是通栏（标题、题注）。通栏把页面切成上下几段，每段先读左栏、再读右栏。"""
    mid = width / 2
    full = sorted((ln for ln in lines if column_of(ln, mid) == "full"), key=lambda ln: ln[1])
    ordered, top = [], -1
    for bar in full + [None]:
        bottom = bar[1] if bar else float("inf")
        band = [ln for ln in lines if column_of(ln, mid) != "full" and top <= ln[1] < bottom]
        for col in ("left", "right"):
            ordered += sorted((ln for ln in band if column_of(ln, mid) == col), key=lambda ln: ln[1])
        if bar:
            ordered.append(bar)
            top = bar[1]
    return ordered
```

`full + [None]` 在通栏列表末尾多放一个 `None`，作用是收尾：循环到它时，`bottom` 取正无穷，最后一个通栏以下的部分（或者整页都没有通栏时的全部内容）也会被当作一段处理。

**核对。** 还原出的正文和网页版（2.1 中 D 的结果）逐字对比。对比用 Python 自带的 `difflib.SequenceMatcher`：它先找出两段文字里最长的相同片段，再在片段两侧继续找，剩下对不上的部分标成 `delete`（网页有、OCR 没有）、`insert`（OCR 多出来的）或 `replace`（两边不同）。相似度 = 2 × 相同的字数 ÷ 两段的总字数，完全相同时为 1。代码里的 `autojunk=False` 关掉了一项自动优化：文本达到 200 个字符时，它默认把出现太频繁的字（比如“的”）当作无关内容忽略，中文长文本会因此对不准[^7]。`get_opcodes()` 返回的每一项是 `(标签, i1, i2, j1, j2)`，表示网页版第 i1 到 i2 个字和 OCR 版第 j1 到 j2 个字之间的关系，`compare` 把标签不是 `equal` 的项打印出来，“位置”是网页版里这处差异前面的 6 个字。运行 `uv run python code/C2/04_pdf_layout.py`，输出的第 1、2 部分：

```text
== 1. 版面还原（默认参数的 OCR 结果）==
得到 35 段（HTML 版 36 段）
  超龄劳动者基本权益保障暂行规定卫生健康委委务会议、2026年4月20日经…
  第一条 为了保障超过法定退休年龄的劳动者的合法权益，明确用人单位与劳动者…
  第二条 中华人民共和国境内的用人单位招用超过法定退休年龄的劳动者（以下简…
  符合规定已提前退休的劳动者，退休后被用人单位招用的，依照本规定执行。
  第二十四条 本规定自2026年7月1日起施行。

== 2. 与 HTML 版逐字对比 ==
相似度 0.9910；HTML 版 2303 字，OCR 版 2264 字，2 处不一致
  delete  网页「（2025年10月24日经人力资源社会保障部部务会议、2026年5月8日经国家」→ OCR「」  位置：…保障暂行规定
  replace 网页「）」→ OCR「)」  位置：…称超龄劳动者
```

分栏和截断都对了：段落从第一条排到第二十四条，没有混进下一部规章。相似度按公式算：两段文字相同的部分有 2263 个字（OCR 版 2264 个字里，只有那个括号和网页版不同），2 × 2263 ÷（2303 + 2264）≈ 0.9910。这个数看着很高，但差的那 39 个字正是题注第一行，整行丢了。丢的又恰好是题注开头那一行，它的首行缩进是判断“新段落开始”的依据；这一行没了，题注剩下的部分就接到了标题后面，所以只得到 35 段（第一段是“超龄劳动者基本权益保障暂行规定卫生健康委委务会议……”）。另一处是全角右括号“）”被认成了半角的“)”。

> 问：置信度都在 0.86 以上，为什么会整行丢失？

[04_debug_cls.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C2/04_debug_cls.py) 用自己写的 `spy` 函数替换了 `engine` 对象上的 `run_ocr_steps` 方法（这种做法叫 monkey patch）：`spy` 先调用原来的方法，再把检测、方向分类、识别三步的中间结果打印出来。替换只对这一个 `engine` 对象有效。运行 `uv run python code/C2/04_debug_cls.py`：

```text
检测：找到 57 个文本框
y=346 的文本框 → 方向分类：180 度（置信度 0.98）→ 识别：''
方向分类的翻转阈值 cls_thresh = 0.9
最终输出：56 个文本框（识别结果为空的框被丢弃）
```

检测找到了这一行。方向分类却以 0.98 的置信度认为它是倒置的，超过了阈值 0.9，于是把这行图片转了 180 度：本来是正的字，反而被转倒了。置信度只表示模型自己有多确定，并不保证判断正确。识别模型认不出倒着的字，结果是空字符串；RapidOCR 最后会丢掉识别结果为空的文本框。这两步在 RapidOCR 3.10.0 的源码里分别是 `if "180" in label and score > self.cls_thresh`（转 180 度）和只保留 `v.strip()` 非空的结果[^8]。这一行连一个低置信度的结果都没留下，所以看置信度发现不了。

公报里没有倒置的文字，关掉方向分类就行（`use_cls=False`，还省了一步计算）。输出的第 3 部分：

```text
== 3. 关闭方向分类（use_cls=False）后重新识别，再对比 ==
得到 36 段
相似度 0.9996；HTML 版 2303 字，OCR 版 2303 字，1 处不一致
  replace 网页「）」→ OCR「)」  位置：…称超龄劳动者
```

2303 个字只剩一个括号不同，段落数也对上了。如果要处理拍歪、倒放的扫描件，方向分类就不能关，那时要靠其他办法发现漏行。

> 问：实际项目里通常没有网页版可以对照，怎么核对？

几种办法组合使用：抽查几页原图；检查结构，例如条号是否从第一条连续到最后一条、段落数是否合理；找另一个来源互相印证。但结构检查有盲区：这次丢的是题注，条号检查就发现不了。所以能找到有文字层的版本时，优先用它，OCR 留给别无选择的文件。

**优劣。** OCR 能处理没有文字层的文件，本机（Apple M4 Pro）CPU 上每页约 1 秒。代价是：会认错字、漏行；版面规则（页眉位置、分栏、标题判断）和具体版式绑在一起，换一份刊物就要重新调；跨页合并段落后，每段在第几页的信息也丢了。

### 2.3 Word（DOCX）：按原顺序读，处理合并单元格

**原理。** DOCX 文件其实是一个压缩包，正文存放在包里的 XML 文件中，由段落（`<w:p>`）和表格（`<w:tbl>`）按顺序排列。python-docx 把它们读成 `Paragraph` 和 `Table` 对象。运行 `uv run python code/C2/04_parse_docx.py`（代码见 [04_parse_docx.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C2/04_parse_docx.py)），输出的第 1、2 部分：

```text
== 1. 只读 doc.paragraphs ==
48 段（非空 33 段）；6 张表格里的 10191 个字一个也没读到

== 2. 按文档顺序读段落和表格（iter_inner_content）==
附件1: / 男职工延迟法定退休年龄对 / [表格 62×16] / [表格 18×9] / 附件2: / 原法定退休年龄五十五周岁 / [表格 80×9] / 附件3: / 原法定退休年龄五十周岁的 / [表格 62×9] / [表格 6×9] / 附件4: / 提高最低缴费年限情况表 / [表格 16×2]
```

`doc.paragraphs` 只包含段落，表格要从 `doc.tables` 另外读；分开读，就不知道哪张表属于哪个附件。`iter_inner_content()` 按文档中的原始顺序依次给出段落和表格[^9]，表格前面最近的一段（如“男职工延迟法定退休年龄对照表”）就是它的标题。第 2 部分只列出了最后 14 项；可以看到附件 1 和附件 3 各有两张表，后一张是前一张的续表。

**合并单元格。** Word 表格底下有一张统一的布局网格，为了对齐，很多格子横跨了不止一列网格（`62×16` 里的 16 就是网格的列数）。python-docx 的 `row.cells` 按网格返回：一个格子横跨几列，就把它重复返回几次[^10]。读第一张表的第 3 行（第一行数据）：

```text
== 3. 合并单元格：直接读 row.cells 与按 _tc 去重 ==
row.cells：15 格 ['1965年1月', '60岁1个月', '60岁1个月', '2025年2月', '2025年2月', '1', '', '1966年5月', '1966年5月', '60岁5个月', '60岁5个月', '2026年10月', '2026年10月', '5', '5']
去重后：  9 格 ['1965年1月', '60岁1个月', '2025年2月', '1', '', '1966年5月', '60岁5个月', '2026年10月', '5']
第 1 行（说明行）去重后：['延迟法定退休年龄每4个月延迟1个月', '', '延迟法定退休年龄每4个月延迟1个月']
```

重复返回的格子，指向的是同一个底层 XML 元素 `<w:tc>`，python-docx 用 `_tc` 属性保存它。按它去重：

```python
def unique_cells(row):
    """合并单元格会按它横跨的格数在 row.cells 里重复出现，按底层的 XML 元素（_tc）去重。"""
    cells = []
    for cell in row.cells:
        if not cells or cell._tc is not cells[-1]._tc:
            cells.append(cell)
    return [cell.text.strip() for cell in cells]
```

`_tc` 以下划线开头，是 python-docx 的内部属性，升级版本后要复查它是否还在。另外，竖向合并的格子会在下面几行里重复出现（python-docx 把它交给最上面那一格），本例的表格没有这种情况，代码也没有处理。

**并排的子表。** 去重后的 9 格其实是两条记录：为了节省版面，表格把出生时间相邻的两段左右并排，中间用一个空列隔开。此外，三个对照表的第 1 行是一句说明（如“延迟法定退休年龄每4个月延迟1个月”，左右各一份），第 2 行是表头，续表开头又重复一遍说明和表头；附件 4 是普通的两列表格，只有表头。`table_to_records` 按这几条规则处理：

- 整行只有一句话：是说明行，记下来。判断方法是把空格子去掉后看还剩几种内容：上面输出的第 1 行去重后是 `['延迟法定退休年龄每4个月延迟1个月', '', '延迟法定退休年龄每4个月延迟1个月']`，去掉空格子只剩一种内容；
- 第一个有多列的行：是表头；之后和表头相同的行，是续表重复的表头，跳过；
- 其余的行：按表头里的空列切成左右两段，每段和表头配对，成为一条记录。

第三条规则的代码如下，`header` 是表头，`cells` 是当前这一行：

```python
        group = {}
        for name, value in zip(header + [""], cells + [""]):
            if name:
                group[name] = value
            elif any(group.values()):  # 遇到空列（或行尾）：前面攒下的就是一条记录
                records.append(group)
                group = {}
            else:
                group = {}
```

以第 3 行为例，表头是“出生时间、改革后法定退休年龄、改革后退休时间、延迟月数、（空）、出生时间、……”。`zip` 把表头和这一行逐列配对：列名不为空时，把“列名：值”放进 `group`；走到表头的空列时，`group` 里已经攒了左半边的 4 项（出生时间为 1965 年 1 月的那条），存成一条记录，清空后再攒右半边。两个列表末尾都补了一个空字符串，相当于在行尾多加一个空列，右半边的记录也能存下来。如果攒下的一半全是空格子，`any(group.values())` 为假，就不存。

**表格行转成句子。** 每条记录写成一句话，带上表名和说明。输出的第 4 部分：

```text
== 4. 表格转成句子 ==
段落 33 个，表格记录 423 条：
  男职工延迟法定退休年龄对照表 144 条
  原法定退休年龄五十五周岁的女职工延迟法定退休年龄对照表 144 条
  原法定退休年龄五十周岁的女职工延迟法定退休年龄对照表 120 条
  提高最低缴费年限情况表 15 条
首尾两条：
  男职工延迟法定退休年龄对照表（延迟法定退休年龄每4个月延迟1个月）：出生时间为1965年1月，改革后法定退休年龄为60岁1个月，改革后退休时间为2025年2月，延迟月数为1。
  提高最低缴费年限情况表：年份为2039年，当年最低缴费年限为20年。
```

记录数可以用常识核对：男职工表从 1965 年 1 月排到 1976 年 12 月，正好 144 个月；原 55 岁女职工表从 1970 年到 1981 年，也是 144 个月；原 50 岁女职工表从 1975 年到 1984 年，120 个月；最低缴费年限表从 2025 年到 2039 年，15 年。四个数都对得上，说明没有漏行，也没有把表头、说明误当成数据。

**优劣。** DOCX 保留了真正的表格，这是它最大的价值。同一份决定，中国人大网和中国政府网上的附件对照表都是图片（见 [data/README.md](https://github.com/hiyishui/rag-tutorial/blob/main/data/README.md)），要拿到数据只能 OCR。代价是 Word 里为排版服务的写法（合并单元格、并排子表、续表）要逐一识别，规则也和具体表格的样式有关。

## 三、对比与选型

| | HTML 网页 | PDF（无文字层） | DOCX |
|---|---|---|---|
| 本节的工具 | BeautifulSoup + CSS 选择器 | pypdfium2 渲染 + RapidOCR + 版面规则 | python-docx |
| 主要的坑 | 页面不规范；导航、页脚、隐藏文字混入 | 没有文字层；双栏顺序；页眉页脚；漏行、错字 | 表格不在 `paragraphs` 里；合并单元格重复；并排子表 |
| 本节的核对办法 | 首尾条文都在，共 24 条 | 与网页版逐字对比，相似度 0.9996 | 记录数与出生年月的范围对得上 |
| 本机耗时（本节样例） | 不到 1 秒 | 每页约 1 秒 | 不到 1 秒 |
| 规则能否复用 | 同一网站可以，改版后失效 | 同一刊物的版式可以 | 同样式的表格可以 |

选型建议：

1. **同一份内容有多种格式时，选文字最可靠、结构最清楚的那个。** 大致顺序是：结构良好的 HTML 或 DOCX，其次是有文字层的 PDF，最后才是需要 OCR 的 PDF 和图片。综合项目里的这部规定就用网页版；本节解析 PDF，是为了学会处理“只有 PDF”的情况。
2. **来源少而固定时，写针对性的规则**（选择器、版面参数），准确、可控。**来源多而杂时，先用通用工具**：网页用 trafilatura 这类正文抽取库；PDF、Word 可以考虑 Docling 这类把版面分析、阅读顺序、表格结构识别和 OCR 集成在一起的工具[^11]（本节没有实测）。再按抽查结果，给出错多的来源补规则。
3. **不管用哪种方法，都要核对**：首尾是否完整、数量是否合理，能对照时逐字对比。
4. **留意许可证。** 常用的 PDF 库 PyMuPDF 采用 AGPL 和商业许可双授权[^12]，用在闭源产品里之前要先确认许可条件。本节用到的 BeautifulSoup、trafilatura、pypdf、pypdfium2、RapidOCR、python-docx 都是 MIT、Apache-2.0、BSD 这类宽松许可证。

## 四、代码实践：把三份文件加载成统一的 Document

### 4.1 准备环境

本节新增了这些包，都已写进项目根目录的 `pyproject.toml`。拉取最新代码后，第一次执行 `uv run` 时，uv 会按 `uv.lock` 自动安装：

| 包 | 用途 | 版本 |
|---|---|---|
| beautifulsoup4 | 解析 HTML | 4.15.0 |
| trafilatura | 通用网页正文抽取（对照用） | 2.4.0 |
| pypdf | 读取 PDF 结构、抽取文字层 | 7.2.0 |
| pypdfium2 | 把 PDF 页面渲染成图片 | 5.15.2 |
| rapidocr、onnxruntime | OCR 与模型推理 | 3.10.0、1.32.0 |
| python-docx | 读取 DOCX | 1.2.0 |

`data/C2/` 里的 PDF 和 DOCX 随仓库提供；网页由 `04_parse_html.py` 在第一次运行时下载，需要能访问 `www.gov.cn`。下载失败时检查网络后重新运行即可；下载成功后就一直读缓存。

### 4.2 按顺序运行

在项目根目录依次运行：

```bash
uv run python code/C2/04_parse_html.py   # 网页：四种方法对比，取出元数据（首次运行会下载页面）
uv run python code/C2/04_parse_pdf.py    # PDF：检查文字层，OCR（本机约 5 秒）
uv run python code/C2/04_pdf_layout.py   # PDF：版面还原，与网页版对比（首次运行会再做一次 OCR）
uv run python code/C2/04_debug_cls.py    # PDF：查看 OCR 中间结果（可选）
uv run python code/C2/04_parse_docx.py   # DOCX：段落、表格、合并单元格
uv run python code/C2/04_loaders.py      # 统一包装成 Document
```

前面几个脚本的输出已经在第二部分逐一讲过，这里只看最后一步。

### 4.3 实现 BaseLoader

LangChain 的文档加载器都实现 `BaseLoader` 接口[^13]。自己写加载器时，只需要实现 `lazy_load()`：用 `yield` 逐个产出 `Document`。调用方可以用 `load()` 一次拿到完整的列表（它就是 `list(self.lazy_load())`），也可以直接遍历 `lazy_load()`，边读边处理，文件很多时不必一次全部放进内存。[04_loaders.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C2/04_loaders.py) 为三种格式各写了一个加载器，内部直接调用前面几个脚本里的函数。这些脚本的文件名以数字开头，不能写成 `import 04_parse_html`，所以用 `importlib.import_module("04_parse_html")` 按字符串导入；直接运行脚本时，Python 会把脚本所在的目录加入模块搜索路径，同目录下的文件都能找到。以网页为例：

```python
class GovHtmlLoader(BaseLoader):
    """中国政府网的法规页面：按 id 取正文容器，元数据取自题注和 <meta> 标签。"""

    def __init__(self, url=html_demo.URL, cache=html_demo.CACHE):
        self.url, self.cache = url, cache

    def lazy_load(self):
        html = html_demo.fetch_html(self.url, self.cache)
        paragraphs = html_demo.article_paragraphs(html)
        metadata = {**html_demo.page_metadata(html, paragraphs), "source": self.url, "format": "html"}
        yield Document(page_content="\n".join(paragraphs[2:]), metadata=metadata)
```

`paragraphs[0]` 是标题，`paragraphs[1]` 是题注，它们的信息已经进了元数据，所以正文从第 3 段开始。另外两个加载器：

- `OcrPdfLoader`：OCR 时关掉方向分类，再做版面还原；元数据多一个 `parser: "rapidocr"`，以后发现错字时，能知道这段文字是 OCR 来的。
- `DocxLawLoader`：决定的正文合成一个 `Document`；表格的每条记录单独成为一个 `Document`，用 `block` 字段区分是正文（`text`）还是表格记录（`table_row`）。

元数据字段的用途：

| 字段 | 含义 | 后面怎么用 |
|---|---|---|
| `title` | 法规名 | 回答时注明出处 |
| `source` | 网址或文件路径 | 追溯原文 |
| `published`、`effective` | 公布日期、施行日期 | 判断条文是否已经生效 |
| `format`、`parser` | 原始格式、解析方式 | 排查问题时定位到解析环节 |
| `block` | 正文还是表格记录 | 检索时按类型筛选 |

### 4.4 运行结果

运行 `uv run python code/C2/04_loaders.py`，前面的步骤都有缓存，整个脚本不到 1 秒。输出节选（元数据较长的一行截掉了末尾）：

```text
== GovHtmlLoader：1 个 Document，共 2167 字 ==
metadata：{'title': '超龄劳动者基本权益保障暂行规定', 'source': 'https://www.gov.cn/gongbao/2026/issue_12786/202606/content_7071610.html', 'published': '2026年5月10日', 'effective': '2026年7月1日', 'issue': '2026年第16号', …}
page_content 开头：第一条　为了保障超过法定退休年龄的劳动者的合法权益，明确用人单位与劳动者的权利和…

== OcrPdfLoader：1 个 Document，共 2165 字 ==
metadata：{'title': '超龄劳动者基本权益保障暂行规定', 'source': 'data/C2/gazette_2026_16_p31-33.pdf', 'published': '2026年5月10日', 'effective': '2026年7月1日', 'format': 'pdf', 'parser': 'rapidocr'}
page_content 开头：第一条 为了保障超过法定退休年龄的劳动者的合法权益，明确用人单位与劳动者的权利和…

== DocxLawLoader：424 个 Document，共 41574 字 ==
metadata：{'title': '全国人民代表大会常务委员会关于实施渐进式延迟法定退休年龄的决定', 'source': 'data/C2/retirement_age_decision.docx', 'effective': '2025年1月1日', 'format': 'docx', 'block': 'text'}
page_content 开头：为了深入贯彻落实党中央关于渐进式延迟法定退休年龄的决策部署，适应我国人口发展新形…
最后一个 Document：提高最低缴费年限情况表：年份为2039年，当年最低缴费年限为20年。

合计 426 个 Document；网页版与 PDF 版正文（去掉空白后）完全相同：否
```

几点说明：

- 合计 426 个 = 网页 1 个 + PDF 1 个 + DOCX 424 个（正文 1 个，表格记录 423 个）。`Document` 是内存里的对象，一个 `Document` 不对应一个文件，也不对应一页。
- 网页版和 PDF 版不完全相同，差别就是 2.2 中那个半角括号。两者的条号后面也不一样：网页版是全角空格“第一条　”，OCR 版是普通空格“第一条 ”。下一节按条切分时，正则要同时兼容这两种写法。
- PDF 的施行日期是从 OCR 出来的题注里取的，和网页版一致。OCR 文本里没有全角空格，所以 `note_dates` 不依赖空格定位，而是取“公布”二字前面的最后一个日期。
- DOCX 的 423 条记录每条都重复了表名和说明，总字数因此达到 41574。这是有意的取舍：用一些重复，换来每条记录被单独检索出来时也能看懂。

> 问：常见的做法是 PDF 每页一个 `Document`，这里为什么整部规定合成一个？

每页一个 `Document` 能保留页码，引用时可以写“见第几页”，但会把跨页的段落切成两半：本例中，第二十三条从第 2 页右栏末尾跨到第 3 页左栏开头。这里优先保证段落完整，代价是丢了页码。如果项目需要按页引用，可以在 `to_paragraphs` 接段落时，顺便记下每段所在的页。

## 练习

1. **观察**：PDF 渲染倍率对结果有什么影响？把 [04_pdf_layout.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C2/04_pdf_layout.py) 末尾 `== 3.` 那一步里的 `pdf_demo.load_ocr(use_cls=False)` 依次改成 `pdf_demo.load_ocr(scale=1, use_cls=False)`、`scale=1.5`、`scale=3`，各运行一次，记下段落数和相似度。也可以直接运行参考答案 [work_04_render_scale.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C2/work_04_render_scale.py)，它依次跑倍率 1、1.5、2、3，还打印了第 1 页标题、题注第一行的框高和正文行高。提示：如果某个倍率下段落数明显不对，对照 `to_paragraphs` 里判断标题的条件，看看这几个框高。

   <details>
   <summary>作者运行的结果（输出节选，做完再看）</summary>

   运行 `uv run python code/C2/work_04_render_scale.py`，第一次要对每个新倍率做 OCR，本机共约 9 秒：

   ```text
   == 倍率 1：图片 596×842，OCR 共识别 3297 个字 ==
   第 1 页正文行高中位数 13.0 像素；标题、题注第一行的框高：16、16
   版面还原得到 1 段
   相似度 0.0129；HTML 版 2303 字，OCR 版 15 字，1 处不一致

   == 倍率 1.5：图片 893×1263，OCR 共识别 3298 个字 ==
   第 1 页正文行高中位数 17.5 像素；标题、题注第一行的框高：25、19
   版面还原得到 36 段
   相似度 0.9991；HTML 版 2303 字，OCR 版 2303 字，2 处不一致

   == 倍率 2：图片 1191×1684，OCR 共识别 3290 个字 ==
   …
   相似度 0.9996；HTML 版 2303 字，OCR 版 2303 字，1 处不一致

   == 倍率 3：图片 1786×2526，OCR 共识别 3287 个字 ==
   …
   相似度 0.9991；HTML 版 2303 字，OCR 版 2303 字，2 处不一致
   ```

   倍率 1 时，OCR 识别出的字数（3297）和其他倍率差不多，问题出在版面规则上：图片太小，框高只有十几个像素，标题和题注第一行都是 16 像素，都超过了正文行高中位数 13 的 1.2 倍（15.6），题注第一行被当成“第二个标题”，于是还原刚开始就停止了，只剩标题这 15 个字。倍率 1.5 和 3 都能正确还原，各多出一处括号认错（位置在题注末尾的“起施行）”），倍率并不是越高越好。这说明版面规则里的阈值是在 2 倍下调出来的，换了输入条件就要重新核对。

   </details>

2. **解释**：`record_to_text` 给每条表格记录都加上了表名和说明，例如“男职工延迟法定退休年龄对照表（延迟法定退休年龄每4个月延迟1个月）：出生时间为1970年3月……”。如果只保留“出生时间为1970年3月，改革后法定退休年龄为……”，用户问“1970 年 3 月出生、原法定退休年龄 55 岁的女职工哪年退休”时，会出什么问题？提示：看 `04_parse_docx.py` 输出的最后一部分。

   <details>
   <summary>参考答案</summary>

   `04_parse_docx.py` 的最后一部分找到了两条出生时间为 1970 年 3 月的记录：

   ```text
   包含“出生时间为1970年3月”的记录 2 条：
     男职工延迟法定退休年龄对照表（延迟法定退休年龄每4个月延迟1个月）：出生时间为1970年3月，改革后法定退休年龄为61岁4个月，改革后退休时间为2031年7月，延迟月数为16。
     原法定退休年龄五十五周岁的女职工延迟法定退休年龄对照表（延迟法定退休年龄每4个月延迟1个月）：出生时间为1970年3月，改革后法定退休年龄为55岁1个月，改革后退休时间为2025年4月，延迟月数为1。
   ```

   去掉表名后，这两条的开头完全一样，只剩数字不同，没有任何文字说明哪条是男职工、哪条是女职工。检索时它们和问题的相似度差不多，模型可能拿到男职工那条，答出“2031 年 7 月”，而正确答案是“2025 年 4 月”。说明文字也有用：原 50 岁女职工的表是“每2个月延迟1个月”，和另外两张表的节奏不同，问“延迟的节奏”时就靠它。表格的一行离开了表头和表名就没有意义，所以要在解析阶段把这些上下文补进每一行。

   </details>

3. **修改**：`04_pdf_layout.py` 里页眉页脚的位置（`HEADER = 0.09`、`FOOTER = 0.912`）是看着这份公报的版式写死的，换一份刊物就不适用。请改成自动识别：在页面最上或最下 15% 的区域里，文字在至少两页都出现过，或者形如页码（只有数字和横线）的文本框，就是页眉页脚。删掉这些框之后，把 `HEADER`、`FOOTER` 分别设为 0 和 1（相当于关掉写死的规则），再和网页版对比，相似度应该和原来一样是 0.9996。

   做法：在 `code/C2/` 下新建一个脚本（参考答案是 `work_04_auto_header.py`），像 `04_loaders.py` 那样用 `import_module` 导入 `04_parse_pdf`、`04_pdf_layout`、`04_parse_html`，然后分四步：

   1. 用 `pdf_demo.load_ocr(use_cls=False)` 读出 OCR 结果。它是一个列表，每页一个字典，键有 `page`（页号）、`width` 和 `height`（图片尺寸）、`seconds`（识别耗时）、`boxes`（文本框列表）；每个文本框形如 `{"box": [[x, y], …四个角], "text": "部门文件", "score": 1.0}`。
   2. 写一个函数 `find_furniture(pages)`，返回要删掉的文本框，用 `(页号, 文字)` 表示。提示：先用 `collections.defaultdict(set)` 记下每段文字出现在哪几页。
   3. 生成一份新的页面列表，每页的 `boxes` 里去掉这些框。
   4. 设置 `layout_demo.HEADER, layout_demo.FOOTER = 0, 1`，把新的页面列表交给 `layout_demo.to_paragraphs`，再用 `layout_demo.compare` 和 `html_demo.article_paragraphs(html_demo.fetch_html())` 对比。

   <details>
   <summary>参考答案（做完再看）</summary>

   代码见 [work_04_auto_header.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C2/work_04_auto_header.py)：先统计每段文字出现在哪几页，再逐个文本框判断“是否在页面边缘”和“文字是否跨页重复，或者形如页码”，两个条件都满足的删掉。运行 `uv run python code/C2/work_04_auto_header.py`：

   ```text
   识别出 8 个页眉页脚：[(1, '-30'), (1, '国务院公报2026·16'), (1, '部门文件'), (2, '国务院公报2026·16'), (2, '部门文件'), (3, '-32'), (3, '国务院公报2026·16'), (3, '部门文件')]
   版面还原得到 36 段
   相似度 0.9996；HTML 版 2303 字，OCR 版 2303 字，1 处不一致
     replace 网页「）」→ OCR「)」  位置：…称超龄劳动者
   ```

   第 2 页没有找到页码，因为 OCR 本来就没认出这一页的页码，对结果没有影响。只看“跨页重复”不够：第 2、3 页的第一行正文都在 y=172 附近，位置重复但文字不同；所以既要文字重复（或者形如页码），又要在页面边缘，两个条件同时满足才算。

   </details>

## 小结与下一节

- 解析失败通常是静默的：网页里的一个多余 `</html>`、PDF 里转曲的文字、Word 里的合并单元格，都不会让程序报错，只会让结果变错、变少或者重复。
- HTML：用选择器找准正文容器，逐段落取文字，从题注和 `<meta>` 里取元数据。
- PDF：先查有没有文字层；没有就渲染后 OCR，再按坐标还原阅读顺序。OCR 可能整行漏掉，必须核对。
- DOCX：用 `iter_inner_content()` 按原顺序读；合并单元格按 `_tc` 去重；表格行带上表名和表头，转成能单独理解的句子。
- 每一步都要核对：首尾是否完整、数量是否合理，能对照时逐字对比。

现在我们有了 426 个 `Document`，但网页版和 PDF 版各自是一整篇 2000 多字的正文，直接拿去做嵌入，一个向量要代表 24 条规定。下一节《文本分块》讨论怎样把长文档切成适合检索的小块：按固定长度切会把一条法条拦腰截断，按条切又要面对长短悬殊的条文。

## 参考资料

[^1]: trafilatura 文档. https://trafilatura.readthedocs.io/en/latest/
[^2]: Beautiful Soup 4.15.0 文档：`get_text()`（使用 lxml 或 html.parser 时，`<script>`、`<style>`、`<template>` 的内容不算文字）. https://www.crummy.com/software/BeautifulSoup/bs4/doc/
[^3]: ISO 32000-1:2008 *Document management — Portable document format — Part 1: PDF 1.7*（8.5.2 Path Construction Operators；9.4.3 Text-Showing Operators），Adobe 提供的公开副本. https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
[^4]: pypdf 文档：Extract Text from a PDF（Scanned PDF files 一节）. https://pypdf.readthedocs.io/en/stable/user/extract-text.html
[^5]: pypdfium2 文档：`PdfPage.render()` 的 `scale` 参数. https://pypdfium2.readthedocs.io/en/stable/python_api.html
[^6]: RapidOCR README（Project Origin：把 PaddleOCR 的模型转换为 ONNX 格式）. https://github.com/RapidAI/RapidOCR
[^7]: Python 文档：`difflib.SequenceMatcher`（匹配算法、`ratio()` 的计算方法、自动垃圾启发式 autojunk）. https://docs.python.org/3/library/difflib.html#sequencematcher-objects
[^8]: RapidOCR 3.10.0 源码：方向分类见 `python/rapidocr/ch_ppocr_cls/main.py`，丢弃空结果见 `python/rapidocr/main.py` 的 `build_final_output`. https://github.com/RapidAI/RapidOCR/blob/v3.10.0/python/rapidocr/ch_ppocr_cls/main.py ，https://github.com/RapidAI/RapidOCR/blob/v3.10.0/python/rapidocr/main.py
[^9]: python-docx 文档：`Document.iter_inner_content()`. https://python-docx.readthedocs.io/en/latest/api/document.html
[^10]: python-docx 1.2.0 源码：`_Row.cells`（横向合并的 `<w:tc>` 会按横跨的网格列数重复生成同一个单元格）. https://github.com/python-openxml/python-docx/blob/v1.2.0/src/docx/table.py
[^11]: Docling README（支持 PDF、DOCX、HTML 等格式；PDF 的版面、阅读顺序、表格结构识别；OCR）. https://github.com/docling-project/docling
[^12]: PyMuPDF 文档：License and Copyright. https://pymupdf.readthedocs.io/en/latest/about.html
[^13]: LangChain 文档：Document loaders（`BaseLoader`、`load()`、`lazy_load()`）. https://docs.langchain.com/oss/python/integrations/document_loaders
