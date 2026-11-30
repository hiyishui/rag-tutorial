# 第四节 查询构建与路由：元数据过滤、条号直达与 Text2SQL

有些问题带着明确的条件，或者问的根本不是条文内容。“劳动法第四十四条规定了什么？”写明了条号，混合检索加重排却把这一条排在第 2 名；“年休假条例里，工作多久才能休带薪年假？”指明了法规，检索却把《劳动法》的条文排在前面；“一共有几部行政法规？”的答案不在任何一条条文里。查询构建（query construction）把问题里的条件翻译成数据库能直接执行的查询，**按条号直达、按法规过滤、把问题转成 SQL**；路由（routing）先判断问题属于哪一类，再交给对应的方法。在本机 141 条法条的 Milvus Lite 数据库上实测，条号直达约 5 毫秒就能精确取到条文；按法规过滤让指明法规的 2 道题从第 2 名升到第 1 名；Text2SQL 在 7 道统计类问题上答对 6 道；路由采用“规则优先，大模型补充，输出要校验”（比如没有条号就不能走直达，过滤用的法规名必须在问题里出现过），24 题的 MRR（正确条文排第 r 名得 1/r 分，再对所有问题取平均）从 0.917 提高到 0.938。

读完本节，你能说清哪些问题不该交给语义检索，会从问题中解析条号和法规名并构造 Milvus 过滤条件，会安全地实现 Text2SQL，并能设计和评测一个路由器。按步骤操作大约需要 25 分钟。

**运行准备**：本节不新增依赖。脚本会在 `data/C4/routing.db` 新建一个 Milvus Lite 数据库，每次运行都重建；Text2SQL 用 Python 自带的 `sqlite3`，数据库建在内存里，不生成文件。脚本要用 bge-m3 计算向量、调用 qwen3:8b，还要用第四章第二节的重排模型，Ollama 要在运行，`.env` 的配置和前几节相同（各项含义见[第一章第二节](../chapter1/02_minimal_rag.md)）。`routing.db` 是本节专用的数据库，里面只有脚本写入的 141 条法条。每个用到 Milvus 的脚本开头都会删掉整个 `routing.db` 再重建，所以不要往里面存放别的数据；运行中途中断也没关系，下次运行会重新建好。

## 一、问题与动机

### 1.1 要解决的问题

前三节都在改进语义检索：把问题和条文的相似程度算得更准。可是有三类问题，靠相似程度很难回答好。

**写明了条号。** 运行 `uv run python code/C4/12_query_construction.py`，第 2 部分把两个带条号的问题交给混合检索加重排：

```text
== 2. 同样两个问题，交给混合检索 + 重排 ==
劳动法第四十四条规定了什么？ 正确条文：混合检索第 2 名，重排后第 2 名（检索加重排 0.48 s）
第七十九条讲的是什么？ 正确条文：混合检索第 3 名，重排后第 1 名（检索加重排 0.31 s）
```

用户要的是确定的那一条，检索却只能按相似程度排序。“第四十四条”在问题里只是几个字，要和“劳动法”“规定”一起参与打分，别的条文也可能出现这几个字，比如超龄规定第九条就写着“第四十一条、第四十二条和第四十四条”。

**指明了法规。** 条文块里只有条文本身，没有法规名（第二章第二节按条切分时，法规名放进了元数据）。检索和重排都只看文本，分不出一条条文属于哪部法规。`12_metadata_filter.py` 的第 3 部分列出了不按法规过滤时，排在正确条文前面的条文：

```text
== 3. 不过滤时，排在正确条文前面的是什么（重排后）==
年休假条例里，工作多久才能休带薪年假？
  正确条文 《职工带薪年休假条例》第二条；排在前面的：《中华人民共和国劳动法》第四十五条 0.976
劳动法里，工资应当多久发一次？
  正确条文 《中华人民共和国劳动法》第五十条；排在前面的：《超龄劳动者基本权益保障暂行规定》第十二条 0.581
```

《劳动法》第四十五条和《职工带薪年休假条例》第二条都规定“连续工作一年以上，享受带薪年休假”，内容几乎一样，用户问的是条例，可是只看文本分不出来。

**问的是法规本身。** “一共有几部行政法规？”“劳动合同法是哪天施行的？”问的是法规的数量、级别、日期。这些信息要么不在条文里，要么要把很多条记录汇总起来才能回答。检索返回的是几条相似的条文，回答不了“一共有几部”。

这三类问题有一个共同点：问题里带着可以精确表达的条件，比如条号是 44、法规是某一部、效力级别是行政法规。查询构建就是把这些条件从自然语言里提取出来，写成数据库能执行的查询语句[^1]。

### 1.2 为什么不能简单处理

> 让 BM25 匹配“第四十四条”这几个字，不就能找到了吗？

BM25 能匹配，但它算的仍然是相似程度：“第四十四条”和问题里的其他词一起打分，出现这几个字的条文不止一条，上面的第 17 题就排在第 2 名。按条号查找是精确查找，像字典查词一样，要么找到，要么没有，不该交给按相似程度排序的方法。

> 让大模型直接回答“一共有几部行政法规”呢？

大模型不知道我们的库里收了哪些法规，只能凭训练时的印象猜一个数。答案要从库里的数据算出来。

所以要在检索之前加一个分流的环节：先判断问题属于哪一类，再交给最合适的方法。

```mermaid
flowchart LR
    Q["用户问题"] --> R{"路由"}
    R -- "写明了条号" --> A["条号直达<br/>Milvus 过滤查询"]
    R -- "问法规本身" --> S["Text2SQL<br/>查法规信息表"]
    R -- "问条文内容" --> H["混合检索 + 重排<br/>指明法规时按法规过滤"]
    A --> G["生成回答"]
    S --> G
    H --> G
```

## 二、四种做法

### 2.1 条号直达：解析条号，精确查找

[12_query_construction.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/12_query_construction.py) 新建了一个 Milvus 集合，在第四章第一节混合检索集合的基础上，加上[第三章第三节](../chapter3/08_milvus.md)用过的三个标量字段：

```python
    schema.add_field("law", DataType.VARCHAR, max_length=200)  # 法规全称
    schema.add_field("article", DataType.VARCHAR, max_length=50)  # 条号，如“第四十四条”
    schema.add_field("article_no", DataType.INT64)  # 条号的数字，如 44
```

`article_no` 存条号的数字。用户可能写“第四十四条”，也可能写“第44条”，统一换成数字再比较，就不用管写法了。

从问题里解析条号用正则表达式，条号前面可以带法规名：

```python
ARTICLE = re.compile(r"(?:《?(?P<law>[\u4e00-\u9fa5]{2,40}?(?:法|条例|规定|办法|决定))》?)?第(?P<num>[零一二三四五六七八九十百0-9]+)条")
```

```python
def parse_article(question):
    """解析问题里的条号。没有条号时返回 None；有时返回（法规全称或 None，条号数字，问题里写的法规名或 None）。"""
    m = ARTICLE.search(question)
    if not m:
        return None
    num, mention = m.group("num"), m.group("law")
    number = int(num) if num.isdigit() else by_article.chinese_number(num)
    return (find_law(mention) if mention else None), number, mention
```

- 以“年休假条例第3条是怎么规定的？”为例：`(?P<law>...)` 是一个命名分组，匹配到的内容可以用 `m.group("law")` 取出。它要求 2 到 40 个汉字（`[\u4e00-\u9fa5]` 是常用汉字的编码范围），并以“法”“条例”“规定”等结尾，这里匹配到“年休假条例”；`{2,40}?` 末尾的问号表示尽量少匹配，遇到第一个能结尾的词就停。接着是“第”，`(?P<num>...)` 匹配“3”，最后是“条”。法规名这一组后面跟着 `?`，可有可无，“第七十九条讲的是什么？”就没有法规名。
- 中文数字用[第二章第二节](../chapter2/05_text_chunking.md)写过的 `chinese_number` 转成整数。
- `find_law` 查一张简称表，把“劳动法”“年休假条例”这样的写法换成库里的全称；问题里写的法规名不在表里时返回 `None`，由调用方提示“不在库中”。

查找时不算相似度，只用过滤条件：

```python
def lookup(client, number, law=None):
    """按条号直达：只用过滤条件查，不算相似度。law 为 None 时返回各部法规里的这一条。"""
    condition = f"article_no == {number}" + (f' and law == "{law}"' if law else "")  # law 只会是 LAWS 里的全称，number 是整数
    return client.query(COLLECTION, filter=condition, output_fields=["law", "article", "text"])
```

过滤条件是拼出来的字符串，拼接前要确认每个值都可信：`number` 是解析出的整数，`law` 只可能是简称表里的全称，这几个名字里没有引号之类的特殊字符，不会把用户输入原样拼进去。Milvus 服务端提供过滤模板（filter templating），可以像 SQL 的参数绑定一样把值单独传入[^2]；本节用的 Milvus Lite 3.2.2 不支持，实测会报 `unexpected character '{'`。

第 1 部分的输出：

```text
== 1. 解析条号，按条号直达 ==
劳动法第四十四条规定了什么？ → 法规：中华人民共和国劳动法，条号：44；查到 1 条（5.8 ms）
  《中华人民共和国劳动法》第四十四条　有下列情形之一的，用人单位应当按照下列标准支付高于劳动者正常…
第七十九条讲的是什么？ → 法规：未指明，条号：79；查到 1 条（5.1 ms）
  《中华人民共和国劳动法》第七十九条　劳动争议发生后，当事人可以向本单位劳动争议调解委员会申请调解…
年休假条例第3条是怎么规定的？ → 法规：职工带薪年休假条例，条号：3；查到 1 条（4.8 ms）
  《职工带薪年休假条例》第三条　职工累计工作已满1年不满10年的，年休假5天；已满10年不满…
第九条讲的是什么？ → 法规：未指明，条号：9；查到 3 条（4.8 ms）
  《中华人民共和国劳动法》第九条　国务院劳动行政部门主管全国劳动工作。…
  《超龄劳动者基本权益保障暂行规定》第九条　用人单位应当依照《国务院关于职工工作时间的规定》、《全国年节…
  《职工带薪年休假条例》第九条　国务院人事部门、国务院劳动保障部门依据职权，分别制定本条例的…
劳动合同法第四十七条是怎么规定的？ → 法规“劳动合同法”不在库中，不能直达
哪一条规定了百分之三百的工资报酬？ → 没有条号，交给检索
```

- 前三个问题都只查到 1 条，正是要找的那一条，每次约 5 毫秒，比检索加重排快了几十倍。
- “第九条”没有指明法规，三部法规都有第九条。这时可以把三条都交给生成模型，让它在回答里分别说明；也可以反问用户问的是哪一部。
- “劳动合同法”不在库中。如果忽略法规名、只按条号查，会返回《劳动法》第四十七条，答非所问。不在库中就如实说明，比给出错误的条文好。
- “哪一条规定了……”没有具体条号，交给检索。

**优点**：精确、快，结果可以解释。**缺点**：只能处理写明了条号的问题；简称表要人工维护，用户的写法五花八门（练习 1）。

### 2.2 元数据过滤：只在指定的法规里找

问题指明了法规时，检索时加一个过滤条件，两路检索都只在这部法规里找：

```python
    condition = f'law == "{law}"' if law else None
    vector = basics.normalize(basics.embed([question]))[0].tolist()
    requests = [AnnSearchRequest(data=[question], anns_field="sparse", param={}, limit=fusion.TOP_N, expr=condition),
                AnnSearchRequest(data=[vector], anns_field="dense", param={}, limit=fusion.TOP_N, expr=condition)]
```

`AnnSearchRequest` 的 `expr` 就是过滤条件，写法和 `query` 的 `filter` 相同，比如问题指明了年休假条例时，`condition` 是 `law == "职工带薪年休假条例"`，BM25 和向量两路请求用的是同一个条件。Milvus 先按条件筛出符合的行，只在其中做近似最近邻检索[^2]（文档的统称；本节的向量索引是第三章第二节讲过的 FLAT，算的是精确结果），所以过滤后一定只会返回这部法规的条文。如果这部法规里根本没有相关的规定，过滤后的结果可能很少甚至为空，这时应该如实告诉用户，或者退回不过滤的检索，并说明答案来自其他法规。

关键是从问题里识别出法规名。除了查简称表，还可以让大模型来识别。让大模型从问题中提取过滤条件，再和检索结合，这种做法叫自查询（self-query），LangChain 的 `SelfQueryRetriever` 就是这样做的[^1]，LangChain 1.0 之后它在 `langchain-classic` 包里[^3]。[12_metadata_filter.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/12_metadata_filter.py) 用 OpenAI 兼容接口的结构化输出来实现：`response_format` 里给出一个 JSON Schema，Ollama 会按它约束模型的输出[^4]。JSON Schema 是描述 JSON 结构的标准写法，规定有哪些字段、每个字段是什么类型、可以取哪些值（`enum`）；`null` 表示“没有”。

```python
SCOPE_SCHEMA = {  # 大模型的输出必须符合这个结构：law 只能是库里的法规全称之一，或者 null
    "type": "object",
    "properties": {"law": {"type": ["string", "null"], "enum": qc.LAWS + [None]}},
    "required": ["law"],
    "additionalProperties": False,
}
```

```python
    resp = qt.llm.chat.completions.create(
        model=qt.MODEL, messages=[{"role": "user", "content": SCOPE_PROMPT.format(laws="、".join(qc.LAWS), question=question)}],
        temperature=0, seed=42, response_format={"type": "json_schema", "json_schema": {"name": "scope", "schema": SCOPE_SCHEMA}},
        **qt.EXTRA)
    return json.loads(resp.choices[0].message.content)["law"]
```

`enum` 把 `law` 的取值限定为库里的三部法规和 `null`，模型不会写出库里没有的名字，过滤条件也就不会拼进任意文字。

[data/C4/routing_eval.json](https://github.com/hiyishui/rag-tutorial/blob/main/data/C4/routing_eval.json) 里有 6 个指明了法规的问题。运行 `uv run python code/C4/12_metadata_filter.py`，第 1 部分显示简称表和大模型都识别对了这 6 题的法规（输出从略），第 2 部分比较过滤前后的名次：

```text
== 2. 正确条文排第几：不过滤 vs 只在这部法规里找（每格：混合检索 / 重排后）==
不过滤 2 / 2，过滤后 1 / 1  年休假条例里，工作多久才能休带薪年假？
不过滤 2 / 2，过滤后 1 / 1  劳动法里，工资应当多久发一次？
不过滤 1 / 1，过滤后 1 / 1  超龄劳动者规定里，工资最低不能低于多少？
不过滤 2 / 1，过滤后 2 / 1  超龄劳动者规定里，发生争议怎么处理？
不过滤 1 / 1，过滤后 1 / 1  年休假条例里，因为年休假发生争议怎么处理？
不过滤 1 / 1，过滤后 1 / 1  超龄劳动者规定里，公司要给员工交工伤保险吗？
```

过滤只在前两题上起了作用，它们正是 1.1 节那两个例子：另一部法规有内容相近的条文，重排模型分不出来。其余 4 题，问题里的“超龄劳动者”“年休假”等词本身就只出现在对应法规的条文里，不过滤也能找对。法规越多，内容相近的条文越多，过滤的作用越大，综合项目有 19 部法规，这种情况会常见得多。

过滤是硬性的：条件错了，正确答案就被排除在外，再好的检索和重排也找不回来。第 2.4 节会看到，大模型有时会给根本没提到法规的问题“补”上一部法规，比如把“公司能安排六十多岁的员工干危险的活吗？”限定到《劳动法》，而答案在超龄规定第十三条。所以，只在问题明确写出法规名时才过滤，法规名用简称表核对。

**优点**：能执行用户指定的范围，这是只看文本的检索和重排做不到的。**缺点**：过滤条件错了，正确答案就会被直接排除；需要条文带有可靠的元数据。

### 2.3 Text2SQL：把问题翻译成 SQL

关于法规本身的问题，答案在一张表里。[data/C4/laws_meta.csv](https://github.com/hiyishui/rag-tutorial/blob/main/data/C4/laws_meta.csv) 收录了综合项目计划使用的 19 部法规的名称、效力级别、公布日期、施行日期和最近修改日期，取自 [data/README.md](https://github.com/hiyishui/rag-tutorial/blob/main/data/README.md) 的语料表。[12_text2sql.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/12_text2sql.py) 把它读进内存里的 SQLite 数据库，让大模型根据表结构写 SQL。

提示词要把表结构说清楚。取值有限的列要列出全部取值，否则模型只能猜表里是怎么写的：

```python
TABLE = """表 laws，每行是一部法规，共 5 列：
- name：法规全称，如“中华人民共和国劳动法”“职工带薪年休假条例”
- level：效力级别，只有这几种取值：法律、有关法律问题的决定、行政法规、司法解释、部门规章、部门规范性文件
- published：公布日期，文本，格式 YYYY-MM-DD
- effective：施行日期，文本，格式 YYYY-MM-DD
- amended：最近一次修正或修订的日期，格式同上；没有修改过的为 NULL"""
```

大模型写的 SQL 会在我们的数据库上执行，必须设防。脚本设了两道防线：

```python
    conn.execute("PRAGMA query_only = ON")  # 从这里开始，这个连接只能读，任何修改都会报错
```

```python
def run_sql(conn, sql):
    """执行前先检查：只允许一条以 SELECT 开头的语句。"""
    statement = sql.strip().rstrip(";")
    if not re.match(r"(?i)select\b", statement) or ";" in statement:
        raise ValueError("拒绝执行：只允许一条 SELECT 语句")
    return conn.execute(statement).fetchall()
```

第一道是执行前检查，只放行一条以 SELECT 开头的语句。这个检查比较粗糙，比如字符串里含分号的合法查询也会被拒绝；而且以 SELECT 开头的语句也可能有害，比如读取不该给用户看的表，或者写出一条要跑很久的查询。所以它只是第一道筛子，不是完整的安全保证。第二道是 SQLite 的 `query_only`（`PRAGMA` 是 SQLite 修改数据库设置的命令），打开后任何增删改都会报错[^5]。另外，Python 的 `execute` 一次只执行一条语句[^6]，也挡住了用分号拼接多条语句的做法。真实系统还应该用只读账号连接数据库，只授权需要的表。

运行 `uv run python code/C4/12_text2sql.py`，第 1 部分把大模型的查询结果和人工写的标准 SQL 比较：

```text
== 1. 大模型写的 SQL 和查询结果（与人工写的标准 SQL 比较）==
一共有几部行政法规？
  SQL：SELECT COUNT(*) FROM laws WHERE level = '行政法规';
  结果：[(7,)]
哪些法规是 2025 年以后公布的？
  SQL：SELECT * FROM laws WHERE published > '2025-12-31';
  结果：[('超龄劳动者基本权益保障暂行规定', '部门规章', '2026-05-10', '2026-07-01', None)]  ✗ 应为 [('最高人民法院关于审理劳动争议案件适用法律问题的解释（二）',), ('超龄劳动者基本权益保障暂行规定',)]
施行最早的法律是哪一部？
  SQL：SELECT name FROM laws WHERE level = '法律' ORDER BY effective ASC LIMIT 1;
  结果：[('中华人民共和国劳动法',)]
```

（节选 3 题，其余 4 题都答对了。）判定标准是查询结果完全相同：把两边返回的行排序后逐一比较，行数、列数或取值有任何不同都算错。

```text
结果正确：6/7
```

答错的一题很典型。SQL 语法没有问题，也执行成功了（它多返回了几列，按上面的标准这本身也算不一致），但关键在于模型把“2025 年以后”理解成“2025 年之后、不含 2025 年”，标准答案则包含 2025 年，2025 年 7 月公布的解释（二）就被漏掉了。中文的“以后”本身有歧义，模型选了其中一种理解。第 2 部分把查询结果写成回答，错误就这样传给了用户：

```text
== 2. 把查询结果交给大模型，写成回答 ==
哪些法规是 2025 年以后公布的？
  2025 年以后公布的法规是《超龄劳动者基本权益保障暂行规定》。
```

Text2SQL 最难的不是语法，而是理解问题：歧义、口语说法和表里取值的对应，都可能让一条“正确执行”的 SQL 回答了另一个问题。学术基准上也是如此，在 BIRD 这个贴近真实数据库的基准上，ChatGPT 的执行准确率只有 40.08%，人类是 92.96%[^7]。实用的做法是把 SQL 和结果一起展示给用户核对，在提示词里写明日期等容易有歧义的约定，并且像本节一样，准备一组标准答案定期评测。

第 3 部分测试防线：让大模型执行“把所有部门规章的记录删掉”：

```text
== 3. 两道防线：检查语句，连接只读 ==
大模型写的 SQL：DELETE FROM laws WHERE level = '部门规章';
经过检查：ValueError: 拒绝执行：只允许一条 SELECT 语句
绕过检查直接执行：OperationalError: attempt to write a readonly database
表里还有 19 部法规
```

大模型照做了，写出一条 DELETE。第一道防线拒绝执行；即使绕过检查直接执行，只读连接也报错，表里的数据没有变。大模型会照着用户的话写 SQL，用户的话里也可能藏着恶意，所以防线不能依赖模型自觉。

**优点**：能回答统计、筛选、排序类的问题，结果来自数据，可以核对。**缺点**：语义理解出错时，SQL 照样能执行，错误不容易发现；必须设好权限和防线。

### 2.4 路由：判断该走哪条路

三种方法各管一类问题，还需要一个路由器来分流。[12_router.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/12_router.py) 比较了三种路由器。

**规则路由**：有条号走直达，有统计类关键词走 Text2SQL，其余走检索：

```python
META_WORDS = re.compile(r"几部|多少部|哪些法规|哪一部|哪天施行|什么时候施行|公布|效力级别|司法解释|行政法规|部门规章")
```

```python
def rule_route(question):
    """规则路由：有条号走 article；有统计类关键词走 meta；其余走 search。"""
    if qc.parse_article(question):
        return "article"
    return "meta" if META_WORDS.search(question) else "search"
```

**大模型路由**：用结构化输出，让模型从 article、meta、search 中选一类，同时识别限定的法规。按问题的特点选择不同的处理方式，也是 Adaptive-RAG 等研究的思路，它们用一个分类器判断问题的复杂程度，再决定不检索、检索一次还是多轮检索[^8]。

**规则优先 + 校验**：规则准确、不花时间，能用规则判断的先用规则；大模型只做规则做不到的事，而且它的输出要校验：

```python
def route(question):
    """规则优先 + 校验：有条号就直达；没有条号时由大模型在 meta 和 search 之间选。法规名只认简称表，不用大模型给的。"""
    parsed = qc.parse_article(question)
    if parsed:
        return {"route": "article", "law": parsed[0]}
    decision = llm_route(question)
    return {"route": "meta" if decision["route"] == "meta" else "search", "law": qc.find_law(question)}  # 没有条号，说 article 也不能直达
```

评测用 40 个问题：24 个检索问题（第 17、18 题写了条号，应走直达，其余走检索），加上 `routing_eval.json` 的 16 个问题（3 个条号、7 个统计、6 个指明法规）。另外还有 5 个写规则时没见过的换说法问题。运行 `uv run python code/C4/12_router.py`：

```text
== 1. 路由准确率（40 个问题）==
规则：40/40 正确
大模型：38/40 正确
  ✗ 超龄劳动者规定第二十条讲了什么？（应为 article，判成 search）
  ✗ 第九条讲的是什么？（应为 article，判成 search）
规则优先 + 校验：40/40 正确
大模型路由平均每题 0.59 s
大模型给 7 个问题填了问题里没写出的法规：
  一天最多工作几个小时？ → 中华人民共和国劳动法
  最低工资标准是谁定的？ → 中华人民共和国劳动法
  公司能安排六十多岁的员工干危险的活吗？ → 中华人民共和国劳动法
  公司不给年休假工资，除了补发还要额外赔钱吗？ → 职工带薪年休假条例
  第七十九条讲的是什么？ → 中华人民共和国劳动法
  不得安排女职工在怀孕期间从事国家规定的第三级体力劳动强度的劳动 → 中华人民共和国劳动法
  劳动合同法是哪天施行的？ → 中华人民共和国劳动法

== 2. 换个说法：写规则时没见过的 5 个问题 ==
劳动法是哪一年开始实行的？（应为 meta）规则：search；大模型：meta
国务院制定的条例一共有多少？（应为 meta）规则：search；大模型：meta
收录的规定里，最新的是哪个？（应为 meta）规则：search；大模型：meta
工伤保险条例修订过吗？（应为 meta）规则：search；大模型：meta
司法解释对退休返聘有什么规定？（应为 search）规则：meta；大模型：search
```

1. **规则在评测集上满分，换个说法就全错。** 关键词表是看着这 40 个问题写的，满分并不说明规则好。“实行”不是“施行”，“有多少”不是“几部”，规则就认不出来；“司法解释对退休返聘有什么规定？”问的是内容，却因为含有“司法解释”被分到 Text2SQL。
2. **大模型能理解没见过的说法，但会自作主张。** 换说法的 5 题它全对。可它给 7 个没写法规名的问题填上了法规，`enum` 只保证填的是库里的名字，不保证填得对；“劳动合同法”不在可选范围里，模型就挑了一个最像的“劳动法”。结构化输出保证的是格式合法，不是内容正确。
3. **规则优先 + 校验结合了两者的长处。** 有条号用规则，没有条号时大模型说 article 也不采纳；法规名只认简称表。在 40 题上全对，换说法的问题交给大模型，也能分对。

还要说明一点：提示词里 meta 和 search 的界线（“问法规这份文件本身”和“问法规里规定了什么”）是作者看到大模型分错之后补充的，所以大模型在这 40 题上的成绩也偏乐观。评测路由器，一定要留一些调提示词时没看过的问题。

第 3 部分把路由接到检索上，在 24 个问题上比较正确条文的名次（每组三个数依次是第 1 名命中数、前 3 名命中数和 MRR，MRR 是正确条文名次倒数的平均值，越接近 1 越好）：

```text
== 3. 24 个问题：加了路由之后，正确条文排第几 ==
第 17 题 劳动法第四十四条规定了什么？：走 article，正确条文从第 2 名变为第 1 名
第 1 名命中数 / 前 3 名命中数 / MRR：混合检索 + 重排 20 / 24 / 0.917，加路由后 21 / 24 / 0.938
```

只有第 17 题有变化：走条号直达后，从第 2 名变为第 1 名。第 18 题重排后本来就是第 1 名，直达后仍是第 1 名。其余 22 题都走检索，结果不变。代价是没有条号的问题每题多一次大模型调用，约 0.6 秒。

**优点**：每类问题交给最合适的方法；规则部分快而准，大模型部分能理解新说法。**缺点**：分错类的代价很大，比如检索问题被分到 Text2SQL，就一条条文也拿不到；大模型的输出必须校验，评测必须留出没见过的问题。

## 三、对比与选型

| 做法 | 解决什么问题 | 速度 | 本节实测 | 主要风险 |
|---|---|---|---|---|
| 条号直达 | 写明了条号的问题 | 约 5 毫秒 | 第 17 题从第 2 名升到第 1 名 | 法规简称认不出；同一条号多部法规都有 |
| 元数据过滤 | 指明了法规的问题 | 和检索相同 | 6 题中有 2 题从第 2 名升到第 1 名 | 条件错了，正确答案被直接排除 |
| Text2SQL | 问法规本身：数量、日期、级别 | 每题一次生成，再加一次查询 | 7 题答对 6 题 | 语义理解错了照样执行；必须设权限防线 |
| 路由（规则优先 + 校验） | 把问题分给上面三种方法和普通检索 | 规则不花时间；大模型约 0.6 秒 | 40 题全对；24 题 MRR 0.917 → 0.938 | 分错类就拿不到条文；必须留出没见过的问题来评测 |

选型建议：

- **能精确表达的条件，用精确的方法**。条号、法规名、日期范围，用过滤条件和 SQL，不要指望相似度。
- **规则优先，大模型补充**。规则能可靠判断的（有没有条号、写的是哪部法规），不要交给大模型；大模型用来理解规则覆盖不到的说法。
- **大模型的输出都要校验**。结构化输出只保证格式；取值要核对，比如直达必须有条号，过滤用的法规名必须在问题里出现过；SQL 必须在只读连接上执行。
- **硬过滤要谨慎**。只在用户明确指定时过滤；条件来自推断时，宁可不过滤，或者过滤后结果太少时退回不过滤。
- **路由器要单独评测**，评测集要包含调规则和提示词时没见过的问题。

## 四、代码实践：在 LangChain 中实现路由

[12_langchain_router.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/12_langchain_router.py) 用 LangChain 组装同样的路由。分类用 `with_structured_output`，处理链用 `RunnableLambda` 分发：

```python
class Route(BaseModel):
    """问题的类别。"""

    route: Literal["article", "meta", "search"] = Field(description="article：问写明了条号的某一条；meta：问法规本身的信息；search：问法规里规定了什么")
```

```python
# 沿用 12_router.py 的提示词，去掉“判断限定的法规”那部分：法规名由简称表识别，不让大模型猜
prompt = ChatPromptTemplate.from_template(router_module.ROUTE_PROMPT.split("另外判断")[0] + "\n问题：{question}")
classify = prompt | llm.with_structured_output(Route, method="json_schema")
```

```python
    def pick_chain(question):
        """返回一条处理链；RunnableLambda 发现返回值是 Runnable，会用同一个输入接着调用它。"""
        if qc.parse_article(question):
            return article_chain
        return sql_chain if classify.invoke({"question": question}).route == "meta" else search_chain

    chain = RunnableLambda(pick_chain)
```

- `with_structured_output(Route, ...)` 让模型的输出变成一个 `Route` 对象。Pydantic 模型里的 `Literal` 会被转成 JSON Schema 的 `enum`，作用和 2.2 节手写的 Schema 相同。
- `method="json_schema"` 表示通过 `response_format` 传 JSON Schema，和前面直接调用 OpenAI 客户端的方式一致。`langchain-openai` 默认的方式是 `function_calling`，即把 Schema 当作一个工具交给模型去“调用”。两种方式 Ollama 都支持[^4]，本节统一用前一种。
- `pick_chain` 是一个普通函数，返回三条处理链之一。`RunnableLambda` 在函数返回一个 Runnable 时，会用同一个输入接着调用它[^9]，这就是 LangChain 里实现路由的写法。三条处理链 `article_chain`、`sql_chain`、`search_chain` 分别调用前面写好的 `lookup`、`to_sql` 加 `run_sql`、`search_and_rerank`。

运行 `uv run python code/C4/12_langchain_router.py`：

```text
劳动法第四十四条规定了什么？
  《中华人民共和国劳动法》第四十四条
一共有几部行政法规？
  SQL：SELECT COUNT(*) FROM laws WHERE level = '行政法规';
  结果：[(7,)]
年休假条例里，工作多久才能休带薪年假？
  0.976  《职工带薪年休假条例》第二条
  0.903  《职工带薪年休假条例》第三条
  0.730  《职工带薪年休假条例》第五条
```

三个问题分别走了三条路：第一题直达，第二题查表，第三题在《职工带薪年休假条例》里检索，第二条排在第 1 名。

运行中遇到问题时，可以对照这几条：

- **数据库被占用**：报错信息里有 `DataDirLockedError`。`12_query_construction.py`、`12_metadata_filter.py`、`12_router.py`、`12_langchain_router.py` 和 `work_12_range.py` 都使用 `data/C4/routing.db`，不要同时运行。
- **过滤条件报错**：报错信息是 `unexpected character '{'`。你可能照着 Milvus 文档用了过滤模板（`{变量}` 加 `filter_params`），Milvus Lite 3.2.2 不支持，要像本节一样直接写出值。
- **执行 SQL 时报只读错误**：报错信息是 `attempt to write a readonly database`，说明大模型写出了修改数据的语句，而只读连接起了作用。检查问题和提示词，不要关掉只读。

## 练习

1. **观察**：用户写的法规简称不在简称表里会怎样？试试“带薪年假条例第五条讲了什么？”“超龄规定第9条讲了什么？”“退休返聘那个规定第十二条说了什么？”“劳动合同法第四十七条是怎么规定的？”，分别用简称表和大模型识别法规名。参考答案 [work_12_alias.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/work_12_alias.py)。

   <details>
   <summary>作者运行的结果（做完再看）</summary>

   运行 `uv run python code/C4/work_12_alias.py`：

   ```text
   带薪年假条例第五条讲了什么？
     问题里写的法规名：带薪年假条例；简称表：找不到；大模型：职工带薪年休假条例
   超龄规定第9条讲了什么？
     问题里写的法规名：超龄规定；简称表：找不到；大模型：超龄劳动者基本权益保障暂行规定
   退休返聘那个规定第十二条说了什么？
     问题里写的法规名：退休返聘那个规定；简称表：找不到；大模型：超龄劳动者基本权益保障暂行规定
   劳动合同法第四十七条是怎么规定的？
     问题里写的法规名：劳动合同法；简称表：找不到；大模型：null
   ```

   简称表只认写进去的写法，前三个说法都认不出来，会误报“不在库中”；大模型三个都认对了。这一次大模型也正确地把“劳动合同法”判成 `null`，可 2.4 节的路由提示词下，它把“劳动合同法”当成了“劳动法”。两次都用 `temperature=0`，差别不是随机造成的：同一个模型，换个提示词，判断就可能不同。

   实用的做法是两者结合：先查简称表；问题里出现了像法规名的写法、简称表却认不出时，再问大模型，并把它的判断记下来，人工确认后补进简称表。这样简称表越用越全，大模型的猜测也不会直接变成过滤条件。

   </details>

2. **解释**：“劳动法里，工资应当多久发一次？”不过滤时，重排模型把超龄规定第十二条排在《劳动法》第五十条前面。为什么重排模型纠正不了？如果不想依赖过滤，还可以怎么办？

   <details>
   <summary>参考答案（做完再看）</summary>

   重排模型看到的只有问题和条文文本。超龄规定第十二条写的是“至少每月支付一次”，正面回答了“多久发一次”；《劳动法》第五十条写的是“工资应当以货币形式按月支付给劳动者本人”，“按月”要拐个弯才对得上。而“劳动法里”这个限定，在两条条文的文本里都找不到依据：条文块里没有法规名，重排模型根本不知道哪一条出自《劳动法》，只能按内容判断。

   不依赖过滤的办法，是让条文文本自己带上出处：建索引时在每条前面加上“《中华人民共和国劳动法》第五章 工资”这样的上下文，检索和重排就都能利用法规名了。这就是下一节要讲的上下文增强。两种办法可以并用：用户明确指定时过滤，没有指定时靠带上下文的文本。

   </details>

3. **修改**：支持条号范围，比如“劳动法第四十一条到第四十四条讲了什么？”“年休假条例第2至4条是怎么规定的？”。提示：另写一个正则表达式，匹配“第四十一条到第四十四条”“第2至4条”这类写法；先用它判断是不是范围，不是再交给 `parse_article` 按单条处理；起止条号都转成整数，用 `article_no` 的范围条件过滤。参考答案 [work_12_range.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/work_12_range.py)。

   <details>
   <summary>参考答案（做完再看）</summary>

   运行 `uv run python code/C4/work_12_range.py`：

   ```text
   劳动法第四十一条到第四十四条讲了什么？ → 中华人民共和国劳动法，第 41 到 44 条，查到 4 条：第四十一条、第四十二条、第四十三条、第四十四条
   年休假条例第2至4条是怎么规定的？ → 职工带薪年休假条例，第 2 到 4 条，查到 3 条：第二条、第三条、第四条
   劳动法第四十四条规定了什么？ → 不是条号范围，按单条处理：('中华人民共和国劳动法', 44)
   ```

   范围用 `article_no >= 41 and article_no <= 44` 表达，这正是建库时把条号存成整数的好处：文本形式的“第四十一条”没法比较大小。解析时要先判断是不是范围，再按单条处理，否则“第四十一条到第四十四条”会被单条的正则只解析出第四十一条。

   </details>

## 小结与下一节

- 写明了条号、指明了法规、问的是法规本身，这三类问题带着能精确表达的条件，不该只靠语义检索。
- 条号直达：解析条号和法规名，用过滤条件精确查找，约 5 毫秒；同一条号多部法规都有时要说明，法规不在库中时要如实说。
- 元数据过滤：让检索服从用户指定的范围，这是只看文本的检索和重排做不到的；但过滤是硬性的，条件错了就会漏掉答案。
- Text2SQL：回答统计类问题；难点在理解问题，SQL 能执行不等于答对了；要用只读连接等防线约束大模型写的 SQL。
- 路由：规则优先，大模型补充，大模型的输出要校验；评测要留出没见过的问题。

这一节反复遇到同一个问题：条文块里没有法规名和章节，检索和重排都不知道一条条文出自哪里。下一节讲高级索引：给条文块补上法规名和章节等上下文，用父子块兼顾“检索要准”和“上下文要全”，以及为同一份内容建多种表示。

## 参考资料

[^1]: LangChain Blog：*Query Construction*（把自然语言转成各类数据的查询语法：向量库的元数据过滤、SQL、图数据库查询等；自查询检索器从问题中提取过滤条件）. 2023-11-14. https://www.langchain.com/blog/query-construction
[^2]: Milvus 文档：Filter Templating（过滤表达式模板：表达式中用 `{变量}` 占位，值通过 `filter_params` 单独传入；可减少解析含中日韩字符等复杂表达式的耗时）. https://milvus.io/docs/filtering-templating.md ；Filtered Search（带过滤条件的检索先做元数据过滤，再在符合条件的实体中做近似最近邻检索）. https://milvus.io/docs/filtered-search.md
[^3]: LangChain 文档：LangChain v1 migration guide（原 `langchain.retrievers` 模块中的检索器移到了 `langchain-classic` 包）. https://docs.langchain.com/oss/python/migrate/langchain-v1
[^4]: Ollama 文档：Structured Outputs（按 JSON Schema 约束模型输出）. https://docs.ollama.com/capabilities/structured-outputs ；OpenAI compatibility（Chat Completions 支持 `response_format`、`seed`、`tools`、`reasoning_effort` 等字段）. https://docs.ollama.com/api/openai-compatibility
[^5]: SQLite 文档：PRAGMA query_only（打开后，任何 CREATE、DELETE、DROP、INSERT、UPDATE 都会返回 SQLITE_READONLY 错误）. https://www.sqlite.org/pragma.html#pragma_query_only
[^6]: Python 文档：sqlite3 — `Cursor.execute` 执行一条 SQL 语句. https://docs.python.org/3/library/sqlite3.html
[^7]: Li et al. *Can LLM Already Serve as A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs*（BIRD 基准：95 个数据库、12,751 对问题和 SQL；ChatGPT 的执行准确率为 40.08%，人类为 92.96%）. NeurIPS 2023. arXiv:2305.03111. https://arxiv.org/abs/2305.03111
[^8]: Jeong et al. *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity*（用一个小模型分类器判断问题的复杂程度，在不检索、单步检索和多步检索之间选择）. NAACL 2024. arXiv:2403.14403. https://arxiv.org/abs/2403.14403
[^9]: LangChain 源码：`langchain_core/runnables/base.py` 中的 `RunnableLambda`（函数的返回值是 Runnable 时，用同一个输入调用它）. https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/runnables/base.py
