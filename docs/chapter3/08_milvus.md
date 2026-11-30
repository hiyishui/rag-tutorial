# 第三节 Milvus 向量数据库上手

上一节的结论是：本项目只有约 800 条法条，暴力检索就够用。但 FAISS 只管向量：法条原文、法规名、条号要另外保存，条文修改了、废止了，增删数据和保存到硬盘也要自己处理。向量数据库把这些都包了：**向量、原文和元数据存在一起，检索时可以按条件过滤，数据可以增删改，写入后自动保存到硬盘。** 本节用 Milvus 的轻量版 Milvus Lite，把前两节用过的 141 条法条建成一个向量库，依次完成建库、写入、检索、过滤、更新和删除，最后接入 LangChain。Milvus Lite 用 `pip` 安装，不需要 Docker；同样的代码只要改一个连接地址，就能连上正式部署的 Milvus 服务。

按步骤操作大约需要 20 分钟。

## 一、Milvus 是什么、适合做什么

**Milvus 是一个开源的向量数据库：把向量和它对应的原文、元数据存在一起，支持带过滤条件的相似度检索，以及插入、更新、删除和持久化。** 它有四种部署形态，用的是同一套 Python 接口 pymilvus[^1]：

| 形态 | 怎么运行 | 适合 |
|---|---|---|
| Milvus Lite | 一个 Python 库，数据存在本地文件夹里 | 学习、原型、小规模应用（本教程用它） |
| Milvus Standalone | 单机服务，所有组件打包在一个 Docker 镜像里 | 单机生产环境，官方介绍为可支撑数百万级向量 |
| Milvus Distributed | 部署在 Kubernetes 集群上 | 数十亿级向量，可以横向扩展 |
| Zilliz Cloud | 全托管的 Milvus 云服务 | 不想自己运维 |

本节用的 Milvus Lite 3.x 重写了数据库引擎，引擎本身用 Python 写成，作为一个库运行在你自己的 Python 进程里，不需要另外启动服务。HNSW、IVF_FLAT、IVF_SQ8 这几种 ANN 索引（原理见[上一节](../chapter3/07_ann_index.md)），它直接调用 FAISS 这个库来实现，同样在本进程里运行；FLAT 则是它自己用 numpy 写的暴力检索[^2]。它的限制也写在官方说明里[^2]：同一个数据库同一时间只能被一个进程打开，打开它的进程运行期间，其他进程都打不开；不支持上一节讲的 PQ 压缩；面向开发和小规模应用，不用于大规模生产服务。

和其他常见方案相比：

| 方案 | 是什么 | 本地免服务运行 | 说明 |
|---|---|---|---|
| FAISS | 向量检索库（上一节） | 是 | 只管向量，原文、元数据、持久化都要自己处理 |
| Milvus | 向量数据库 | 是（Milvus Lite） | 从本地文件到集群是同一套接口；自带 BM25 全文检索（按关键词匹配，下一节讲） |
| Chroma | 向量数据库 | 是 | `pip install chromadb` 即可在本地使用[^3] |
| Qdrant | 向量数据库 | 是（Python 客户端的本地模式） | 本地模式和服务端用同一套接口[^4] |
| pgvector | PostgreSQL 的扩展 | 否，需要 PostgreSQL | 用 SQL 做向量检索，支持精确检索和 HNSW、IVFFlat 索引[^5] |

几种向量数据库的核心功能相近。本教程选 Milvus，主要有两个原因：同一套代码可以从本地文件平滑换到服务端；它自带 BM25 全文检索，下一节的混合检索直接用得上[^2]。

开始之前，先认识几个名词。它们和关系数据库大致对应：

- **集合（collection）**：相当于一张表。本节建一个叫 `laws` 的集合存放法条。
- **字段（field）**：相当于表的一列，比如向量、原文、法规名。所有字段的定义合起来叫 **schema**，相当于表结构。
- **实体（entity）**：相当于一行，这里就是一条法条。
- **主键（primary key）**：每行唯一的编号，按主键可以直接取出、覆盖或删除某一行。
- **标量字段（scalar field）**：向量以外的普通字段，比如字符串、整数，可以用来写过滤条件。

## 二、环境准备

本节的三个依赖 `pymilvus==3.0.3`、`milvus-lite==3.2.2`、`langchain-milvus==0.4.0` 已经写进 `pyproject.toml`。在项目根目录（包含 `pyproject.toml` 的 `rag-tutorial` 目录，本节的命令都在这里运行）执行 `uv sync` 安装，再检查版本：

```bash
uv sync
uv run python -c "import pymilvus, milvus_lite, langchain_milvus; from importlib.metadata import version; print(pymilvus.__version__, milvus_lite.__version__, version('langchain-milvus'))"
```

期望输出：

```text
3.0.3 3.2.2 0.4.0
```

`08_milvus_search.py` 和 `08_milvus_update.py` 要先运行 `08_milvus_build.py` 建库；`08_langchain_milvus.py` 和两个练习的参考答案自己建集合，可以直接运行。示例要调用 bge-m3 生成向量，所以 Ollama 要在运行，`.env` 的配置和[第三章第一节](../chapter3/06_embeddings.md)相同；遇到连接或模型方面的报错，按那一节“运行准备”中的表格排查。数据库存放在 `data/C3/laws.db`。Milvus Lite 的“.db”其实是一个文件夹，`.gitignore` 已经忽略了它；想从头再来，删掉这个文件夹（`rm -rf data/C3/laws.db`）重新运行建库脚本即可。

## 三、分步实践

### 3.1 第一步：设计字段，创建集合

[08_milvus_build.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C3/08_milvus_build.py) 先定义字段，再建索引、创建集合：

```python
def create_laws_collection(client):
    """定义字段（schema）和索引，创建集合。max_length 按 UTF-8 字节计，一个汉字占 3 个字节。"""
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=200)  # 主键，形如“法规名#第X条”
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)  # bge-m3 的向量
    schema.add_field("text", DataType.VARCHAR, max_length=4000)  # 条文原文
    schema.add_field("law", DataType.VARCHAR, max_length=200)  # 法规名
    schema.add_field("article", DataType.VARCHAR, max_length=50)  # 条号，如“第四十四条”
    schema.add_field("article_no", DataType.INT64)  # 条号的数字，如 44，方便按范围查
    schema.add_field("chapter", DataType.VARCHAR, max_length=500, nullable=True)  # 所属章节；不分章的法规没有，允许为空

    index_params = client.prepare_index_params()
    index_params.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")  # 暴力检索，余弦相似度
    client.create_collection(COLLECTION, schema=schema, index_params=index_params)
```

几个设计上的考虑：

- **主键用“法规名#条号”**，比如 `中华人民共和国劳动法#第四十四条`，而不是让数据库自动编号（`auto_id=True`）。这样的主键有意义，也稳定：知道法规名和条号，就能直接取出、覆盖或删除这一条，第 3.5 步的更新就靠它。
- **`dim=1024`** 必须和嵌入模型输出的维数一致，写入其他维数的向量会报错（见第四部分）。bge-m3 输出 1024 维（第三章第一节的第一个输出）；换了模型，可以用 `len(basics.embed(["测试"])[0])` 查看它输出几维。
- **`max_length` 按 UTF-8 字节计算**，一个汉字占 3 个字节[^6]。本节最长的一条有 223 个字，约 670 个字节，所以 `text` 设为 4000。实测 Milvus Lite 3.2.2 按字符数检查，比服务端宽松；按字节留足余量，代码换到服务端时才不会出错。
- **`article_no` 是整数**：条号存成数字，才能写 `article_no >= 41` 这样的范围条件。
- **`chapter` 允许为空**（`nullable=True`）：《职工带薪年休假条例》和《超龄规定》不分章，这 34 条没有章节。
- **不打开动态字段**（`enable_dynamic_field=False`）：只接受 schema 里定义过的字段，写错字段名会立刻报错。打开动态字段后，多出来的键会存进一个隐藏的 JSON 字段，更灵活，但拼错字段名时也不会报错。
- **索引用 FLAT，度量方式用 COSINE**：这正是上一节的结论，800 条以内用暴力检索。度量方式选 COSINE，返回的分数就是余弦相似度，和前两节的数字可以直接比较。创建集合时传了 `index_params`，pymilvus 会建好索引并顺带把集合加载进内存（加载的含义见 3.3 节），所以建库脚本可以接着写入和检索。

> 一定要自己写 schema 吗？

不一定。`client.create_collection("名字", dimension=1024)` 一行就能建好一个集合：只有 `id`（整数主键）和 `vector` 两个字段，打开动态字段，索引是 AUTOINDEX，度量方式是 COSINE[^7]。AUTOINDEX 的意思是“由系统选择索引”，具体选什么取决于部署方式：Milvus Lite 3.2.2 选的是上一节讲的 HNSW 图索引，默认参数 M=16、efConstruction=200、ef=64[^8]（M 是每个点的邻居数，后两个是建图和查询时候选名单的长度，见上一节 1.2.2），和 FAISS 的默认值（32、40、16）又不一样。快速建表适合试验；正式的项目最好把字段和索引写清楚。

### 3.2 第二步：写入数据

写入的数据是一个列表，每一行是一个字典，键和字段名一一对应：

```python
def to_rows(chunks, vectors):
    """把条文块和向量拼成要写入的行，每行是一个字典，键和字段名一一对应。"""
    return [
        {
            "id": f"{c.metadata['title']}#{c.metadata['article']}",
            "vector": v.tolist(),
            "text": c.page_content,
            "law": c.metadata["title"],
            "article": c.metadata["article"],
            "article_no": by_article.chinese_number(c.metadata["article"][1:-1]),
            "chapter": c.metadata["chapter"],
        }
        for c, v in zip(chunks, vectors)
    ]
```

`chunks` 是第二章第二节按条切出的 141 个条文块，通过第三章第一节的 `load_corpus` 函数取得（和前两节一样，脚本用 `import_module` 复用前文脚本里的函数，所以命令要在项目根目录运行）；`vectors` 是 bge-m3 生成的向量，`v.tolist()` 把 numpy 数组转成 Python 列表；`c.metadata["article"][1:-1]` 去掉“第四十四条”开头的“第”和结尾的“条”，得到“四十四”；`chinese_number` 是[第二章第二节](../chapter2/05_text_chunking.md)写的函数，把“四十四”转成 44。`embed` 按输入的顺序为每段文字返回一个向量，所以 `zip(chunks, vectors)` 把每个条文块和它自己的向量配成一对；写完后核对一下行数是不是 141，就能确认没有遗漏。然后调用 `client.insert(COLLECTION, rows)` 一次写入。运行 `uv run python code/C3/08_milvus_build.py`：

```text
== 1. 集合的字段与索引 ==
id         VARCHAR，主键  {'max_length': 200}
vector     FLOAT_VECTOR  {'dim': 1024}
text       VARCHAR  {'max_length': 4000}
law        VARCHAR  {'max_length': 200}
article    VARCHAR  {'max_length': 50}
article_no INT64  {}
chapter    VARCHAR，允许为空  {'max_length': 500}
vector 字段的索引：FLAT，度量方式 COSINE

== 2. 写入 ==
其中一行（text 只显示前 30 个字，vector 只显示前 3 个数）：
  id: 中华人民共和国劳动法#第四十四条
  vector: [-0.0181, 0.0265, -0.0217, …]（共 1024 个数）
  text: 第四十四条　有下列情形之一的，用人单位应当按照下列标准支付高…（共 165 字）
  law: 中华人民共和国劳动法
  article: 第四十四条
  article_no: 44
  chapter: 第四章 工作时间和休息休假
写入 141 行；生成向量用时 2.5 s，写入用时 0.03 s
集合统计：{'row_count': 141}
数据库文件夹 data/C3/laws.db 里的内容：['.database-staging', 'LOCK', 'collections', 'databases']
```

写入只用了 0.03 秒，时间几乎都花在生成向量上。数据库文件夹里的 `LOCK` 是一把文件锁：一个进程打开数据库时会锁住它，所以同一时间只能有一个进程使用这个库。

### 3.3 第三步：向量检索

建库脚本结束后，数据已经保存在硬盘上。[08_milvus_search.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C3/08_milvus_search.py) 是另一个进程，它用建库脚本里的 `open_client` 打开数据库：

```python
def open_client():
    """打开已经建好的库。新进程里，集合处于“未加载”状态，要先加载才能检索和查询。"""
    client = MilvusClient(str(DB))
    client.load_collection(COLLECTION)
    return client
```

`MilvusClient` 收到一个本地路径，就在当前进程里启动 Milvus Lite；连接正式部署的 Milvus 服务时，改成服务地址即可，比如 `MilvusClient("http://localhost:19530")`，其余代码不变。打开数据库只是连上它；`load_collection` 才把 `laws` 这个集合的索引和数据读进内存。Milvus 规定，集合加载之后才能检索和查询[^9]，练习 2 会看到不加载时的报错。

检索的代码只有一行：

```python
    results = client.search(COLLECTION, data=[embed_query(question)], limit=3, output_fields=["law", "article"])
```

- `data`：查询向量的列表，一次可以传多个，每个查询各返回一组结果。这里只传了一个，所以本节代码用 `[0]` 取出第一组。`embed_query` 是本文件里的函数，把问题变成归一化的向量，再转成 Python 列表。
- `limit`：每组返回几条，即前 k 名的 k。
- `output_fields`：除了主键和分数，还要带回哪些字段。不写就只返回主键和分数。

运行 `uv run python code/C3/08_milvus_search.py`，第 1 部分输出如下：

```text
== 1. 向量检索 ==
问题：试用期最长能约定多久？
返回 1 组结果（每个查询向量一组），第一组的第一条：{'id': '中华人民共和国劳动法#第二十一条', 'distance': 0.7584556341171265, 'entity': {'law': '中华人民共和国劳动法', 'article': '第二十一条'}}
  0.758  《中华人民共和国劳动法》第二十一条
  0.582  《中华人民共和国劳动法》第二十条
  0.573  《中华人民共和国劳动法》第四十一条
```

每条结果是一个字典：`id` 是主键，`distance` 是分数，`entity` 里是 `output_fields` 要求带回的字段。名字叫 distance，但度量方式是 COSINE 时，它就是余弦相似度，越大越相似。0.758、0.582、0.573 和上一节 FAISS 算出的完全一样，因为 Milvus Lite 的 FLAT 做的也是同样的暴力检索。

### 3.4 第四步：过滤与按条件查询

向量检索可以加上过滤条件，只在满足条件的行里找。第 2 部分问同一个年假问题，一次不加条件，一次只在《劳动法》里找：

```python
    law_filter = 'law == "中华人民共和国劳动法"'
```

```python
    show(client.search(COLLECTION, data=[embed_query(question)], limit=3, output_fields=["law", "article"],
                       filter=law_filter)[0])
```

`show` 是本文件里的函数，逐行打印分数、法规名和条号。输出：

```text
== 2. 带过滤条件的向量检索 ==
问题：年假没休，公司要怎么补偿？
不加过滤：
  0.735  《职工带薪年休假条例》第七条
  0.714  《职工带薪年休假条例》第五条
  0.687  《职工带薪年休假条例》第八条
只在《劳动法》里找（filter='law == "中华人民共和国劳动法"'）：
  0.679  《中华人民共和国劳动法》第四十五条
  0.634  《中华人民共和国劳动法》第五十一条
  0.629  《中华人民共和国劳动法》第四十条
```

注意，加了过滤条件后仍然返回了 3 条。如果是先取前 3 名再过滤，前 3 名全是《年休假条例》，过滤完就一条不剩了。Milvus 的做法是先按条件缩小范围，再在范围内做向量检索[^10]。

不需要按相似度排序、只想按条件找出某些行时，用 `query`；知道主键时，用 `get` 直接取：

```python
    condition = 'law == "中华人民共和国劳动法" and article_no >= 41 and article_no <= 44'
    rows = client.query(COLLECTION, filter=condition, output_fields=["article", "chapter"])
```

```python
    row = client.get(COLLECTION, ids=["中华人民共和国劳动法#第四十四条"], output_fields=["text"])[0]
```

第 3、4 部分输出：

```text
== 3. 按条件查询（不用向量）==
filter='law == "中华人民共和国劳动法" and article_no >= 41 and article_no <= 44'，查到 4 行：
  {'id': '中华人民共和国劳动法#第四十一条', 'article': '第四十一条', 'chapter': '第四章 工作时间和休息休假'}
  {'id': '中华人民共和国劳动法#第四十二条', 'article': '第四十二条', 'chapter': '第四章 工作时间和休息休假'}
  {'id': '中华人民共和国劳动法#第四十三条', 'article': '第四十三条', 'chapter': '第四章 工作时间和休息休假'}
  {'id': '中华人民共和国劳动法#第四十四条', 'article': '第四十四条', 'chapter': '第四章 工作时间和休息休假'}
filter='' 的行数：141
filter='chapter is null' 的行数：34
filter='law like "%条例"' 的行数：10

== 4. 按主键取 ==
中华人民共和国劳动法#第四十四条：第四十四条　有下列情形之一的，用人单位应当按照下列标准支付高于劳动者正常工作时间…
```

统计行数时，`output_fields` 写 `["count(*)"]`，`query` 返回只有一行的列表，这一行的键就是 `"count(*)"`，所以代码写成 `[0]["count(*)"]`。三种方法的区别：

| 方法 | 用什么找 | 返回 | 适合 |
|---|---|---|---|
| `search` | 查询向量（可加过滤条件） | 按相似度排好的前 k 条，带分数 | 语义检索 |
| `query` | 过滤条件 | 满足条件的行，不排序、没有分数 | 按法规名、条号范围找条文；统计行数 |
| `get` | 主键 | 对应的行 | 已知条号，直接取原文 |

过滤条件是一个字符串，常用的写法有[^11]：

- 比较：`==`、`!=`、`>`、`>=`、`<`、`<=`，比如 `article_no >= 41`。注意相等是两个等号。
- 组合：`and`、`or`、`not`，比如 `law == "中华人民共和国劳动法" and article_no <= 44`。
- 列举：`in`，比如 `article_no in [41, 44]`。
- 模糊匹配：`like`，`%` 代表任意多个字符，比如 `law like "%条例"`。
- 空值：`is null`、`is not null`。

条件里的字符串要用英文引号。所以代码里，外层用单引号包住整个条件，里面的值用双引号。

[第一章第三节](../chapter1/03_langchain_rag.md)的练习 3 用正则表达式找出法条里引用的条号，再从一个按“法规名、条号”建的字典里取出原文；有了数据库，`get` 和 `query` 就能做同样的事。第四章第四节的“条号直达”也建立在这个能力上：用户问“劳动法第四十四条怎么规定”时，直接按主键取，不必做向量检索。

### 3.5 第五步：更新与删除

法规会修改，也会废止。[08_milvus_update.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C3/08_milvus_update.py) 演示两种操作：假设《劳动法》第四十四条被修改了，用 `upsert` 覆盖；假设整部《职工带薪年休假条例》废止了，按条件删除。脚本最后会把数据还原，可以反复运行。

```python
    new_text = original["text"].replace("百分之一百五十", "百分之二百")  # 假设这一条被修改了（仅为演示）
    changed = {**original, "text": new_text, "vector": basics.normalize(basics.embed([new_text]))[0].tolist()}
    result = client.upsert(COLLECTION, [changed])  # 原文变了，向量也要重新生成
```

```python
    client.delete(COLLECTION, filter=LEAVE)  # 返回值的格式因部署方式而异（Milvus Lite 返回被删的主键列表），这里不用它
```

`original` 是修改前用 `get` 取出的完整一行；`{**original, ...}` 复制这一行，再替换原文和向量。原文变了，向量必须重新生成，否则检索时用的还是旧内容的向量。`LEAVE` 是过滤条件 `law == "职工带薪年休假条例"`。运行 `uv run python code/C3/08_milvus_update.py`：

```text
== 0. 改动之前：共 141 行 ==

== 1. upsert：主键已存在就覆盖，不存在就插入 ==
upsert 返回：{'upsert_count': 1, 'ids': ['中华人民共和国劳动法#第四十四条']}
现在第四十四条的第（一）项：（一）安排劳动者延长工作时间的，支付不低于工资的百分之二百的工资报酬；
总行数：141（覆盖，不是新增）

== 2. delete：按条件删除整部法规 ==
删除前，《职工带薪年休假条例》有 10 行
删除后总行数：131
再问“年假没休，公司要怎么补偿？”，只能找到其他法规的条文：
  0.679  《中华人民共和国劳动法》第四十五条
  0.634  《中华人民共和国劳动法》第五十一条
  0.629  《中华人民共和国劳动法》第四十条

== 3. 还原 ==
总行数：141；第四十四条的第（一）项：（一）安排劳动者延长工作时间的，支付不低于工资的百分之一百五十的工资报酬；
```

更新时要用 `upsert`，不要用 `insert`。Milvus 文档写明，`insert` 不检查主键是否已经存在，用已有的主键再插入一次，会多出一条主键相同的数据[^12]。实测 Milvus Lite 3.2.2 会直接覆盖旧数据，和服务端不一样，所以不要依赖这个行为。

实际项目中，“整部法规废止就删掉”不一定合适：本项目要能识别失效的条款，并告诉用户“这一条已经废止”，删掉了就无从说起。更好的做法是加一个“时效”字段，检索时用过滤条件决定要不要排除它，练习 3 会用施行日期试一试。

### 3.6 第六步：在 LangChain 中使用

[第一章第三节](../chapter1/03_langchain_rag.md)用的是 LangChain 的内存向量库，程序一结束数据就没了。换成 Milvus 只需要换一个类。[08_langchain_milvus.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C3/08_langchain_milvus.py) 把同样的 141 条写进同一个数据库里的另一个集合：

```python
    vector_store = Milvus.from_documents(
        chunks,
        embeddings,
        collection_name="laws_langchain",
        connection_args={"uri": str(build.DB)},
        index_params={"index_type": "FLAT", "metric_type": "COSINE"},  # 不写时默认是 AUTOINDEX + L2
        # 字段按第一条 Document 的 metadata 自动生成；chapter 有的是 None，要声明为允许为空
        metadata_schema={"chapter": {"dtype": DataType.VARCHAR, "kwargs": {"max_length": 500, "nullable": True}}},
        drop_old=True,  # 集合已存在时先删掉，保证每次运行结果相同
    )
```

- `chunks` 是 141 个 `Document`，`embeddings` 是和第一章第三节写法相同的 `OpenAIEmbeddings`，从 `.env` 读取 `EMBEDDING_MODEL` 和服务地址（`EMBEDDING_BASE_URL`，留空时用 `OPENAI_BASE_URL`），和本节其他脚本用的是同一份配置。`from_documents` 会生成向量、建集合、写入，一步完成。
- `connection_args` 里的 `uri` 指明数据库在哪里，和 `MilvusClient` 的参数一样：本地路径就是 Milvus Lite，服务地址就连服务端。
- `index_params` 不写时，默认是 AUTOINDEX 和 L2 距离（欧氏距离）[^13]，分数的含义会变，练习 1 会看到。
- LangChain 按第一个 `Document` 的 metadata 自动生成字段。有 34 条的 `chapter` 是 `None`，不声明“允许为空”就会写入失败（报错见第四部分）。`metadata_schema` 里，`dtype` 是字段类型，`kwargs` 里的参数会原样传给 3.1 节用过的 `add_field`。

运行 `uv run python code/C3/08_langchain_milvus.py`：

```text
== 1. LangChain 自动生成的字段：['text', 'pk', 'vector', 'title', 'source', 'chapter', 'article'] ==

== 2. similarity_search_with_score：试用期最长能约定多久？ ==
  0.758  《中华人民共和国劳动法》第二十一条
  0.582  《中华人民共和国劳动法》第二十条
  0.573  《中华人民共和国劳动法》第四十一条

== 3. 当作检索器，只在《劳动法》里找：年假没休，公司要怎么补偿？ ==
  《中华人民共和国劳动法》第四十五条：第四十五条　国家实行带薪年休假制度。⏎劳动者连续工…
  《中华人民共和国劳动法》第五十一条：第五十一条　劳动者在法定休假日和婚丧假期间以及依法…
  《中华人民共和国劳动法》第四十条：第四十条　用人单位在下列节日期间应当依法安排劳动者…
```

LangChain 自动加了一个整数主键 `pk`，原文放在 `text` 字段，metadata 的每个键各成一个字段。分数和结果都和直接用 pymilvus 时一样。`as_retriever` 把向量库包装成检索器，`search_kwargs` 里的 `expr` 就是过滤条件。第一章第三节的两步式 RAG，把内存向量库换成这个检索器就能运行。

## 四、常见报错与排查

下表的报错原文都来自本机实测，只保留了最后一行的关键信息：

| 报错 | 原因 | 解决办法 |
|---|---|---|
| `milvus_lite.exceptions.DataDirLockedError: another process holds the lock on '…/data/C3/laws.db'`，随后是 `ConnectionConfigException: (code=1, message=Open local milvus failed)` | 另一个进程正打开着这个数据库，比如另一个终端里还在运行的脚本，或者 Jupyter 笔记本 | 关掉那个进程。Milvus Lite 同一时间只允许一个进程打开一个数据库；多个程序要同时访问时，改用 Milvus 服务端，或者 Milvus Lite 的服务模式（`milvus-lite server`）[^2] |
| `ConnectionConfigException: (code=1, message=Open local milvus failed, dir: … not exists)` | 数据库路径的上一级文件夹不存在 | 先创建这个文件夹。本节的脚本导入 `08_milvus_build.py` 时会自动创建 `data/C3/` |
| `MilvusException: (code=101, message=Collection 'laws' is in state 'released'; call load() before search/get/query)` | 在新进程里没有加载集合就检索或查询 | 先调用 `client.load_collection("laws")` |
| `MilvusException: (code=6, message=vector field 'vector' expected dim 1024, got 384)` | 写入的向量维数和字段定义不一致，比如换成了 384 维的 all-minilm | 用建库时的嵌入模型。换了模型就要重建整个集合，见第三章第一节 |
| ``DataNotMatchException: (code=1, message=Insert missed an field `article_no` to collection without set nullable==true or set default_value)`` | 写入的行缺少某个字段 | 补上这个字段；确实可能没有值的字段，在 schema 里声明 `nullable=True` 或设置默认值 |
| `unexpected character '=' at column 5 … did you mean '=='?` | 过滤条件里相等写成了一个等号 | 改成 `==` |
| `unexpected character '“' at column 8` | 过滤条件里用了中文引号 | 改成英文引号 |
| `unknown field 'title' at column 1 … available fields: [...]` | 过滤条件里的字段名不存在 | 按报错列出的字段名改正 |
| `VARCHAR field 'text' value length 11 exceeds max_length=10` | 字符串超过了 `max_length` | 调大 `max_length`。服务端按 UTF-8 字节计算，一个汉字算 3 个字节 |
| `FieldData 'chapter' has 107 rows, expected 141` | 用 LangChain 写入时，有的 `Document` 的 metadata 值是 `None` | 用 `metadata_schema` 把这个字段声明为 `nullable`（3.6 节），或者设置 `enable_dynamic_field=True`，让 metadata 存进动态字段 |
| `FieldData 'vector' float_vector data has 1024 elements, expected num_rows(11) * dim(1024) = 11264` | `query` 或 `get` 返回的列表里，向量要逐行取用时才展开；用 `+` 和其他列表拼接后再写回，向量变成了 `None` | 先逐行转成普通字典：`[dict(row) for row in rows]`，见 `08_milvus_update.py` |
| 终端出现 `fork_posix.cc:71] Other threads are currently calling into gRPC, skipping fork() handlers` | 不是错误，是 gRPC 的提示日志。gRPC 是一种远程调用协议，pymilvus 和 Milvus Lite 即使在同一个进程里，也通过它通信；程序创建子进程时（本节是第一次调用嵌入接口时），gRPC 打印这条信息 | 可以忽略。不想看到它，就在导入 pymilvus 之前设置环境变量 `GRPC_VERBOSITY=ERROR`，本节的脚本都这样做了 |

## 练习

1. **观察**：在 `08_langchain_milvus.py` 中删掉 `index_params` 这一行再运行，`similarity_search_with_score` 返回的分数变成了多少？排序变了吗？分数和余弦相似度是什么关系？参考答案 [work_08_default_index.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C3/work_08_default_index.py) 把两种写法的分数并排打印。

   <details>
   <summary>作者运行的结果（做完再看）</summary>

   运行 `uv run python code/C3/work_08_default_index.py`：

   ```text
   默认参数建出的索引：AUTOINDEX，度量方式 L2
   问题：试用期最长能约定多久？
      默认参数的分数     余弦相似度  2 - 2 × 余弦  条文
           0.4831        0.7585        0.4831  《中华人民共和国劳动法》第二十一条
           0.8368        0.5816        0.8368  《中华人民共和国劳动法》第二十条
           0.8541        0.5729        0.8541  《中华人民共和国劳动法》第四十一条
   ```

   默认的度量方式是 L2，分数是欧氏距离，越小越相似，和余弦相似度的方向正好相反。Milvus 的 L2 返回的是开平方之前的值，也就是欧氏距离的平方[^14]。Ollama 返回的 bge-m3 向量长度已经是 1（第三章第一节），查询向量和库里的向量都是如此；第三章第一节 3.2 推导过，两个长度为 1 的向量，欧氏距离的平方 = 1 + 1 − 2 × 点积 = 2 − 2 × 余弦相似度。表中第一列和第三列完全相等，正是这个关系。所以排序完全相同，只是数字的含义变了。

   如果用分数做阈值过滤（比如“相似度低于 0.6 就拒答”），换了度量方式，阈值也要跟着换，方向还要反过来。另外，AUTOINDEX 在 Milvus Lite 里是 HNSW，是近似检索；141 条的规模下结果和暴力检索一致，数据多了就不一定了（上一节）。

   </details>

2. **解释**：`open_client` 里为什么要调用 `load_collection`？把这一行删掉，再运行 `08_milvus_search.py` 会怎样？Milvus 为什么要区分“加载”和“释放”？

   <details>
   <summary>参考答案</summary>

   删掉后，第一次检索就会报错：

   ```text
   pymilvus.exceptions.MilvusException: <MilvusException: (code=101, message=Collection 'laws' is in state 'released'; call load() before search/get/query)>
   ```

   建库脚本创建集合时传了 `index_params`，`create_collection` 会顺带加载集合，所以建库脚本里可以直接写入和统计。检索脚本是一个新进程，打开数据库时集合处于“未加载”状态，要先加载。

   Milvus 文档说明，加载会把集合的索引文件和所有字段的原始数据读进内存，以便快速响应检索和查询[^9]。一个 Milvus 服务里可能有很多集合，全部常驻内存太浪费：常用的加载，暂时不用的释放（`release_collection`），由使用者控制内存占用。Milvus Lite 沿用了同一套规则，所以代码换到服务端时行为一致。

   </details>

3. **修改**：给法条加一个“施行日期”字段 `effective_date`（整数，如 20260701），按日期过滤掉当时还没施行的法规。用典型请求 5“我退休后被原单位返聘，加班有加班费吗？”比较：不加过滤，以及只保留 2026 年 3 月 1 日已经施行的法规（`effective_date <= 20260301`），结果有什么不同？三部法规的施行日期是：《劳动法》1995 年 1 月 1 日，《职工带薪年休假条例》2008 年 1 月 1 日，《超龄劳动者基本权益保障暂行规定》2026 年 7 月 1 日。提示：已有的集合不能加字段，要在同一个数据库里新建一个集合（比如叫 `laws_dated`）：复制 `create_laws_collection`（它已经包括建向量索引），改掉集合名，多加一个 `DataType.INT64` 字段；写入的每一行多一个 `effective_date` 键。

   <details>
   <summary>参考答案（做完再看）</summary>

   代码见 [work_08_effective_date.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C3/work_08_effective_date.py)，它在同一个数据库里另建一个集合 `laws_dated`：

   ```python
       rows = [{**row, "effective_date": EFFECTIVE[row["law"]]} for row in build.to_rows(chunks, vectors)]
   ```

   `EFFECTIVE` 是“法规名 → 施行日期”的字典，`build.to_rows` 是 3.2 节的函数，这一行给每一行补上施行日期。运行 `uv run python code/C3/work_08_effective_date.py`：

   ```text
   问题：我退休后被原单位返聘，加班有加班费吗？
   filter=''：
     0.598  《超龄劳动者基本权益保障暂行规定》第九条
     0.571  《超龄劳动者基本权益保障暂行规定》第二条
     0.560  《中华人民共和国劳动法》第四十五条
   filter='effective_date <= 20260301'：
     0.560  《中华人民共和国劳动法》第四十五条
     0.546  《职工带薪年休假条例》第二条
     0.539  《中华人民共和国劳动法》第五十条
   ```

   不加过滤时，排在前面的是《超龄规定》第九条，可它在 2026 年 3 月 1 日还没有施行。按日期过滤后，它被排除了，剩下的条文只和问题沾边：年休假、工资支付。这提示我们，在那个时间点，知识库里可能没有专门针对返聘人员加班的规定。检索本身判断不了“没有”，它总会返回最相似的几条；要由生成环节读完这些条文后判断，再说明“当时没有找到专门规定”，而不是引用一条还没生效的规定，第五章第一节会讲怎样拒答。

   字段要在建集合时定义好。Milvus Lite 不支持修改已有集合的 schema[^2]，加字段只能像这样重建。所以第八章设计项目的 schema 时，会提前留出施行日期、时效状态这些字段。

   </details>

## 小结与下一节

- 向量数据库把向量、原文和元数据存在一起，提供带过滤条件的检索、增删改和持久化。Milvus 从本地的 Milvus Lite 到集群用同一套接口，换部署方式只要改连接地址。
- 建集合时要写清字段（schema）和索引：主键用“法规名#条号”这样有意义的值；`max_length` 按 UTF-8 字节计算；可能为空的字段声明 `nullable`；本项目用 FLAT + COSINE，分数就是余弦相似度。
- `search` 按向量相似度检索，可以加过滤条件，Milvus 先过滤、再检索；`query` 按条件找行；`get` 按主键取。新进程里要先 `load_collection`。
- 更新用 `upsert`，原文变了要重新生成向量；删除用 `delete`。LangChain 的 `Milvus` 类默认是 AUTOINDEX + L2，要自己指定索引参数。

到这里，第三章完成了“向量化与索引”：法条有了向量，存进了可以过滤、可以增删改的向量库。但向量检索只看大意，[第三章第一节](../chapter3/06_embeddings.md)已经看到，它分不清条号、数字这类需要逐字匹配的信息。下一节《混合检索：BM25 与向量检索互补》会用 Milvus 自带的 BM25 全文检索补上这一块，并把两路检索的结果融合起来。

## 参考资料

[^1]: Milvus 文档：Overview of Milvus Deployment Options（Milvus Lite 是可以导入应用的 Python 库，适合快速原型；Standalone 是打包在一个 Docker 镜像里的单机部署；Distributed 部署在 Kubernetes 上；几种部署方式支持同样的接口）. https://milvus.io/docs/install-overview.md
[^2]: Milvus Lite 说明（3.x 用纯 Python 重写，存储引擎先写日志、再批量写成 Parquet 文件，向量索引基于 FAISS；同一个数据目录只允许一个进程打开；不支持 PQ 索引；不支持修改 schema；面向本地开发和小规模应用；支持 BM25 全文检索和混合检索）. https://github.com/milvus-io/milvus-lite ；版本 3.2.2 的发布页：https://pypi.org/project/milvus-lite/3.2.2/
[^3]: Chroma 项目说明. https://github.com/chroma-core/chroma ；文档：https://docs.trychroma.com
[^4]: Qdrant Python 客户端说明（Local mode：不运行 Qdrant 服务，用同一套接口在本地使用）. https://github.com/qdrant/qdrant-client
[^5]: pgvector 项目说明（PostgreSQL 的开源向量相似度检索扩展；支持精确和近似最近邻检索；HNSW、IVFFlat 索引）. https://github.com/pgvector/pgvector
[^6]: Milvus 文档：String Field（VARCHAR 的 `max_length` 是每个值允许的最大 UTF-8 字节数，取值范围 1 到 65535）. https://milvus.io/docs/string.md
[^7]: pymilvus 源码（v3.0.3）`MilvusClient.create_collection` 与 `_fast_create_collection`：不传 schema 时，主键字段名 `id`，向量字段名 `vector`，默认打开动态字段，索引为 AUTOINDEX，度量方式默认 COSINE. https://github.com/milvus-io/pymilvus/blob/v3.0.3/pymilvus/milvus_client/milvus_client.py
[^8]: milvus-lite 源码（v3.2.2）`milvus_lite/index/factory.py`（AUTOINDEX 在装了 faiss-cpu 时使用 HNSW；faiss-cpu 是 Milvus Lite 3.x 的必需依赖；FLAT 和 BRUTE_FORCE 使用自带的 numpy 暴力检索）与 `milvus_lite/index/faiss_hnsw.py`（M 默认 16，efConstruction 默认 200，ef 默认 64）. https://github.com/milvus-io/milvus-lite
[^9]: Milvus 文档：Load & Release（加载集合是检索和查询的前提；加载时把索引文件和所有字段的原始数据读进内存）. https://milvus.io/docs/load-and-release.md
[^10]: Milvus 文档：Filtered Search（带过滤条件的检索先做元数据过滤，再在满足条件的实体中做向量检索）. https://milvus.io/docs/filtered-search.md
[^11]: Milvus 文档：Basic Operators（比较、范围、逻辑、`LIKE` 模式匹配和 `IS NULL` 等运算符）. https://milvus.io/docs/basic-operators.md
[^12]: Milvus 文档：Insert, Upsert & Delete（标准的 insert 不检查主键重复，用已有主键插入会产生主键相同的新实体；要更新已有实体请用 upsert）. https://milvus.io/docs/insert-update-delete.md
[^13]: langchain-milvus 源码（v0.4.0）`Milvus._create_index`：未指定 `index_params` 时，默认 `{"metric_type": "L2", "index_type": "AUTOINDEX"}`. https://github.com/langchain-ai/langchain-milvus ；LangChain 的 Milvus 集成文档：https://docs.langchain.com/oss/python/integrations/vectorstores/milvus
[^14]: Milvus 文档：Metric Types（选择欧氏距离时，Milvus 只计算开平方之前的值）. https://milvus.io/docs/metric.md
