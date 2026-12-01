# 第三节 索引构建：向量与 BM25 双路索引

上一节得到了 `data/project/laws.jsonl`，一共 807 条记录。本节把它们写进 Milvus Lite，建两路索引：一路是 bge-m3 算出的稠密向量，擅长理解意思；一路是 BM25 全文检索，擅长按字面匹配（[第四章第一节](../chapter4/09_hybrid_search.md)）。

本节有三个结论：

1. **写进索引的文字要带上出处。** 用 35 个点名法规的问题测试，只用原文时，向量检索的第一名答对 16 题，BM25 答对 10 题。在原文前加上法规名和章节后，分别升到 33 题和 25 题。
2. **索引要能增量更新。** 只给新增和变了的记录算向量。全部重建要 25 秒左右，什么都没变时直接跳过。
3. **更新时不能只改变了的那几行。** 建完索引后，用每条记录自己去查一遍。正是这个检查发现：Milvus Lite 3.2.2 的 BM25 统计量不覆盖整个集合，建库之后再写进去的记录另算一套，分数会失真。所以每次更新都整体重写，一次写入全部记录。

读完本节，你能说清索引里该放哪些字段、为什么检索文字要带出处；能用内容指纹做增量更新；能用“自己查自己”检查索引建得对不对；检索分数不对劲时，能用公式把它算出来，找到原因。按步骤操作大约需要 5 分钟。

**运行准备**：命令都在 [code/project/](https://github.com/hiyishui/rag-tutorial/tree/main/code/project) 下运行，从仓库根目录先 `cd code/project`。

- **依赖**：本节新增 `pymilvus==3.0.3`、`milvus-lite==3.2.2`、`jieba==0.42.1` 三个依赖，版本和根目录环境相同（第三章第三节、第四章第一节）。拉取代码后先运行 `uv sync`。uv 和 Ollama 的安装、模型的下载，见仓库 README 的[环境准备](https://github.com/hiyishui/rag-tutorial#环境准备)。
- **嵌入模型**：用本机 Ollama 的 bge-m3（[第三章第一节](../chapter3/06_embeddings.md)），默认和生成模型用同一个服务。`ollama list` 里应该有 `bge-m3`，没有就运行 `ollama pull bge-m3`。改用别的服务时，在 `.env` 里写上 `EMBEDDING_BASE_URL`（服务的 OpenAI 兼容地址）、`EMBEDDING_API_KEY`（密钥）和 `EMBEDDING_MODEL`（模型名），格式见 `.env.example`；用本机 Ollama 时都不用写。
- **数据**：索引直接读仓库里的 `laws.jsonl`，不需要先运行前两节的命令。

## 一、设计思路

### 1.1 索引里放什么

[第三章第三节](../chapter3/08_milvus.md)把原文和元数据都存进了 Milvus。项目里换一种分工：

- **`laws.jsonl` 是唯一的原始数据**：提交到仓库，人能直接读，改了什么用 `git diff` 一看便知。
- **Milvus 里的索引从它生成**：不提交，随时可以重建，所以只放检索和过滤要用的字段。

检索到 id 以后，全文、来源、废止信息都回 `laws.jsonl` 去取。索引的字段如下：

| 字段 | 内容 | 用途 |
|---|---|---|
| `id` | 记录的 id，如“劳动合同法第三十九条” | 主键；检索结果凭它回 `laws.jsonl` 取全文 |
| `search_text` | 检索文字：出处加原文，见 1.2 节 | 算向量；BM25 分词 |
| `dense` | bge-m3 对检索文字算出的 1024 维向量 | 向量检索 |
| `sparse` | BM25 函数根据检索文字自动生成的稀疏向量 | BM25 检索 |
| `short`、`number` | 法规简称、条号（附录、附件和决定的条号为空） | 下一节的条号直达、按法规过滤 |
| `level`、`effective` | 效力级别、施行日期 | 按效力级别、施行日期过滤 |
| `fingerprint` | 内容指纹，见 1.4 节 | 增量更新时判断哪些记录变了 |

施行日期存成 20110701 这样的整数，因为整数可以直接比大小：`effective <= 20251201` 就是“2025 年 12 月 1 日已经施行”。[第三章第三节](../chapter3/08_milvus.md)的练习也是这样存的。

### 1.2 检索文字：出处加原文

`laws.jsonl` 里每条记录的 `text` 只有条号和条文，看不出出自哪部法规。[第四章第五节](../chapter4/13_advanced_indexing.md)在 3 部法规上比较过：在条文前面加一行法规名和章名，几乎没有成本，效果提升最大。那一节还说，项目有 19 份文件，出处的作用可能更大。

确实如此。项目里有两组记录，去掉条号以后一字不差：

- 《劳动合同法》第九十八条和《就业促进法》第六十九条，都是“本法自2008年1月1日起施行。”
- 《社会保险法》第四十三条和《工伤保险条例》第四十二条，都是“工伤职工有下列情形之一的，停止享受工伤保险待遇：……”

只看原文，这两组记录只差一个条号。所以检索文字的第一行写出处：法规全称，分章节的再加上章和节；第二行起是原文。第三部分有一个完整的例子。

出处在本项目上到底有多大作用？[experiments/22_context.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/project/experiments/22_context.py) 做了一次对照：用 `laws.jsonl` 自动生成两类点名法规的问题。

- **施行**：每份文件问一次“××什么时候开始施行？”，共 19 题。标准答案是写着“自……起施行”的那一条。
- **目的**：第一条写立法目的的文件，问一次“××是为了什么制定的？”，共 16 题。标准答案是第一条。

问题里的法规名去掉了“中华人民共和国”，更像平时的说法。对照索引只把检索文字换成原文，其余完全相同，建在系统的临时文件夹里，用完删除。先用第三部分的命令建好索引，再运行 `uv run python experiments/22_context.py`，807 条原文和 35 个问题都要调用嵌入模型，约 20 秒。输出节选：

```text
第一名命中数：    施行    目的    合计
只有原文 · 向量           5/19   11/16   16/35
只有原文 · BM25           2/19    8/16   10/35
出处 + 原文 · 向量       17/19   16/16   33/35
出处 + 原文 · BM25       13/19   12/16   25/35
```

- **只有原文时，“施行”类问题基本答不对**：各份文件的施行条文写法几乎一样，都是“本法（本条例、本规定）自……起施行”，问题里点的法规名在原文里根本找不到。
- **“目的”类问题好一些**：第一条写着“为了规范社会保险关系”这样的话，和法规名的意思接近，向量检索只用原文也能答对 11 题；加上出处以后 16 题全对。
- **BM25 加了出处仍有 10 题答错**：练习 1 会拆开其中一题的分数，看它错在哪里。
- **只看第一名**：这两类问题的标准答案都只有一条，排在第一最直接。它只用来比较两种检索文字，全面的检索评测在第八章第六节。

### 1.3 两路索引

**向量这一路**用 bge-m3，对检索文字算出 1024 维向量，也就是第三章第一节的嵌入向量。它有 1024 个数，几乎都不是 0，单看哪一个数都说不出含义，合起来表示这段话的意思：意思相近的两段话，向量也相近。这种向量叫稠密向量。索引类型是 FLAT，也就是暴力检索：问题和每个向量都比一遍，用余弦相似度排序。807 条用不着近似索引（[第三章第二节](../chapter3/07_ann_index.md)）。

还要确认文字不会被截断。[第二章第二节](../chapter2/05_text_chunking.md)发现，本机 Ollama 默认设置下，bge-m3 一次最多处理 2048 个 token，多出的部分会被悄悄截掉，不会报错。第三部分实测，最长的一条检索文字是 490 个 token，离上限还远。

**BM25 这一路**用 Milvus 自带的 BM25 函数。写入时，Milvus 用分词器把 `search_text` 切成词，自动生成 `sparse` 字段，不用自己算[^1]。`sparse` 是稀疏向量：每一维对应一个词，绝大多数维是 0，只有这段文字里出现过的词才有值，记的是出现次数。它只认字面上相同的词，不管意思。在它上面建的倒排索引（`SPARSE_INVERTED_INDEX`）为每个词记下哪些记录含有它，检索时只需要看含有问题里那些词的记录。检索时直接传问题原文，Milvus 用同一个分词器把问题切成词[^1]。分词器用 jieba[^2]，和[第四章第一节](../chapter4/09_hybrid_search.md)相同，那一节逐题核对过，Milvus 的结果和手写的 BM25 一致。

两路都要建，是因为它们各有所长：向量擅长口语和同义的说法，BM25 擅长条号和原文里的措辞，融合起来两类问题都能兼顾（第四章第一节）。怎么融合是下一节的事，本节只负责把两路都建对。

### 1.4 更新：只给变了的记录算向量

法规会修改，sources.json 也会补登记新的废止信息，`laws.jsonl` 随之改变。每次都把 807 个向量全部重算，要十几秒；语料再多一些，或者用按量收费的嵌入服务，代价就更明显了。所以 `build-index` 默认增量更新。

**内容指纹**：每行存一个指纹，是写进索引的那些字段（检索文字、简称、条号、效力级别、施行日期）连同嵌入模型的名字，一起算出的 SHA-256 摘要。SHA-256 是一种摘要算法，把任意长的内容算成 64 个十六进制字符（0–9 和 a–f），内容改一个字，结果就完全不同；两段不同的内容碰巧算出同一串字符（叫作碰撞），可能性小到可以不考虑。向量由检索文字和模型决定，其余字段原样写入，所以指纹相同，写进索引的内容就完全相同，旧向量可以照用。重新运行时逐条比对：

- **指纹不同，或者是新出现的记录**：重新算向量。
- **索引里有、`laws.jsonl` 里已经没有的记录**：删掉。
- **指纹相同**：沿用旧向量。

有两个细节：

- **只算写进索引的字段**：比如只改了来源网址，索引里没有这个字段，指纹不变，不用重算。
- **模型名也算进指纹**：换了嵌入模型，所有指纹都会变，向量全部重算。不同模型算出的向量，不能放在一个索引里互相比较。

**整体重写**：最初的写法很直接，变了的记录用 upsert 覆盖，没了的用 delete 删掉。可是模拟了一次更新（删掉《全国年节及纪念日放假办法》的 8 条，再加回来）以后，2.4 节的自查报告 BM25 只剩 804/807：用自己的检索文字去查，有 3 条排不到第一名。

于是写了 [experiments/22_bm25_batches.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/project/experiments/22_bm25_batches.py) 追查原因。它在索引的副本上操作，不动 `data/project/laws.db`，也不调用嵌入模型。运行 `uv run python experiments/22_bm25_batches.py`：

```text
== 1. 写入前：用自己的检索文字去查 ==
  劳动法第四十四条：分数 -341.2，第 1 名；放假办法第一条：分数 -127.8，第 1 名

== 2. 劳动法第四十四条原样 upsert 一次；插入“测试”，文字和放假办法第一条相同 ==
  劳动法第四十四条：分数 -102.3，第 9 名
  用放假办法第一条的文字去查：测试 分数 -25.4，第 12 名；放假办法第一条 分数 -127.8，第 1 名

== 3. 手算（k1=1.5，b=0.75；Milvus Lite 返回的分数带负号）==
  统计量取全部 807 条：劳动法第四十四条 341.2，放假办法第一条 127.8
  统计量只取后写入的这两条：劳动法第四十四条 102.3，测试 25.4

== 4. 用 sync() 同步（删除 测试，整体重写）==
  劳动法第四十四条：分数 -341.2，第 1 名；放假办法第一条：分数 -127.8，第 1 名
```

- **第 2 部分**：Milvus Lite 3.2.2 返回的 BM25 分数带负号，绝对值才是 BM25 分数，数值越小越靠前（第四章第一节）。劳动法第四十四条原样再写一次，一个字没改，分数却从 341.2 掉到 102.3，名次从第 1 掉到第 9。“测试”和放假办法第一条的文字完全相同，分数却只有它的五分之一。
- **第 3 部分**：先回顾 BM25 怎么打分（第四章第一节）。问题里的每个词，在这段文字里出现得越多、在全部文字里越少见，得分越高，各个词的得分再相加。“少见”用 IDF 衡量，要用到两个统计量：一共几篇，几篇含有这个词；第三个统计量是平均每篇多长，用来给长文字打折扣。比如一个词只有一篇含有它，一共 807 篇时，它的 IDF 约 6.29；一共只有 2 篇时，只有 0.69。统计量按全部 807 条算，手算结果和建库时的分数一致；只按后写入的这两条算，手算结果和第 2 部分一致。可见建库时一次写入的 807 条共用一套统计量，之后写入的记录另算一套，只覆盖后来写进去的这些记录。实验里 upsert 和 insert 是两次调用，却共用一套，所以界线不在“每调用一次”，而在“建库时写入的”和“之后写入的”之间；更细的划分规则，本节没有深究。可以这样理解：建库时写入的记录是一组，之后写入的是另一组，每组只在组内统计；upsert 一条，等于把它挪进了新的一组。新的一组只有两篇，每个词的 IDF 都很小，分数自然就低了。
- **第 4 部分**：这是现在的做法。向量仍然只给变了的记录算，但只要有变化，就删掉整个集合，按同样的字段和索引重新建，再一次写入全部记录，只要一两秒。建库那次就是这样写入的，统计量覆盖了全部记录（第 1 部分的分数和按全部 807 条手算的一致），所以重写之后，分数和名次都恢复了。

Milvus 官方文档的描述不是这样的：写入文档时，Milvus 会更新语料级的统计量，包括每个词的文档频率和平均文档长度[^1]。Milvus Lite 3.2.2 的实际行为和文档不符。正式部署的 Milvus 是否也有这个问题，要在对应版本上实测，本节没有验证。

> 问：只是统计量不同，影响有多大？
>
> 第 2 部分已经看到，同一段文字从第 1 名掉到第 9 名、第 12 名。更麻烦的是没有任何报错：更新照常完成，检索照常返回结果，只是排序悄悄变了。要不是 2.4 节的自查，这个问题要等到回答出错才会暴露。

## 二、模块实现

索引构建写在 [modules/index_construction.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/project/modules/index_construction.py) 里，由 `main.py build-index` 调用。数据库放在 `data/project/laws.db`。Milvus Lite 的数据库其实是一个文件夹，`.gitignore` 里的 `*.db/` 已经把它排除在仓库之外。

### 2.1 一条记录写进索引的样子

```python
def search_text(record):
    # ...
    where = "".join(f" {x}" for x in (record["chapter"], record["section"]) if x)
    return f"《{record['law']}》{where}\n{record['text']}"


def to_row(record):
    # ...
    row = {"id": record["id"], "search_text": search_text(record), "short": record["short"],
           "number": record["number"], "level": record["level"], "effective": int(record["effective"].replace("-", ""))}
    content = json.dumps([config.EMBEDDING_MODEL, row], ensure_ascii=False, sort_keys=True)
    row["fingerprint"] = hashlib.sha256(content.encode("utf-8")).hexdigest()  # 嵌入模型也算在内：换了模型，向量都要重算
    return row
```

- **出处**：不分章节的法规，`where` 是空字符串，出处只有法规名。
- **指纹**：把模型名和这一行的内容转成 JSON 文本，再算 SHA-256。`sort_keys=True` 让字段按名字排序，同样的内容每次都转出同样的文本，指纹才稳定。

### 2.2 建集合

字段和第四章第一节基本相同，只是多了几个过滤用的标量字段：

```python
    schema.add_field("search_text", DataType.VARCHAR, max_length=8192, enable_analyzer=True,
                     analyzer_params={"tokenizer": "jieba"})  # 出处 + 原文；max_length 按字节算，一个汉字 3 字节
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)  # 由下面的 BM25 函数根据 search_text 生成，不用自己写
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=DIM)  # 嵌入模型对 search_text 算出的向量
    # ...
    schema.add_field("number", DataType.INT64, nullable=True)  # 条号；附录、附件和决定为空
    # ...
    schema.add_function(Function(name="bm25", function_type=FunctionType.BM25,
                                 input_field_names=["search_text"], output_field_names=["sparse"]))
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="dense", index_type="FLAT", metric_type="COSINE")  # 暴力检索（第三章第二节）
    index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
```

- **长度上限**：`max_length=8192` 按字节算。最长的检索文字 767 字，按一个汉字 3 字节算约 2300 字节，留足了余量。
- **条号可以为空**：`nullable=True`。附录、附件和决定没有条号，写入时传 `None`。
- **BM25 函数**：声明输入是 `search_text`、输出是 `sparse`，写入时只给 `search_text`，`sparse` 由 Milvus 生成。

### 2.3 同步

`sync()` 实现 1.4 节的更新办法，分六步：

1. 读出旧索引里每条记录的 id、指纹和向量；
2. 逐条比对指纹，找出要重算向量的记录和要删除的记录；
3. 没有任何变化，直接返回，不动索引；
4. 给要重算的记录算向量；
5. 删掉集合，按同样的字段和索引重新建一个；
6. 一次写入全部记录。

```python
    old = {}
    if client.has_collection(COLLECTION) and not rebuild:
        old = {r["id"]: r for r in client.query(COLLECTION, filter='id != ""', output_fields=["id", "fingerprint", "dense"])}
    rows = [to_row(r) for r in records]
    todo = [row for row in rows if old.get(row["id"], {}).get("fingerprint") != row["fingerprint"]]
    ids = {row["id"] for row in rows}
    stats = {"added": [r["id"] for r in todo if r["id"] not in old], "updated": [r["id"] for r in todo if r["id"] in old],
             "removed": [i for i in old if i not in ids], "embed_s": 0.0, "write_s": 0.0}
    if old and not todo and not stats["removed"]:
        return stats  # 没有任何变化，不动索引
    start = time.perf_counter()
    for row, vector in zip(todo, embed([row["search_text"] for row in todo])):
        row["dense"] = vector
    for row in rows:
        row.setdefault("dense", list(old.get(row["id"], {}).get("dense", [])))  # 没变的记录沿用旧向量
    stats["embed_s"], start = time.perf_counter() - start, time.perf_counter()
    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)
    create_collection(client)
    client.insert(COLLECTION, rows)  # 一次写入全部记录，BM25 的统计才是整个集合的
```

- **读出旧索引**：一次查出全部记录的 id、指纹和向量。`filter='id != ""'` 是“所有记录”的写法，id 不会是空字符串。
- **要重算的记录**：`todo` 是指纹对不上的记录，包括新出现的。新记录在 `old` 里查不到，`.get()` 得到 `None`，自然也对不上。
- **补回旧向量**：`setdefault()` 只在这一行还没有 `dense` 时才赋值。`todo` 里的行已经有新算的向量，不受影响；其余的行指纹对得上，一定在 `old` 里，取到的就是旧向量。默认值 `[]` 只是为了写法完整，实际用不到。
- **一次写入**：不变的记录也重新写一遍，用的是旧向量，不重算。
- **中途出错怎么办**：第 4 步出错（比如嵌入服务没启动），函数在删除集合之前就停下了，旧索引原样保留。第 5、6 步被打断，集合可能不在，或者是空的，重新运行一次 `build-index` 就行：`old` 为空，所有记录会重新算向量、重新写入。拿不准索引的状态时，加 `--rebuild` 全部重建。

`--rebuild` 时 `old` 为空，所有记录都当作新增，向量全部重算。`embed()` 每批送 32 段文字。第一批算完就核对向量的维数，和 `DIM` 对不上时立刻报错，不会等 807 条全部算完才发现（练习 2）。

### 2.4 自查：用自己去查自己

```python
    ids = [r["id"] for r in records]
    vectors = {r["id"]: r["dense"] for r in client.query(COLLECTION, filter='id != ""', output_fields=["id", "dense"])}
    texts = [search_text(r) for r in records]
    failed = {"dense": [], "sparse": []}
    for field, queries in (("dense", [vectors[i] for i in ids]), ("sparse", texts)):
        for k in range(0, len(ids), 100):
            hits = client.search(COLLECTION, data=queries[k:k + 100], anns_field=field, limit=1, output_fields=["id"])
            failed[field] += [(i, h[0]["id"]) for i, h in zip(ids[k:k + 100], hits) if h[0]["id"] != i]
```

- **向量这一路**：用每条记录自己的向量去查。一个向量和自己的夹角是 0，余弦相似度是 1，这是最大值；别的记录要并列第一，向量得完全相同，也就是检索文字完全相同。每条的检索文字都带着出处和条号，不会重复，所以第一名必然是自己。如果向量和 id 错了位（比如写入时少了一个，后面的全部错开），这一项马上会报出来。
- **BM25 这一路**：用每条记录自己的检索文字去查。词全都对得上，第一名应该是自己；1.4 节的问题就是这一项发现的。
- **批量查询**：每次查 100 条，两路各查 9 次，整个检查 4 秒左右。

自查通过，只说明索引建对了，不说明检索效果好。自查用的是记录自己的文字，和要找的那条一字不差；用户的问题却是另一种说法，比如“试用期公司可以随便辞退我吗？”，和条文的用词差得很远。问题能不能找到正确的条文，要靠第八章第六节的评测集来衡量。

> [本节完整代码](https://github.com/hiyishui/rag-tutorial/tree/main/code/project)

## 三、运行效果

第一次建库，或者想全部重算时，运行 `uv run python main.py build-index --rebuild`：

```text
== 1. 同步索引（全部重建）==
  新增 807 条：劳动法第一条、劳动法第二条、劳动法第三条 等
  修改 0 条
  删除 0 条
  算向量 807 条，用时 16.4 秒；写入用时 1.5 秒

== 2. 检查 ==
  索引里 807 条，laws.jsonl 里 807 条，id 完全一致：是
  最长的检索文字是最低工资规定附件二，767 字、490 个 token（本机 Ollama 的 bge-m3 一次最多处理 2048 个，超出部分会被截掉）
  用自己去查，向量这一路第一名是自己：807/807
  用自己去查，BM25 这一路第一名是自己：807/807
  检查用时 4.3 秒

== 3. 一条记录写进索引的样子：社会保险法第四十三条（另有 dense、sparse 两个向量字段）==
{
  "id": "社会保险法第四十三条",
  "search_text": "《中华人民共和国社会保险法》 第四章 工伤保险\n第四十三条　工伤职工有下列情形之一的，停止享受工伤保险待遇：\n（一）丧失享受待遇条件的；\n（二）拒不接受劳动能力鉴定的；\n（三）拒绝治疗的。",
  "short": "社会保险法",
  "number": 43,
  "level": "法律",
  "effective": 20110701,
  "fingerprint": "c06bd9fca87521dd…"
}
```

- **用时**：算向量 16 秒多，占了大头，写入只要 1.5 秒，整个命令 25 秒左右。
- **检查**：两路自查都是 807/807；最长的一条 490 个 token，不会被截断。为了量 token 数，检查时会把这一条再送去嵌入模型算一次，只多一次请求。
- **样例**：第一行就是出处。《工伤保险条例》第四十二条的原文和它一字不差，但出处是“《工伤保险条例》 第五章 工伤保险待遇”，两条的检索文字就区分开了。

再运行一次 `uv run python main.py build-index`（不加 `--rebuild`），输出节选：

```text
== 1. 同步索引（只更新变了的记录）==
  新增 0 条
  修改 0 条
  删除 0 条
  算向量 0 条，用时 0.0 秒；写入用时 0.0 秒
```

`laws.jsonl` 没变，指纹全部对得上，索引一行也没动。整个命令 5 秒左右，几乎都花在 4 秒的检查上。改了数据以后会怎样，练习 3 会模拟一次。

## 四、局限与改进

- **整体重写的代价随规模增长**：807 条写入只要一两秒。几十万条时，每次重写就慢了，那时应改用正式部署的 Milvus，先实测它的 BM25 统计量是否覆盖整个集合；也可以先在新集合里建好，再切换过去。
- **检索文字只加了法规名和章节**：让大模型为每条写一句说明（第四章第五节练习 3），留到第九章第二节，在项目的评测集上比较。
- **BM25 会被偶然相同的词带偏**：练习 1 会看到，一个碰巧出现的“开始”就能改变名次。点名法规的问题还要按法规过滤，下一节处理。
- **嵌入模型一次最多读 2048 个 token**：现在最长的记录只有 490 个。以后加入更长的记录，要先看检查里报出的最长一条。
- **jieba 会把标点也切成词**：比如问题末尾的“？”[^2]。它出现在几乎每段文字里，IDF 很小，影响有限。要去掉的话，可以给分词器加上去除标点的过滤器，但那样就和第四章第一节核对过的结果不一样了，本节没有改。

## 练习

1. **观察**：1.2 节的对照里，加了出处以后，BM25 仍把“劳动法什么时候开始施行？”排给了劳动合同法第九十七条。运行 `uv run python exercises/work_22_bm25_terms.py`，它按第四章第一节的公式，把问题里每个词给两条记录各贡献多少分拆开。看看劳动法第一百零七条输在哪里？法规名明明写进了出处，为什么没能帮它赢？（BM25 的公式见第四章第一节。）参考答案 [work_22_bm25_terms.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/project/exercises/work_22_bm25_terms.py)。

   <details>
   <summary>参考答案</summary>

   ```text
   问题分词：劳动 / 劳动法 / 什么 / 时候 / 开始 / 施行 / ？

   劳动法第一百零七条（共 32 个词；Milvus：第 2 名，分数 -8.32）
     劳动：在这条里出现 1 次，558 条记录里有它，IDF 0.37，得分 0.52
     劳动法：在这条里出现 1 次，112 条记录里有它，IDF 1.97，得分 2.79
     施行：在这条里出现 1 次，23 条记录里有它，IDF 3.54，得分 5.00
     合计 8.32

   劳动合同法第九十七条（共 178 个词；Milvus：第 1 名，分数 -11.41）
     劳动：在这条里出现 8 次，558 条记录里有它，IDF 0.37，得分 0.70
     开始：在这条里出现 1 次，3 条记录里有它，IDF 5.44，得分 3.82
     施行：在这条里出现 9 次，23 条记录里有它，IDF 3.54，得分 6.89
     合计 11.41
   ```

   - **手算和 Milvus 一致**：两条的合计都和 Milvus 返回的分数一样，说明拆开的每一项都可信。
   - **输在“开始”上**：全部记录里只有 3 条有“开始”，IDF 高达 5.44。第九十七条讲的是本法施行前订立的合同怎么过渡，恰好有一句“自本法施行后续订固定期限劳动合同时开始计算”，就靠这个词多得了 3.82 分。“施行”在这一条里出现了 9 次，但 BM25 对重复出现的词收益递减，对长文字还要打折扣（这一条 178 个词，劳动法第一百零七条只有 32 个），所以只比劳动法第一百零七条多得 1.89 分。
   - **法规名为什么帮不上忙**：出处让《劳动法》的 107 条都带上了“劳动法”这个词，所以它出现在 112 条记录里，IDF 只有 1.97。它能把范围缩小到《劳动法》，却分不出是其中哪一条。决定名次的，还是条文里的词。
   - **怎么办**：问题里写了法规名，就只在这部法规里找，第九十七条属于《劳动合同法》，会被直接排除。向量这一路同类问题答对了 17/19，两路融合也能纠正一部分。这些都是下一节的内容。

   </details>

2. **解释**：把 `.env` 里的 `EMBEDDING_MODEL` 换成 all-minilm（第三章第一节用过，384 维），直接运行 `build-index`，会发生什么？索引会不会被破坏？正确的做法是什么？为什么指纹里要算上模型名？提示：看 `sync()` 里算向量和删集合的先后顺序，以及 `embed()` 里的维数检查。

   <details>
   <summary>参考答案</summary>

   运行 `EMBEDDING_MODEL=all-minilm uv run python main.py build-index`，报错的最后一行是：

   ```text
   ValueError: all-minilm 的向量是 384 维，索引是 1024 维：请修改 DIM，再用 --rebuild 重建
   ```

   - **发生了什么**：模型名变了，807 条的指纹全部对不上，都要重算向量。第一批 32 条算完，`embed()` 发现向量是 384 维，和索引的 1024 维不符，立刻报错。
   - **索引没有被破坏**：`sync()` 先算向量、再删集合，报错时还没动索引。换回 bge-m3 再运行一次，0 处变化，自查全部通过。
   - **正确的做法**：把 `DIM` 改成 384，运行 `build-index --rebuild` 全部重建。检索时，问题的向量也必须用同一个模型来算。
   - **为什么指纹要算上模型名**：如果换的是另一个 1024 维的模型，维数检查发现不了。但不同模型的向量不能互相比较：两个模型对同一段话算出的向量，可能毫不相像。指纹里有模型名，换了模型，所有记录都会重算，不会新旧向量混在一起。

   </details>

3. **修改**：模拟一次法规更新。在 `laws.jsonl` 的副本里改三处：劳动法第四十四条的文字末尾加上“（测试）”；去掉放假办法的全部 8 条；劳动法第一条只改来源网址 `source`。用 `sync()` 同步到索引的一个副本，再恢复原样同步一次。先预测两次同步各会新增、修改、删除几条，要算几次向量，再运行 `uv run python exercises/work_22_incremental.py` 验证。提示：想想指纹由哪些字段算出，`source` 在不在其中；整体重写时，没变的记录要不要重算向量。参考答案 [work_22_incremental.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/project/exercises/work_22_incremental.py)。

   <details>
   <summary>参考答案</summary>

   ```text
   第一次同步（三处改动）：新增 0 条，修改 1 条，删除 8 条；算向量 1 条，用时 0.1 秒
     修改：劳动法第四十四条
     删除：放假办法第一条、放假办法第二条、放假办法第三条、放假办法第四条、放假办法第五条、放假办法第六条、放假办法第七条、放假办法第八条
   第二次同步（恢复原样）：新增 8 条，修改 1 条，删除 0 条；算向量 9 条，用时 0.2 秒
     新增：放假办法第一条、放假办法第二条、放假办法第三条、放假办法第四条、放假办法第五条、放假办法第六条、放假办法第七条、放假办法第八条
     修改：劳动法第四十四条
   恢复后自查：向量 807/807，BM25 807/807
   ```

   - **改 `source` 不算变化**：`source` 不写进索引，指纹不变，所以劳动法第一条不在“修改”里。
   - **只算变了的**：第一次只算 1 个向量，第二次算 9 个（加回来的 8 条和改回来的 1 条），其余 798 条沿用旧向量。
   - **自查都通过**：这正是 1.4 节那次模拟更新，最初的写法在这里只得到 BM25 804/807。现在每次都整体重写，BM25 的统计量覆盖全部记录。

   </details>

## 小结与下一节

- 索引只放检索和过滤要用的字段，全文和其余元数据以 `laws.jsonl` 为准。
- 检索文字是“出处 + 原文”。35 个点名法规的问题，向量检索从 16 题升到 33 题，BM25 从 10 题升到 25 题。
- 两路索引：bge-m3 向量用暴力检索；BM25 由 Milvus 用 jieba 分词，自动生成。
- 更新靠内容指纹：只给变了的记录算向量，换模型会全部重算。但 Milvus Lite 3.2.2 里，建库后再写入的记录另算一套 BM25 统计量，所以每次更新都整体重写、一次写入。
- 自查（用自己查自己）能发现错位和分数失真；检索效果好不好，要靠评测。

下一节在这个索引上做检索：问题里写了法规名和条号的，直接取出那一条；其余的两路检索、融合，再重排。

## 参考资料

[^1]: Milvus 文档：BM25 Function（“When a document is inserted, its raw text is first processed by an analyzer”；“At the same time, Milvus updates corpus-level statistics, including: the document frequency (DF) of each term; the average document length; posting lists that map each term to the documents containing it”）. https://milvus.io/docs/bm25-function.md
[^2]: Milvus 文档：Jieba tokenizer（“The jieba tokenizer processes Chinese text by breaking it down into its component words”；“The jieba tokenizer preserves punctuation marks as separate tokens in the output”）. https://milvus.io/docs/jieba-tokenizer.md
