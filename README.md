# hybrid-memory-retriever

面向 Agent 的零依赖混合长期记忆检索器：融合 BM25 字面相关性、时间衰减、重要性标注、访问频率四路信号，用 RRF 排序融合，按 token 预算裁剪出可直接注入 prompt 的上下文。

## 1. 项目介绍

LLM Agent 的长期记忆不是「把历史全塞进上下文」，而是一个检索问题：需要在有限的 token 预算里，挑出与当前查询最相关、最新鲜、最重要的记忆。本项目的灵感来自以下真实开源项目，但完全独立重写，不复制其代码：

- MemTensor/MemOS — https://github.com/MemTensor/MemOS （自演化记忆操作系统、混合检索、token 节省）
- memvid/memvid — https://github.com/memvid/memvid （单文件记忆层、离线检索）
- aiming-lab/SimpleMem — https://github.com/aiming-lab/SimpleMem （终身记忆、ICML'26）

解决的问题：把「相关性 / 新鲜度 / 重要性 / 使用频率」四种常常互相冲突的信号，用一个无需训练、无需向量库、无需归一化的机制统一排序，并在预算内自动裁剪。

## 2. 核心架构

```
MemoryItem / MemoryStore     数据模型 + 增删改查 + JSON 持久化
        │
        ├─ BM25Index         字面相关性（支持中文单字 token）
        ├─ RecencyScorer     时间衰减（可配半衰期）
        ├─ ImportanceScorer  人工/上游标注的重要性
        └─ FrequencyScorer   log 归一化的访问频率
        │
   ranks_from_scores()        各路独立降序排名
        │
   reciprocal_rank_fusion()   RRF: score = Σ 1/(k+rank)
        │
   HybridRetriever.retrieve() 加权融合 + BM25 过滤 + top_k + token 预算
        │
   build_context()            拼装成 prompt 就绪文本
```

关键设计：采用 RRF 而非加权求和，因为四路分数量纲不同（BM25 无上界、recency 在 0~1、frequency 对数化），直接求和需要脆弱的归一化；RRF 只用名次，天然免疫量纲问题。中文检索的历史踩坑是分词正则必须写成 `[a-z0-9]+|[\u4e00-\u9fff]`，否则中文记忆完全召回不到。

## 3. 目录结构

```
hybrid-memory-retriever/
├── src/hybrid_memory.py        # 核心实现（431 行，库 + demo）
├── tests/
│   ├── test_hybrid_memory.py   # 20 项 unittest 断言
│   └── make_screenshots.py     # 中文截图生成脚本
├── screenshots/
│   ├── 01-demo.png             # Demo 实跑输出
│   └── 02-tests.png            # unittest 验证输出
├── README.md
└── .gitignore
```

## 4. 运行过程（真实实测输出）

环境：Windows + Python 3.13，纯标准库。

```bash
$ python -m unittest discover -s tests
....................
----------------------------------------------------------------------
Ran 20 tests in 0.001s

OK
```

```bash
$ python src/hybrid_memory.py
============================================================
Hybrid Memory Retriever Demo
============================================================
仓库统计: {'count': 6, 'avg_importance': 0.775, 'total_access': 12}

>>> 查询: 中文 交流 偏好
  - m1 score=0.0508 bm25#1 :: 用户偏好用中文交流, 说话直接高效, 不喜欢客套话。

>>> 查询: 截图 字体 中文
  - m5 score=0.0508 bm25#1 :: 截图渲染必须用微软雅黑字体, 否则中文显示为方块。

>>> 拼装的上下文(prompt 就绪):
[长期记忆]
1. [project, pitfall] 截图渲染必须用微软雅黑字体, 否则中文显示为方块。

>>> JSON 持久化往返:
  载入条目数: 6
```

截图生成：

```bash
$ "C:/Users/mayuzhou/.workbuddy/binaries/python/envs/default/Scripts/python.exe" tests/make_screenshots.py
saved 01-demo.png, lines: 25
saved 02-tests.png, rc: 0
```

## 5. 截图说明

- `screenshots/01-demo.png`：真实运行 `src/hybrid_memory.py` 的完整输出，展示三次查询的融合排序结果与 prompt 上下文拼装。
- `screenshots/02-tests.png`：真实运行 `python -m unittest discover -s tests` 的终端输出，20 项断言全部通过。
- 两张截图均用 `C:/Windows/Fonts/msyh.ttc`（微软雅黑）渲染中文，避免方块字。

## 6. 与参考项目的差距

- MemOS 有真正的向量检索、演化总结与跨任务技能复用；本项目聚焦确定性、可解释的四路信号融合，不含 embedding，召回语义能力弱于 MemOS，但完全离线、零依赖、结果可复现。
- memvid 用单文件 + 近似最近邻实现大规模记忆；本项目是内存仓库 + BM25，规模上只适合中小记忆库，但代码透明、易于教学与改造。
- SimpleMem 面向多模态终身记忆；本项目仅处理文本。
- 未来可加：真正的稠密向量通道、记忆冲突消解、基于反馈的权重自学习。

## 许可

MIT License.
