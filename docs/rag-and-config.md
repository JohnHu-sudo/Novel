# RAG 与“小上下文”规范

本文件给出 **Novel 引擎固定采用的 RAG 架构与配置规则**，并定义“小上下文”输入结构。  
实现可以在模型选择和底层库上自由发挥，但必须遵守这里的行为约束与文件约定。

## 1. 总体架构

系统在三个场景调用 RAG：

1. 章节写作前：为当前章节构建“小上下文”。
2. 章节写作后：为新文本建立索引。
3. 查询与校验：在 `novel query`、`novel review`、`novel validate` 中检索相关片段。

统一的逻辑管线为：

```text
查询 → QueryRouter(strategy=auto)
     ├→ 向量检索（vector）
     ├→ 关键词检索（bm25）
     ├→ 混合检索（hybrid）
     └→ 图检索（graph_hybrid，可选）
          ↓
     结果融合（如 RRF）
          ↓
        Rerank
          ↓
       Top-K 片段
          ↓
  小上下文构建与压缩
```

`strategy=auto` 为默认策略，其他策略可以在实现中扩展，但不得移除。

## 2. 配置来源与加载顺序

系统固定按如下顺序加载配置（后者只能在前者缺失时生效）：

1. 进程环境变量。
2. 书项目根目录下的 `.env`。
3. 用户主目录下的 `~/.novel/config.env` 或 `~/.novel/config.yml`。

### 2.1 `.env` 必要字段

系统默认假定以下环境变量存在或为空（为空时采用降级策略）：

```bash
EMBED_BASE_URL=
EMBED_MODEL=
EMBED_API_KEY=

RERANK_BASE_URL=
RERANK_MODEL=
RERANK_API_KEY=
```

- 若 `EMBED_BASE_URL` 或 `EMBED_MODEL` 为空，视为“无向量服务”，只允许 BM25 检索。
- 若 `EMBED_BASE_URL` 存在但 `EMBED_API_KEY` 为空，具体是否可以调用由实现决定，但应显式给出错误或警告。
- 若 `RERANK_BASE_URL` 或 `RERANK_MODEL` 为空，则视为“无 Rerank 服务”，直接使用融合分数作为最终排序。

### 2.2 结构化配置文件

如果存在 `config.yml`，应按如下键读取 RAG 相关配置：

```yaml
rag:
  strategy: auto            # auto / vector / bm25 / hybrid / graph_hybrid
  top_k: 12
  bm25:
    index_path: .novel/index.db
  vector:
    index_path: .novel/vectors
    dim: 1024
  graph:
    enabled: false

embedding:
  base_url: ${EMBED_BASE_URL}
  model: ${EMBED_MODEL}
  api_key: ${EMBED_API_KEY}

rerank:
  base_url: ${RERANK_BASE_URL}
  model: ${RERANK_MODEL}
  api_key: ${RERANK_API_KEY}
```

`${...}` 占位符在加载阶段由环境变量替换。

## 3. 文件与目录约定

所有书项目的 RAG 相关文件必须放在项目根目录下的 `.novel/` 中：

```text
.novel/
├── state.json          # 结构化世界状态（见 architecture.md）
├── index.db            # 文本与元数据的 BM25/倒排索引
├── vectors/            # 向量索引与分片
└── rag_meta.json       # 当前索引的配置与版本信息
```

`rag_meta.json` 至少包含：

- 索引版本号。
- Embedding 模型名称与维度。
- Rerank 模型名称。
- 最近一次全量重建时间。

## 4. “小上下文”结构

系统所有与“写章节”相关的大模型调用，必须使用如下结构组织输入，而不是直接拼接大量原文：

1. **整体背景摘要（Background）**
   - 来源：
     - `setting/world.md`
     - `setting/plot_blueprint.md`
   - 作用：
     - 告诉模型这是一个怎样的世界、当前处在哪个大阶段。

2. **当前卷/故事单元摘要（Volume & Story Unit）**
   - 来源：
     - `outline/volume-XX.md`
     - `outline/volume-XX-stories.yml`
     - （可选）`outline/volume-XX-chapters.yml`
   - 作用：
     - 说明当前在第几卷、第几个故事单元、该单元已经发生了什么。

3. **相关角色关系与状态（Characters & State）**
   - 来源：
     - `setting/characters.yml`
     - `.novel/state.json`
   - 作用：
     - 列出本章将出场的角色、他们的当前立场/关系/实力/情绪、与金手指相关的暴露程度等。

4. **本章目标与下一步发展（Chapter Goal & Next Step）**
   - 来源：
     - `outline/volume-XX-chapters.yml`（如有）
     - 自动从故事单元状态推导的“下一步必须推进的节点”
   - 作用：
     - 明确模型本章要完成什么，以及下一章需要的铺垫。

实现时可以使用任意 Prompt 模板，但必须保证这四块信息在结构上是清晰分隔的，便于后续调试和修改。

## 5. 索引写入与重建

### 5.1 写入时机

系统必须在以下时机更新 RAG 索引：

- 执行 `novel setting sync` 后：
  - 对 `setting/` 中的关键文档做向量化与关键词索引。
- 执行 `novel write` 并成功落盘后：
  - 对新章节文本按段落/小节切分，写入索引。

### 5.2 索引重建命令

运维命令由 `operations.md` 定义，最少包含：

```bash
novel rag rebuild 1        # 重建第 1 章相关索引
novel rag rebuild 1-10     # 重建 1-10 章
novel rag rebuild all      # 从零重建所有章节与设定索引
novel rag stats            # 查看索引规模与当前配置概要
```

这些命令的具体实现可以挂在 CLI 主程序上或单独脚本中，但行为必须等价。

## 6. 检索策略与降级规则

### 6.1 策略：`auto`

默认模式 `auto` 的行为如下：

1. 若向量服务可用：
   - 同时执行向量检索与 BM25 检索。
   - 使用 RRF（或等效算法）融合两个结果。
   - 若 Rerank 服务可用，则对融合结果再排序。
2. 若向量服务不可用：
   - 仅执行 BM25 检索。

### 6.2 其他策略

- `vector`：只使用向量检索（用于 Embedding 质量测试）。
- `bm25`：只使用关键词检索（在 Embedding 无法使用时可强制指定）。
- `hybrid`：固定执行向量+BM25 融合（与 `auto` 的区别在于不做智能选择）。
- `graph_hybrid`：在实现了图索引的前提下可启用，用法见下。

### 6.3 图混合：`graph_hybrid`（可选）

如果实现了图索引（以角色/势力/事件/章节为节点），`graph_hybrid` 策略必须：

1. 在图上先根据查询语义选出一小片子图（相关节点）。
2. 在这些节点关联的文本上做向量检索与 BM25。
3. 按与 `hybrid` 相同的方式融合结果。

未实现图索引时，可以在配置中将 `graph.enabled` 设为 `false`，此时 `graph_hybrid` 等同于 `hybrid` 或直接报错。

## 7. 本地与远程后端

本规范不强制要求使用哪家服务，但约定以下行为：

- 若使用本地 Embedding/Rerank 模型：
  - 应在 `.env` 或 `config.yml` 中以清晰方式标明模型名称与路径。
  - 在 `rag_meta.json` 中记录模型标识。
- 若使用远程服务：
  - `.env` 中必须包含访问所需的 URL 与密钥。
  - 发生网络错误时，写入 `.novel/logs/` 日志，并遵循降级规则（如退回 BM25）。

## 8. 调试与日志

所有 RAG 调用应在 `.novel/logs/` 下留下足够的调试信息，至少包括：

- 查询摘要（可做脱敏处理）。
- 命中片段的 ID/路径与得分。
- Rerank 前后 Top-K 列表区别（如有）。

日志格式和粒度可以按实现需要调整，但建议优先使用结构化格式（JSON 或 YAML），方便后续分析。

关于 `.novel/` 的整体组织方式与运维命令用法，参见 `operations.md`。  
关于“小上下文”在章节写作链路中的具体流程，参见 `architecture.md` 与 `commands.md` 中的 `novel write` 描述。

