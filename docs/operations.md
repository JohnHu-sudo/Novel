# 项目结构与运维规范

本文件给出 **Novel 引擎及书项目的标准目录结构和运维方式**。  
所有符合本规范的实现都应尽量遵守这里的路径和文件命名约定，便于工具与脚本复用。

## 1. 顶层结构：引擎仓库 vs 书项目

建议将“引擎代码”和“具体书项目”分开存放：

```text
Novel/                  # 引擎仓库（当前仓库）
├── novel/              # Python 包源码（可按需创建）
├── docs/               # 当前这些设计文档
└── ...                 # 其他工程文件（requirements、测试等）

workspace/              # 若干本书的工作区（位置任意）
├── 书名A/              # 书项目 A
└── 书名B/              # 书项目 B
```

- 引擎仓库负责提供 CLI 可执行文件 `novel`。
- 每一个“书项目目录”对 `novel` 命令来说都是独立的世界。

本规范后文中提到的“项目根目录”，默认指某一本书的根目录，如 `workspace/书名A/`。

## 2. 单本书项目目录结构

执行 `novel init "书名示例"` 后，项目根目录应具备以下结构：

```text
书名示例/
├── setting/               # 作品设定层
│   ├── world.md           # 世界观架构
│   ├── characters.yml     # 角色设定表（结构化）
│   ├── cheats.yml         # 金手指/外挂规则
│   └── plot_blueprint.md  # 全书剧情蓝图
├── outline/               # 卷纲与故事单元
│   ├── global-outline.md      # 全书大纲（可选）
│   ├── volume-01.md           # 第 1 卷卷纲
│   ├── volume-01-stories.yml  # 第 1 卷故事单元列表
│   ├── volume-01-chapters.yml # 第 1 卷章节节拍
│   └── ...                    # 其他卷同理
├── chapters/              # 章节正文
│   ├── 第001章 开局章节标题.md
│   ├── 第002章 ...
│   └── ...
├── .novel/                # 运行时数据与索引（由系统维护）
│   ├── state.json         # 结构化世界状态（角色/势力/时间线/金手指）
│   ├── index.db           # BM25/关键字索引
│   ├── vectors/           # 向量索引与分片
│   ├── rag_meta.json      # 索引和模型元信息
│   └── logs/              # 写作、校验、RAG 调试日志
└── .env                   # 本书专用 RAG/模型配置
```

所有 `novel ...` 命令的执行，均以当前目录为该书根目录为前提。

## 3. 写作与索引的基础流程

### 3.1 初始阶段

1. 在 `workspace/`（或任意目录）下执行：

   ```bash
   novel init "书名示例"
   cd "书名示例"
   ```

2. 执行作品设定流程：

   ```bash
   novel setting build
   novel setting sync
   ```

3. 执行卷级与故事单元规划：

   ```bash
   novel plan volumes 1-3
   novel plan stories 1-3
   novel plan chapters 1-3
   ```

此时，`setting/`、`outline/` 和 `.novel/` 已具备最小可用信息，可以开始写章节。

### 3.2 章节写作与更新

写作过程固定为：

```bash
novel write 1        # 写第 1 章
novel write 2-5      # 写第 2~5 章
```

每次 `novel write` 成功执行后，系统必须：

- 在 `chapters/` 下生成或更新对应章节文件。
- 更新 `.novel/state.json` 中的世界状态。
- 为新文本更新 `.novel/index.db` 和 `.novel/vectors/`。
- 在 `.novel/logs/` 中写入本次写作与审查的日志。

## 4. 运维与日常命令

以下命令接口由 `commands.md` 正式定义，这里描述其在运维场景下的用法。

### 4.1 索引重建

当发生以下情况时需要手动重建索引：

- 大量修改了已有章节内容。
- 替换了 Embedding 或 Rerank 模型。
- `.novel/index.db` 或 `.novel/vectors/` 损坏。

命令：

```bash
novel rag rebuild 1        # 重建第 1 章索引
novel rag rebuild 1-10     # 重建第 1-10 章索引
novel rag rebuild all      # 全量重建所有章节与设定索引
```

执行后，`rag_meta.json` 中的版本信息也应随之更新。

### 4.2 索引统计与健康检查

查看当前索引与配置状态：

```bash
novel rag stats
```

应至少输出：

- 已索引章节数。
- 文档片段总数。
- Embedding/Rerank 模型名称与维度。
- 最近一次重建时间。

综合健康检查：

```bash
novel status
novel status --focus rag
novel status --focus story
```

健康检查应包含但不限于：

- `chapters/` 目录中的章节数量与索引中的章节数量是否一致。
- `.novel/state.json` 是否完整、可解析。
- 是否存在异常大/小的章节文件。

### 4.3 日志管理

`.novel/logs/` 建议采用如下结构：

```text
.novel/logs/
├── write/        # 每次 novel write 的过程日志（包含小上下文摘要）
├── review/       # 六维审查报告（Markdown/JSON）
└── rag/          # RAG 调用与错误日志
```

典型使用方式：

- 章节质量不佳时，先查看 `review/` 下对应章节的审查报告。
- 设定冲突或时间线问题时，查看 `write/` 和 `rag/` 中的上下文与命中记录。

### 4.4 备份与恢复

**推荐的最小备份集合：**

- `setting/`
- `outline/`
- `chapters/`
- `.novel/state.json`
- `.env` 与（若存在）`config.yml`

`.novel/index.db` 和 `.novel/vectors/` 可以通过 `novel rag rebuild all` 重建，一般无需纳入备份。

**恢复流程：**

1. 在新环境创建书项目根目录，并从备份中恢复上述文件与目录。
2. 在书项目根目录执行：

   ```bash
   novel rag rebuild all
   novel rag stats
   novel status
   ```

3. 确认健康检查无严重错误后再继续写作。

## 5. 多环境与部署

对于需要在服务器上长期运行的场景（如每日定时写作或批量审查），推荐：

- 使用环境变量 `NOVEL_ENV` 区分环境：

  ```bash
  NOVEL_ENV=dev   # 本地开发
  NOVEL_ENV=stage # 测试环境
  NOVEL_ENV=prod  # 生产连载环境
  ```

- 在不同环境中设置不同的：
  - 模型地址和密钥。
  - 并发与速率限制。
  - 日志级别（DEBUG/INFO/WARN）。

无论环境如何，项目目录结构与 CLI 行为应保持一致。

## 6. 故障处理建议

### 6.1 RAG 服务不可用

典型现象：

- 写作命令或查询命令频繁报网络错误或超时。

处理：

- 确认 `.env` 中的 URL 与密钥是否正确。
- 如短时间内无法恢复远程服务：
  - 将 RAG 策略切换为 `bm25`（或在配置中禁用 Embedding）。
  - 继续写作，但注意质量可能稍降。

### 6.2 索引与章节不一致

现象：

- `novel status` 报告存在“未索引章节”或“幽灵章节”。

处理：

1. 使用 `novel rag stats` 或专门子命令列出具体问题章节。
2. 对缺失章节执行：

   ```bash
   novel rag rebuild <章节范围>
   ```

3. 对已删除的章节，执行：

   ```bash
   novel rag gc
   ```

   `gc` 的行为是清理索引中已无对应正文文件的条目。

### 6.3 `state.json` 损坏

现象：

- 加载 `.novel/state.json` 时 JSON 解析失败或必需字段缺失。

处理：

- 如果有备份，优先从最近一次备份恢复。
- 否则：
  - 手动修复明显错误（如结尾少了 `}`）。
  - 重新执行：

    ```bash
    novel setting sync
    novel rag rebuild all
    ```

  - 并检查 `novel status` 报告。

## 7. 小结

- **引擎仓库** 提供统一 CLI 和 RAG/校验逻辑。
- **书项目目录** 严格按 `setting/`、`outline/`、`chapters/`、`.novel/` 的结构组织。
- 所有读写和运维操作都围绕这套结构展开，确保：
  - 写作者/编辑只需关注设定与正文。
  - 工具与脚本可以在不同项目之间复用，不需要为每本书额外写一次“工程 glue 代码”。

# 项目结构与运维实践

本文件描述在 **不依赖任何特定 IDE/插件** 的前提下，一个基于 Python+RAG 的多层级网文项目应该如何组织目录、如何运维与恢复。  
建议先阅读根目录 `README.md` 与 `architecture.md`，再回到这里看具体落地。

## 1. 推荐项目组织方式

建议将“引擎代码仓库”和“具体书项目”分开管理：

```text
Novel/                  # 本仓库：引擎与文档
├── novel/              # 未来的 Python 包源码（可按需创建）
├── docs/               # 架构与设计文档（当前目录）
└── ...

workspace/
├── 书名A/              # 书项目 A
└── 书名B/              # 书项目 B
```

- 在 `Novel/` 中开发和安装引擎，比如使用 `pip install -e .`。
- 在 `workspace/书名A/` 下运行 `novel init`、`novel setting build`、`novel write` 等命令。

如果你只写一本书，也可以直接在本仓库下创建：

```text
Novel/
├── novel/
├── docs/
└── 书名示例/           # 单本书项目根目录
```

下文中的“项目根目录”都是指某一本具体书的目录（如 `书名示例/`）。

## 2. 单本书项目目录结构

推荐结构如下：

```text
书名示例/
├── setting/               # 作品设定层
│   ├── world.md           # 世界观架构
│   ├── characters.yml     # 角色设定表（结构化）
│   ├── cheats.yml         # 金手指/外挂的规则与限制
│   └── plot_blueprint.md  # 从开局到终局的剧情蓝图
├── outline/               # 卷级规划与故事单元层
│   ├── global-outline.md  # 全书大纲（可选）
│   ├── volume-01.md       # 第 1 卷卷纲
│   ├── volume-01-stories.yml  # 第 1 卷故事单元列表
│   ├── volume-01-chapters.yml # 第 1 卷章节节拍（可选）
│   └── ...
├── chapters/              # 章节正文
│   ├── 第001章 xxx.md
│   ├── 第002章 xxx.md
│   └── ...
├── .novel/                # 运行时数据与索引（系统维护）
│   ├── state.json         # 结构化状态（角色/势力/时间线/金手指）
│   ├── index.db           # 关键词/BM25 索引
│   ├── vectors/           # 向量索引与分片
│   ├── rag_meta.json      # RAG 配置与索引元信息
│   └── logs/              # 写作与审查日志
└── .env                   # 本书专用 RAG/模型配置
```

`novel init "书名示例"` 命令可以负责创建上述目录与空白文件的初始版本。

## 3. 核心运维任务

> 下文命令名称参考 `commands.md` 中的设计，你可以按需要将其实现为 `novel` 的子命令或独立脚本。

### 3.1 索引重建

当改动较大（例如替换 Embedding 模型、批量修改章节或设定）时，需要重建 RAG 索引。

```bash
novel rag rebuild 1           # 重建第 1 章索引
novel rag rebuild 1-10        # 重建第 1~10 章索引
novel rag rebuild all         # 全量重建
```

建议行为：

- 对指定章节文本重新切片。
- 为每个片段计算 Embedding 写入 `.novel/vectors/`。
- 更新 `.novel/index.db` 中对应条目。

### 3.2 索引统计与健康检查

```bash
novel rag stats
```

可输出信息示例：

- 已索引章节数与文档片段数。
- 当前使用的 Embedding/Rerank 模型配置。
- 各索引文件大小与最近更新时间。

可在此基础上扩展综合健康检查命令：

```bash
novel status                # 通用健康报告
novel status --focus rag    # 仅检查 RAG/索引相关
novel status --focus story  # 检查设定/大纲/进度相关
```

检查内容包括：

- `chapters/` 与 `.novel/index.db` 中的章节数量是否一致。
- `.novel/state.json` 是否能成功解析，关键字段是否缺失。
- 是否存在极短或极长章节，需要人工关注。

### 3.3 日志与审查报告

建议在 `.novel/logs/` 下划分子目录：

```text
.novel/logs/
├── write/       # 每次 novel write 的过程日志与错误栈
├── review/      # 六维审查报告（JSON/Markdown）
└── rag/         # RAG 调试日志（可脱敏）
```

典型用法：

- 当某一章读起来“怪怪的”时，先看该章的审查报告和 RAG 命中记录。
- 调整 RAG 配置或模型后，对比前后两次审查结果。

### 3.4 备份与恢复

**最小备份集合** 建议包括：

- `setting/`：世界观、角色、金手指与剧情蓝图。
- `outline/`：总纲、卷纲、故事单元与章节节拍。
- `chapters/`：正文。
- `.novel/state.json`：结构化状态（推荐）。
- `.env` / `config.yml`：RAG 与模型配置。

> `.novel/index.db` 与 `.novel/vectors/` 理论上可通过重建恢复，不一定强制备份。

恢复步骤示例：

1. 恢复上述目录与文件到新环境。
2. 在项目根目录执行：

   ```bash
   novel rag rebuild all
   novel rag stats
   ```

3. 使用 `novel status` 检查整体健康状态。

### 3.5 多环境部署

如果需要在服务器上长期运行写作任务，可以区分环境：

- 开发（DEV）：本地测试与迭代。
- 测试（STAGE）：验证配置/模型/流程。
- 生产（PROD）：真实长期连载项目。

通过环境变量或 `.env` 中的键控制：

```bash
NOVEL_ENV=prod EMBED_BASE_URL=... EMBED_API_KEY=... novel write 1
```

不同环境可以使用不同的模型/并发限制/日志级别等。

## 4. 故障场景与处理建议

### 4.1 RAG 服务不可用

现象：

- 写作或查询时，Embedding/Rerank 请求频繁超时或报错。

处理建议：

- 在实现中保证写作链路能自动退化：
  - 无 Embedding → 退化为纯 BM25。
  - BM25 也不可用 → 退化为基于设定与大纲的写作（不依赖历史章节检索）。
- 将错误详细记录到 `.novel/logs/rag/`，以便后续排查。

### 4.2 索引与章节不一致

现象：

- `novel status` 显示存在未索引章节或“幽灵章节”。

处理步骤：

1. 使用 `novel rag stats` 或自定义命令列出具体异常章节。
2. 对未索引章节执行：

   ```bash
   novel rag rebuild <章节号或范围>
   ```

3. 对已删除或重命名的章节，在实现中提供清理命令：

   ```bash
   novel rag gc
   ```

### 4.3 状态文件损坏（`.novel/state.json`）

现象：

- 程序在加载状态文件时报 JSON 解析错误或关键字段缺失。

处理建议：

- 在实现中引入：
  - **版本号字段**：如 `version: 1`，为未来演进留出空间。
  - **Schema 校验**：对关键字段进行类型和必填校验。
- 对轻微损坏（如部分字段为 `null`）：
  - 尽量自动修复或使用默认值。
- 对严重损坏：
  - 从最近一次备份中恢复 `state.json`。
  - 或提供“重建状态但保留正文”的选项（需提醒风险）。

## 5. 与其他文档的关系

- 与 `architecture.md`：
  - 本文档解决“**文件和数据放在哪**、**出问题了怎么救火**”。
  - 架构文档解决“**系统如何思考和写作**”。
- 与 `rag-and-config.md`：
  - 那里定义了 RAG 的策略与配置。
  - 这里定义了索引文件应该放在哪、如何重建与监控。
- 与 `commands.md`：
  - 那里定义所有命令的接口与语义。
  - 这里给出这些命令在日常运维中的实际使用方式与组合套路。

你可以把本文件理解为：  
**“这本书是一棵很高的树，前面的文档讲树怎么长，本文档讲花盆怎么摆、怎么浇水、出虫子怎么治。”**

