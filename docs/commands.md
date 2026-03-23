# CLI 命令规范（正式版）

> Status note: `novel dashboard` is reserved for a future read-only UI. In the current release, the command exists but is not implemented and returns a not-implemented message.


本文件定义 **Novel 多层级网文引擎** 的命令行接口规范。  
所有实现必须提供文中列出的命令及其语义；参数可以在细节上扩展，但不能改变已有参数的含义。

命令统一前缀为：

- 可执行文件：`novel`
- 或模块方式：`python -m novel`（行为等价）

以下写法默认使用 `novel`。

## 0. 命令一览

| 命令 | 层级 | 说明 |
|------|------|------|
| `novel init` | 全局 | 初始化单本书的项目目录 |
| `novel setting build` | 作品设定层 | 生成/更新世界观、角色、金手指、剧情蓝图 |
| `novel setting sync` | 作品设定层 | 将 `setting/` 同步到 `.novel/state.json` 和 RAG 索引 |
| `novel plan volumes` | 卷级规划层 | 为一组卷生成卷纲 |
| `novel plan stories` | 故事单元层 | 为一组卷生成故事单元列表 |
| `novel plan chapters` | 章节规划层 | 为一组卷生成章节节拍 |
| `novel write` | 章节写作层 | 按多层级结构写章节正文并更新数据 |
| `novel validate setting` | 校验层 | 校验作品设定的完备性与自洽性 |
| `novel validate outline` | 校验层 | 校验卷纲与故事单元的一致性 |
| `novel validate consistency` | 校验层 | 校验指定章节范围内的设定与时间线一致性 |
| `novel review` | 校验层 | 对指定章节范围进行六维质量审查 |
| `novel query` | 查询层 | 查询角色/伏笔/设定/时间线等运行时信息 |
| `novel resume` | 辅助 | 恢复最近一次未完成的写作或审查任务 |
| `novel dashboard` | 可视化 | 启动只读 Web 面板（可选实现，但接口预留） |

以下所有命令都假定当前工作目录是某一本书的项目根目录（见 `operations.md`）。

---

## 1）`novel init`

**用途**：创建单本书项目目录。

```bash
novel init "书名示例"
```

固定行为：

1. 在当前目录下创建子目录 `书名示例/`。
2. 在该目录内创建基础结构：

```text
书名示例/
├── setting/
├── outline/
├── chapters/
├── .novel/
└── .env
```

3. 在 `setting/`、`outline/`、`chapters/`、`.novel/` 内写入最小占位文件（可为空骨架）。

可选参数：

- `--force`：目标目录已存在时允许覆盖空目录或只包含占位文件的目录。

---

## 2）作品设定层

### 2.1 `novel setting build`

**用途**：生成或更新作品设定文件。

```bash
novel setting build
```

固定读写：

- 读取：无或已有 `setting/` 下的文件。
- 写入：
  - `setting/world.md`
  - `setting/characters.yml`
  - `setting/cheats.yml`
  - `setting/plot_blueprint.md`

实现要求：

- 如果文件不存在，创建包含问题引导或空结构的初始版本。
- 如果已存在，可根据当前内容做增量补全或重构（具体策略由实现决定，但不得删除作者原始内容）。

### 2.2 `novel setting sync`

**用途**：将设定文件同步到运行时状态与索引。

```bash
novel setting sync
``>

固定读写：

- 读取：
  - `setting/world.md`
  - `setting/characters.yml`
  - `setting/cheats.yml`
  - `setting/plot_blueprint.md`
- 写入：
  - `.novel/state.json`
  - `.novel/index.db`
  - `.novel/vectors/`

实现要求：

- `state.json` 中必须包含角色、势力、时间线与金手指字段。
- 索引更新策略由 `rag-and-config.md` 中的规范决定。

---

## 3）卷级与故事单元规划层

### 3.1 `novel plan volumes`

**用途**：为一组卷生成卷纲。

```bash
novel plan volumes 1
novel plan volumes 1-3
```

范围规则：

- 单个数字：`N`
- 区间：`A-B`（闭区间）

固定读写：

- 读取：
  - `setting/` 下全部文件。
- 写入：
  - `outline/volume-XX.md`（XX 为两位或三位卷号，如 `01`、`02`）。

每个卷纲文件必须包含：

- 本卷起点（主角状态）。
- 本卷主线问题。
- 关键事件列表。
- 本卷预期卷终态。

### 3.2 `novel plan stories`

**用途**：为一组卷生成故事单元列表。

```bash
novel plan stories 1
novel plan stories 1-3
```

固定读写：

- 读取：
  - `setting/` 下全部文件。
  - 对应卷的 `outline/volume-XX.md`。
- 写入：
  - `outline/volume-XX-stories.yml`

`volume-XX-stories.yml` 中每个单元必须包含：

- `id`：唯一标识。
- `type`：单元类型（如 `副本`、`任务`、`宫斗局` 等）。
- `goal`：该单元要完成的目标。
- `conflicts`：主要冲突。
- `estimate_chapters`：预估章节数。
- `strands`：Quest/Fire/Constellation 预期比例。

### 3.3 `novel plan chapters`

**用途**：为一组卷生成章节节拍。

```bash
novel plan chapters 1
novel plan chapters 1-2
``>

固定读写：

- 读取：
  - `outline/volume-XX-stories.yml`
- 写入：
  - `outline/volume-XX-chapters.yml`

章节节拍中每一章至少包含：

- `chapter`：章节号。
- `story_unit_id`：所属故事单元。
- `goal`：本章必须推进到什么程度。
- `strand`：该章主 Strand。

---

## 4）章节写作层：`novel write`

**用途**：在多层级结构约束下，为指定章节生成和修订正文。

```bash
novel write 1
novel write 10-12
```

范围规则与上文一致。

固定读写：

- 读取：
  - `setting/` 下全部文件。
  - `outline/volume-*.md`、`volume-*-stories.yml`、`volume-*-chapters.yml`。
  - `chapters/` 中历史章节。
  - `.novel/state.json` 与 RAG 索引。
- 写入：
  - `chapters/第XXX章 *.md`。
  - `.novel/state.json`。
  - `.novel/index.db` 与 `.novel/vectors/`。
  - `.novel/logs/` 中的写作与审查日志。

行为要求：

- 写作时组装“小上下文”结构（见 `rag-and-config.md`），并以此作为唯一的 Prompt 入口。
- 写作完成后必须调用六维审查器，至少生成一份 Markdown 审查报告。

可选参数（语义固定，但实现可选择支持与否）：

- `--fast`：跳过部分次要审查维度，加快生成速度。
- `--minimal`：只做一致性与基本逻辑检查。
- `--dry-run`：不写入任何文件，只在终端输出候选正文与审查摘要。

---

## 5）校验层命令

### 5.1 `novel validate setting`

**用途**：校验作品设定是否完备、自洽。

```bash
novel validate setting
```

读取：

- `setting/world.md`
- `setting/characters.yml`
- `setting/cheats.yml`
- `setting/plot_blueprint.md`

输出：

- 在终端输出汇总结果。
- 可选写入 `.novel/logs/validate-setting-*.md`。

### 5.2 `novel validate outline`

```bash
novel validate outline
```

检查内容包括但不限于：

- 是否存在卷纲中提到但未出现在任何故事单元中的关键事件。
- 故事单元是否覆盖了卷纲的主线问题。

### 5.3 `novel validate consistency <范围>`

```bash
novel validate consistency 1-50
```

检查：

- 人物能力/身份是否在范围内前后冲突。
- 金手指使用是否违背 `setting/cheats.yml` 中的规则。
- 时间线是否自洽。

---

## 6）质量审查：`novel review`

**用途**：对章节进行六维审查。

```bash
novel review 1-10
novel review 45
```

行为要求：

- 调用六个 Checker，输出统一结构的报告。
- 报告必须至少提供 Markdown 形式，并保存到 `.novel/logs/review-*.md`。

可选参数：

- `--focus <checker>`：仅单独运行某一维度（如 `pacing`、`consistency` 等）。

---

## 7）运行时查询：`novel query`

**用途**：查询当前世界的状态或历史信息。

```bash
novel query "主角当前和哪些人结仇"
novel query "卷三还没兑现的伏笔"
```

固定读写：

- 读取：
  - `.novel/state.json`
  - `.novel/index.db` 与 `.novel/vectors/`
- 不直接写入任何业务文件，只写调试日志。

返回形式由实现决定，但应尽量结构化，便于人工阅读与二次分析。

---

## 8）任务恢复：`novel resume`

**用途**：在写作或审查中断后恢复现场。

```bash
novel resume
```

行为要求：

- 扫描 `.novel/logs/` 中最新的未完成任务记录。
- 告诉用户：
  - 上次在做什么（写第几章 / 审查哪段范围）。
  - 当前已完成到哪个阶段。
- 然后继续执行剩余步骤，或按用户选择重新开始。

---

## 9）可视化面板：`novel dashboard`

**用途**：以只读方式查看项目状态。

```bash
novel dashboard
```

规范层面只要求：

- 命令存在。
- 启动后能在本机某个端口提供 Web UI。

具体实现（技术栈、端口、界面细节）由开发者自行决定，但应至少展示：

- 卷/故事单元/章节树状结构与完成度。
- 主要角色与势力关系示意。
- 节奏与 Strand 分布概览。
- 最近一次质量审查的总体结果。

# 命令行接口设计（多层级创作版）

> 本文档给出的是围绕“作品设定 → 卷纲 → 故事单元 → 章节写作 → 校验”的 **CLI 设计规范**。  
> 实现时，你可以选择：
> - 提供一个可执行文件：`novel`
> - 或使用模块入口：`python -m novel ...`

下文统一以 `novel` 作为命令前缀进行描述。

## 总览

| 命令 | 所在层级 | 作用 |
|------|----------|------|
| `novel init` | 全局 | 初始化单本书的目录结构与基础文件 |
| `novel setting ...` | 作品设定层 | 生成/更新世界观、角色、金手指、剧情蓝图等 |
| `novel plan volumes` | 卷级规划层 | 为若干卷生成卷纲与卷终态 |
| `novel plan stories` | 故事单元层 | 将某卷拆成故事单元并估算章节数 |
| `novel plan chapters` | 章节规划层 | 可选：生成更细的章节级节拍 |
| `novel write` | 章节写作层 | 按上层结构写指定章节（或章节段） |
| `novel validate ...` | 校验层 | 校验设定/卷纲/故事单元/正文的一致性与完整性 |
| `novel review` | 校验层 | 对已写章节做六维质量审查 |
| `novel query` | 查询层 | 查询角色/伏笔/设定/时间线等运行时信息 |
| `novel resume` | 辅助 | 恢复最近一次未完成的写作或审查任务 |
| `novel dashboard` | 可视化 | 启动只读 Web 面板，查看项目状态 |

> 所有命令都默认在“**某本书的项目根目录**”下执行，即包含 `setting/`、`outline/`、`chapters/`、`.novel/` 等子目录的路径。

---

## 1）`novel init`

**用途**：为一本书初始化项目目录与基础配置。

```bash
novel init "书名示例"
```

预期行为：

- 在当前工作目录下创建 `书名示例/` 目录。
- 目录内结构示例（详细见 `operations.md`）：

```text
书名示例/
├── setting/
├── outline/
├── chapters/
└── .novel/
```

可选参数示例：

- `--template <path>`：从指定模板目录复制初始设定/大纲文件。
- `--force`：目标目录已存在时允许覆盖部分文件（谨慎使用）。

---

## 2）作品设定层：`novel setting ...`

### 2.1 `novel setting build`

**用途**：生成或完善本书的结构化作品设定。

```bash
novel setting build
```

建议行为：

- 引导用户（或基于现有草稿）生成：
  - `setting/world.md`：世界观架构。
  - `setting/characters.yml`：角色设定表。
  - `setting/cheats.yml`：金手指规则。
  - `setting/plot_blueprint.md`：剧情蓝图（开局→中段→终局）。
- 可按题材模板（`genres.md`）提供不同问题清单。

可选参数示例：

- `--from-draft <path>`：从现有设定文档中抽取结构化信息。
- `--genre "都市脑洞+规则怪谈"`：按题材加载预设问题模板。

### 2.2 `novel setting sync`

**用途**：当 `setting/` 下的手工文档发生变更时，重新同步到 `.novel/state.json` 与 RAG 索引。

```bash
novel setting sync
```

---

## 3）卷级规划层：`novel plan volumes`

**用途**：为一个或多个卷生成卷纲。

```bash
novel plan volumes 1
novel plan volumes 1-3
```

建议行为：

- 参考作品设定与题材模板，为每个卷生成：
  - 初始局面与主线问题。
  - 卷内关键冲突/副本/事件列表。
  - 卷终态（实力/地位/关系/世界局面变化）。
  - 粗略的卷内篇幅预估（例如 40~60 章）。
- 输出到：
  - `outline/volume-01.md`
  - `outline/volume-02.md`
  - ...

可选参数示例：

- `--overwrite`：允许覆盖已有卷纲。
- `--style <风格>`：紧凑/慢热/群像等不同节奏风格预设。

---

## 4）故事单元层：`novel plan stories`

**用途**：把某卷拆成多个“故事单元/小弧线”，并估算每个单元的大致章节数。

```bash
novel plan stories 1
novel plan stories 2-3
```

建议行为：

- 对于卷 1，生成或更新：
  - `outline/volume-01-stories.yml`
- 内容包括：
  - 每个故事单元的目标、冲突、升级/消耗、回报与新钩子。
  - 预估章节数量（如 3~5 章）。
  - 推荐 Strand 比例（Quest/Fire/Constellation）。

可选参数示例：

- `--max-chapters <int>`：控制单一故事单元的最大预估篇幅。
- `--merge-small`：自动合并过短的故事单元。

---

## 5）章节规划层：`novel plan chapters`

**用途**：在故事单元的基础上，生成更细颗粒度的章节节拍（可选）。

```bash
novel plan chapters 1
novel plan chapters 1-2
```

建议行为：

- 为卷 1 生成 `outline/volume-01-chapters.yml`：
  - 列出每一章的：
    - 所属故事单元。
    - 本章目标与核心冲突。
    - 预期 Strand 类型与关键爽点/悬念。

---

## 6）章节写作层：`novel write`

**用途**：按上层结构，为指定章节生成正文，并做校验与数据更新。

```bash
novel write 1
novel write 12
novel write 10-12
```

内部步骤（参见 `architecture.md`）：

1. 根据章节号定位卷和故事单元。
2. 通过 RAG 组装“小上下文”（背景摘要 + 当前故事单元 + 角色状态 + 下一步目标）。
3. 调用大模型生成草稿。
4. 运行六维审查（爽点/一致性/节奏/OOC/连续性/读者拉力）。
5. 可选自动修订。
6. 将最终文本写入 `chapters/` 并更新 `.novel/` 数据与索引。

可选参数示例：

- `--fast`：简化审查流程，以推进故事为主。
- `--minimal`：只进行基本一致性检查。
- `--dry-run`：不落盘，只输出草稿与审查报告。
- `--no-rag`：在 RAG 不可用时退化到基于设定+大纲的写作。

---

## 7）校验层：`novel validate ...`

### 7.1 `novel validate setting`

**用途**：校验作品设定层是否自洽、完整。

```bash
novel validate setting
```

示例检查：

- 角色之间的关系是否相互矛盾。
- 金手指规则是否在不同文档中表述不一致。
- 世界观关键要素（时代/力量体系/主要势力等）是否缺失。

### 7.2 `novel validate outline`

**用途**：校验卷纲与故事单元之间的逻辑关联与完备性。

```bash
novel validate outline
```

示例检查：

- 是否存在卷纲中提到但未分配故事单元的关键事件。
- 故事单元的章节数是否严重偏离卷级篇幅预估。

### 7.3 `novel validate consistency [范围]`

**用途**：在指定章节范围内，重点检查设定与时间线的一致性。

```bash
novel validate consistency 1-50
```

---

## 8）质量审查：`novel review`

**用途**：对历史章节做六维质量审查，输出报告。

```bash
novel review 1-5
novel review 45
```

输出示例：

- 每章爽点评分与典型爽点/反转列表。
- 节奏与 Strand 比例统计（是否拖沓或过于紧凑）。
- 高风险章节（设定冲突、OOC 严重等）的详细说明。

可选参数：

- `--focus <checker>`：仅运行某一维度（如 `pacing`、`consistency` 等）。
- `--format <json|markdown>`：报告输出格式。

---

## 9）运行时查询：`novel query`

**用途**：以问答形式查询当前项目的运行时信息，是对 `.novel/state.json` 与 RAG 索引的统一入口。

```bash
novel query "主角当前人际关系"
novel query "还没兑现的伏笔"
novel query "卷二主线冲突"
```

典型场景：

- 写作中途回顾“这个人现在对谁是什么态度？”。
- 核对某个伏笔是否已经回收、还有多少债没还。

可选参数：

- `--top-k <int>`：返回候选条目数量。
- `--raw`：输出底层检索结果，便于调试 RAG。

---

## 10）任务恢复：`novel resume`

**用途**：在写作或审查中断后自动恢复现场。

```bash
novel resume
```

建议行为：

- 从 `.novel/logs/` 或任务记录中找到最近的未完成任务。
- 提示用户选择：
  - 继续从中断位置写作/审查。
  - 放弃本次任务从头重来。

---

## 11）可视化面板：`novel dashboard`（可选实现）

**用途**：启动一个只读 Web 面板，查看项目整体状态。

```bash
novel dashboard
```

建议展示内容：

- 卷/故事单元/章节的进度树。
- 角色关系图与势力图。
- Strand 节奏曲线与“风险章节”标记。
- RAG 索引规模与健康状态简要信息。

---

## 实现建议

- 实现顺序可以是：
  1. 核心数据结构与 `.novel/state.json`（结构化状态）。
  2. `novel write` 的最小可用版本（依赖手工设定与大纲）。
  3. 再逐步补齐 `setting`/`plan`/`validate`/`review` 等命令。
- CLI 框架可以选用 `argparse` / `click` / `typer` 等，内部函数结构可类似：
  - `build_setting(...)`
  - `plan_volumes(...)`
  - `plan_stories(...)`
  - `plan_chapters(...)`
  - `write_chapters(...)`
  - `validate_*`
  - `review_range(...)`
  - `query_runtime(...)`

# 命令行接口设计（Python+RAG 版）

> 本文档给出的是 **目标 CLI 设计**，用于替代原项目在 Claude 会话中的 `/webnovel-*` 命令。  
> 实际实现时，你可以选择：
> - 提供一个可执行文件：`novel`
> - 或使用模块入口：`python -m novel ...`

下文统一以 `novel` 作为命令前缀进行描述。

## 总览

| 命令 | 作用 | 典型用法 |
|------|------|----------|
| `novel init` | 初始化小说项目目录与基础文件 | `novel init "书名示例"` |
| `novel plan` | 卷级规划与节拍设计 | `novel plan 1` / `novel plan 2-3` |
| `novel write` | 单章创作流水线（上下文 → 草稿 → 审查 → 落盘） | `novel write 1` |
| `novel review` | 历史章节多维质量审查 | `novel review 1-5` |
| `novel query` | 查询角色/伏笔/状态等运行时信息 | `novel query "主角名"` |
| `novel resume` | 中断任务恢复 | `novel resume` |
| `novel dashboard` | 启动只读可视化面板（可选实现） | `novel dashboard` |

> 所有命令都默认在 **某本书的项目根目录** 下执行，即包含 `.novel/`、`chapters/`、`outline/` 等子目录的路径。

---

## `novel init`

**用途**：初始化一本文学作品的项目结构。

```bash
novel init "书名示例"
```

预期行为（建议实现）：

- 在当前工作目录下创建 `书名示例/` 目录。
- 目录内结构示例：

```text
书名示例/
├── .novel/           # 运行时数据与索引
│   ├── state.json    # 人物/势力/时间线等结构化状态
│   ├── index.db      # 章节与设定检索索引
│   ├── vectors/      # 向量索引与分片
│   └── logs/         # 运行日志（可选）
├── outline/          # 总纲与卷纲
├── chapters/         # 正文章节
├── lore/             # 设定集（世界观/角色/力量体系等）
└── .env              # 本书 RAG & 模型配置（可选）
```

可选参数示例：

- `--template <path>`：从指定模板目录复制初始文件。
- `--force`：目标目录已存在时允许覆盖部分文件（需谨慎）。

---

## `novel plan [卷号或范围]`

**用途**：生成卷级规划与节拍，结合 Strand Weave 节奏系统（见 `architecture.md`）。

```bash
novel plan 1
novel plan 2-3
```

建议行为：

- 对于单个卷号（如 `1`）：生成或更新 `outline/卷01.md`。
- 对于范围（如 `2-3`）：批量生成 `outline/卷02.md`、`outline/卷03.md`。
- 在规划中显式标注每章的 Strand 类型与关键爽点/钩子。

可选参数示例：

- `--overwrite`：允许覆盖已有卷纲。
- `--style <风格>`：支持不同节奏/题材风格预设。

---

## `novel write [章号]`

**用途**：对指定章节执行完整创作流程：

1. 组装上下文（大纲 + 设定 + 前后章摘要 + 相关实体）。
2. 生成章节草稿。
3. 运行六维审查（High-point / Consistency / Pacing / OOC / Continuity / Reader-pull）。
4. 根据审查结果自动或半自动修订。
5. 将最终文本写入 `chapters/`，并更新 `.novel/` 中的状态与索引。

```bash
novel write 1
novel write 45
```

建议子模式（可通过参数控制）：

- 标准模式（默认）：完整执行 1-5 步。
- 快速模式：`--fast`，简化审查流程，适用于草稿期快速推进。
- 极简模式：`--minimal`，只生成草稿与基本一致性检查。

可选参数示例：

- `--dry-run`：仅生成结果与审查报告，不落盘。
- `--no-rag`：在 RAG 不可用时强制退化为大纲+设定驱动。

---

## `novel review [范围]`

**用途**：对历史章节做多维质量审查，生成结构化报告。

```bash
novel review 1-5
novel review 45
```

范围规则建议与 `novel write` 一致：

- 单章：`45`
- 区间：`1-5`

输出内容示例：

- 每章的爽点密度与评分。
- 设定一致性问题列表（人物战力、地点、时间线等）。
- 节奏断档提示（Quest/Fire/Constellation 断档情况）。
- 读者拉力（钩子、悬念、兑现情况）评估。

可选参数示例：

- `--focus <checker>`：仅运行指定维度（如 `pacing`、`consistency` 等）。
- `--format <json|markdown>`：输出格式。

---

## `novel query <关键词或问题>`

**用途**：以问答形式查询当前项目运行时信息，是对 `.novel/state.json` 与 RAG 索引的统一入口。

```bash
novel query "主角名"
novel query "伏笔"
novel query "紧急问题"
```

典型查询场景：

- 某角色的当前状态（阵营、境界、感情线进度等）。
- 某个伏笔是否已经回收、何时需要兑现。
- 最近 N 章的节奏与爽点分布。

可选参数示例：

- `--top-k <int>`：返回候选条目数量。
- `--raw`：输出原始检索命中与评分，便于调试。

---

## `novel resume`

**用途**：在任务中断后，自动识别最近一次未完成的写作/审查任务并恢复。

```bash
novel resume
```

建议行为：

- 从 `.novel/logs/` 或其他任务记录文件中找到最近的任务。
- 恢复上下文并提示用户选择：
  - 继续上一阶段（例如从审查继续修改）。
  - 重新执行本章写作。

---

## `novel dashboard`（可选）

**用途**：启动一个 **只读 Web 面板**，用于查看项目状态、实体图谱、章节/大纲浏览与节奏/追读力统计。

```bash
novel dashboard
```

建议实现思路：

- 后端：FastAPI / Flask 等，读取 `.novel/` 中的结构化数据与索引统计。
- 前端：任意现代前端框架或纯静态页面。

面板内容示例：

- 章节列表与写作进度。
- 角色/势力关系图谱。
- 各 Strand 的占比与断档情况。
- 高风险章节（设定冲突、节奏异常、爽点偏低等）列表。

---

## 设计与实现分离的建议

- **本文件优先作为“接口规范”** 使用，在实现 CLI 之前无需完全遵照细节参数。
- 可以先在 Python 代码中实现一组内部函数：
  - `init_project(...)`
  - `plan_volume(...)`
  - `write_chapter(...)`
  - `review_range(...)`
  - `query_runtime(...)`
  - `resume_task(...)`
- 然后再以任意 CLI 框架（`argparse` / `click` / `typer` 等）将这些函数封装成上述命令。
