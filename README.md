# Novel

Novel is a Python CLI for long-form web novel workflows.

It turns `idea -> setting -> outline -> story units -> chapters -> write` into a local, file-based workflow, with stable extension points for LLM, RAG, checkpoint recovery, and fallback execution.

## Status

This project is currently an **alpha / CLI-first / local workflow prototype**.

It is a good fit if you want to:

- structure novel planning and writing as files and commands
- run a local Python workflow with an OpenAI-compatible API
- extend the setting / outline / RAG / runtime-state pipeline yourself

The current release focuses on getting from an idea to a writable project structure. It is not a GUI product and not yet a fully stable production tool.

## What It Can Do

- generate basic setting files and volume-level outlines from a single idea
- generate `stories`, `chapters`, chapter briefs, and scenes
- write chapters and sync runtime data into `.novel/state.json`
- continue an interrupted project from checkpointed pipeline state
- polish markdown chapters into plain-text `.txt` output under `chapters_txt/`
- provide `config check`, `validate`, `review`, and `rag` maintenance commands
- fall back to a simpler but usable pipeline when LLM / embedding / rerank backends are not fully configured

## Python Requirements

Keep it simple:

- recommended: Python `3.11`
- supported: Python `3.10+`
- only `python` and `pip` are required to get started

The simplest install is:

```powershell
python -m pip install -e .
```

## Quick Start

```powershell
git clone <your-repo-url> Novel
cd Novel
python -m pip install -e .
novel init "[novel-name]"
cd "[novel-name]"
novel config check
```

## Minimal Config

After project initialization, edit `config.yaml`.

At minimum, configure `llm`:

```yaml
llm:
  base_url: "https://your-api-host/v1"
  model: "your-model"
  api_key: "${LLM_API_KEY}"
  endpoint: "/chat/completions"
  max_tokens: 3200
  timeout_seconds: 180
```

Optional backends:

- `embedding`: vector retrieval backend
- `rerank`: reranking backend

If they are not configured, the project can still run in lexical-only mode.

Run this once before starting:

```powershell
novel config check
```

## Recommended Workflow

### 1. Initialize a project

```powershell
novel init my_book
cd my_book
```

### 2. Configure the model and writing targets

Edit `config.yaml` and set your model first:

```yaml
llm:
  base_url: "https://your-api-host/v1"
  model: "your-model"
  api_key: "${LLM_API_KEY}"
  endpoint: "/chat/completions"
  max_tokens: 3200
  timeout_seconds: 180

project:
  autopilot:
    target_volumes: 6
    target_chapters: 800
    target_words: 1000000
```

Then verify the config:

```powershell
novel config check
```

`target_volumes`, `target_chapters`, and `target_words` are used by `novel pipeline` as default goals when you do not pass them on the command line.

### 3. Start the automated pipeline

Option A: start from a new idea

```powershell
novel pipeline --idea "your own idea." --genre 玄幻 --tone 冷峻升级 --style 势力经营
```

Option B: continue an existing project

```powershell
novel pipeline --continue-writing
```

If you want to ignore the saved checkpoint and rebuild the command plan from scratch:

```powershell
novel pipeline --continue-writing --restart
```

### 4. How the pipeline works

`novel pipeline` is an LLM-driven command loop, not a fixed shell script.

For each round it will:

- inspect the current project state under `setting/`, `outline/`, `chapters/`, and `.novel/`
- read `.novel/pipeline_state.json` if it exists
- summarize important documents into project memory for the top-level agent
- ask the LLM to output the next batch of CLI commands such as `novel plan stories 3` or `novel write 19-24 --skip-existing`
- validate those commands before execution
- execute them one by one with progress output
- save command history and checkpoint state after each round

The pipeline prefers planning before writing. If the project is only planned up to chapter 18, a generated command like `novel write 19-24` is rejected and the agent is forced to plan the next volume first.

### 5. Resume behavior and checkpoints

Pipeline state is stored in:

```text
.novel/pipeline_state.json
```

That file records things such as:

- pipeline inputs and inferred targets
- executed command batches
- command history
- last completed command
- last failed command
- the current agent round

When you run `novel pipeline --continue-writing`, the tool reads this state and the existing files together, then decides what to do next without overwriting finished chapters.

In continue mode:

- existing chapter files are preserved
- already planned volumes and chapters are reused
- the pipeline only fills missing planning files or missing chapter text

### 6. Manual commands when you want tighter control

The automated pipeline is the recommended entry point, but the underlying CLI commands are still available:

```powershell
novel setting build
novel validate setting
novel plan idea --idea "..." --genre 玄幻 --tone 冷峻升级 --target-volumes 6 --overwrite
novel plan volumes 1-3 --overwrite
novel plan stories 1 --overwrite --allow-fallback
novel plan chapters 1 --overwrite
novel plan backfill 1 --overwrite
novel validate outline
novel setting sync
novel rag rebuild all
novel write 1-10
novel review 1-10
```

When writing chapters, stdout includes fields such as:

- `llm_used`
- `rag_used`
- `completion_passed`
- `fallback_used`

If you try to write a chapter that has not been planned yet, the CLI reports that directly and tells you to continue with `novel plan stories ...` and `novel plan chapters ...` first.

### 7. Export polished TXT files manually

```powershell
novel polish-txt .
```

This command:

- reads markdown chapters from `chapters/`
- removes markdown markers
- optionally runs one light LLM polishing pass for typo / wording cleanup
- writes plain-text output to `chapters_txt/`

You can pass either the project root or the `chapters` directory itself:

```powershell
novel polish-txt .
novel polish-txt .\chapters
```

`polish-txt` is intentionally not part of the automated `novel pipeline`, because repeated runs can waste LLM calls. Treat it as a manual post-processing step.

## One-Command Script

The repository includes a PowerShell helper script:

```powershell
.\scripts\run_from_idea.ps1 -Idea "A low-born traveler reshapes a chaotic world through organization instead of pure power." -ProjectName demo_book -ChapterCount 10
```

It runs a deterministic starter flow:

1. `novel init`
2. `novel config check`
3. `novel plan idea`
4. `novel plan stories 1`
5. `novel plan chapters 1`
6. `novel plan backfill 1`
7. `novel rag rebuild all`
8. `novel write 1..N`
9. optional manual export: `novel polish-txt .`

## Common Commands

```powershell
novel init <name>
novel config check
novel pipeline --idea "..." [--genre ...] [--tone ...] [--style ...]
novel pipeline --continue-writing [--restart]
novel setting build
novel setting sync
novel plan idea --idea "..." [--genre ...] [--tone ...] [--target-volumes 3] [--overwrite]
novel plan volumes 1-3 [--overwrite]
novel plan stories 1 [--overwrite] [--allow-fallback]
novel plan chapters 1 [--overwrite]
novel plan backfill 1 [--overwrite]
novel rag rebuild all
novel rag stats
novel write 1-10
novel polish-txt .
novel review 1-10
novel query "Which characters currently oppose the protagonist?"
novel resume
novel autopilot --target-chapters 20 --with-review
```

## Project Layout

```text
my_book/
|-- setting/
|-- outline/
|-- chapters/
|-- chapters_txt/
|-- .novel/
|   |-- state.json
|   |-- pipeline_state.json
|   |-- index.db
|   |-- vectors/
|   `-- logs/
`-- config.yaml
```

## Known Limits

- `dashboard` is reserved but not implemented yet
- fallback paths are usable, but successful LLM paths still need more depth
- embedding and rerank are optional and degrade to lexical-only mode when absent
- `polish-txt` is intentionally conservative: it aims to fix wording and output plain text, not rewrite plot content
- the top-level pipeline relies on model planning plus code-side validation, so the most complex long-run projects still benefit from occasional manual review

## Docs

- [Architecture](./docs/architecture.md)
- [Commands](./docs/commands.md)
- [Operations](./docs/operations.md)
- [RAG and Config](./docs/rag-and-config.md)
- [Genres](./docs/genres.md)
- [Docs Overview](./docs/README.md)
