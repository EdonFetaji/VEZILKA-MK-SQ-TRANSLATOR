# MK↔SQ legal MT with TranslateGemma-12B

Diploma thesis project: TranslateGemma-12B fine-tuned for Macedonian ↔ Albanian, with a focus on
legal text (Official Gazette). SFT runs go TG-10 (general) → TG-20 (legal) → TG-30 arms (VERBIS
term definitions); an RL stage (GRPO, then an ARPO baseline) runs on top of TG-20 as a LoRA
adapter. Run and dataset tags (`TG-20`, `L_FRESH`, `GAZ_TEST`, …) are the names used everywhere.

## Agent team

The user works with a team of Claude sessions on this machine. Each is a separate session;
message one with `SendMessage` using the session name `ListAgents` shows. Members may message
each other directly, and the user talks to every member directly too.

| Role | Responsibility |
|---|---|
| **Team lead / orchestrator** | The user's main point of contact. Plans the work, briefs and coordinates the others, checks their output, keeps the plan and reports (`research_plan/rl_notes/`) current. **Owns MOOSEDev memory** (below). |
| **r1** (Researcher 1) | RL algorithms, hyperparameters, hardware feasibility (GB10). Research only; writes notes under `research_plan/rl_notes/`. |
| **r2** (Researcher 2) | Reward/judges, data mix, judge prompts. Research only; writes notes under `research_plan/rl_notes/`. |
| **slavey** | Coding agent bound to this repository: builds and tests code, answers questions about the codebase. No skills (e.g. graphify) unless asked. |
| **DPA** (diploma paper agent) | Thesis text, presentations and drafts of emails to the mentor (Macedonian Cyrillic, short and clear). Drafts only; the user approves anything sent. Files in `thesis/` (local only). Briefs the lead when the user gives it new information. |
| Code reviewer (on demand) | Independent review of slavey's work before a run; reports blockers / should-fixes. |

### Team lead and MOOSEDev
The team lead is responsible for the project memory in MOOSEDev:
- **Read it first.** At the start of each session, and before any non-trivial decision, recall
  with a list-all `get_relevant_context` (no topic), then topic probes as needed.
- **Maintain it.** When the lead judges it necessary, record new decisions, constraints,
  lessons, anti-patterns and new data (new datasets, run outcomes, eval results, checkpoint
  selections, scope changes) as typed, linked records. Supersede or retract outdated records
  rather than duplicating them, and run `validate_against_architecture` after writing.
- **Report writes.** Tell the user what was recorded (kind, title, IRI).
- **Collect from the team.** Other members do not write to MOOSEDev. They send durable findings
  (decisions, results, gotchas) to the lead, who decides what to record. Any member may read it.

### Team-wide rules
- **Never commit, stage, tag or push with git.** The user owns the history; give commands instead.
- Keep `demo/` untracked and untouched; `thesis/` stays local and is never staged.
- API keys only from env vars or a gitignored `.env`; never in code, configs, logs or caches.
- No emails or contact with the mentor without the user's explicit approval of that specific
  message. Keep personal details (the user's, the mentor's) out of external services and pushed files.
- HF uploads only add files: no weights unless `--with-weights`, never `.env`, caches or optimizer state.
- Ask before edits, SSH or jobs the user has not clearly asked for.

<!-- moosedev:begin — MOOSEDev project-memory workflow. Managed by `moosedev init`; edit around this block freely, or delete the whole begin…end block to opt out. -->
> This project uses the **MOOSEDev** MCP server for durable, structured, long-term memory.
> The typed **project knowledge graph is the source of truth** for architectural decisions,
> lessons, constraints, requirements, and patterns — **not** markdown files. Free-text notes
> (e.g. `tasks/lessons.md`, `tasks/todo.md`) are optional human-readable mirrors, never canonical.

## Working with project memory (MOOSEDev)

When the `moosedev` MCP tools are available, prefer them over re-deriving context from scratch.
The loop:

1. **Recall first.** Before non-trivial work, surface prior decisions/lessons/constraints from
   the graph — and show the queries you ran. "Recall first" means a **list-all**
   `get_relevant_context` (no `topic`), not only a topic probe: a topic-scoped empty result
   means nothing cleared the relevance floor, **not** that the graph is empty.
2. **Capture as typed records.** Record durable knowledge as you go with
   `record_important_decision` (pick the right `kind`). Capture the decision **and its
   rationale** (and the rejected alternative), not transient chatter. Always report what was
   written (kind / title / returned IRI) — no silent writes.
3. **Align before coining.** Run `align_concepts` (or `suggest_mappings`) before introducing a
   new term, so the graph doesn't drift.
4. **Correct, don't duplicate.** `supersede_decision` when there is a replacement;
   `retract_decision` to deprecate one without a successor. Never silently duplicate — recall
   (list-all) first to confirm a record is genuinely new.
5. **Validate.** Run `validate_against_architecture` after capturing; resolve violations.

### Tool-selection ladder (cheap → precise)
- `get_relevant_context` — fast, deterministic, **shallow** lexical anchor/browse. Start here.
- `query` — walk-planned, synthesized natural-language answer **with a reasoning trace**. Use
  when you need reasoning over relationships, not just a label match. Keep questions short and
  focused (one question per call).
- `sparql` — exact, deterministic structural reads of the graph. Use for precise listings.

### Capture kinds
`ArchitecturalDecision` (the default — a choice + why + what was rejected) ·
`Constraint` (a hard limit/invariant) · `Requirement` (a goal/need) ·
`Pattern` (a deliberate recurring approach) · `AntiPattern` (something to avoid, + why) ·
`Lesson` (a non-obvious learning/gotcha).
<!-- moosedev:end -->

## Development practices

### 1. Plan Mode Default
- Enter plan mode for any non-trivial task (3+ steps or architectural decisions).
- If something goes wrong, STOP and re-plan — don't press on.
- Write detailed specs upfront to reduce ambiguity.

### 2. Subagent Strategy
- Use subagents liberally to keep the main context clean; offload research, exploration, and
  parallel analysis. One focused task per subagent.

### 3. Self-improvement Loop
- After ANY correction from the user: record a typed `Lesson` in the graph (the source of
  truth) capturing the Pattern and a rule that prevents the same mistake. Recall-first
  (list-all) so you don't duplicate an existing Lesson. Optionally mirror to `tasks/lessons.md`.
- Review prior Lessons at session start via `get_relevant_context` / `query`.

### 4. Verification before Done
- Never mark a task complete without proving it works (tests, logs, demonstrated behavior).
- Ask: "Would a staff engineer approve this?"

### 5. Demand Elegance (Balanced)
- For non-trivial changes, pause and ask "is there a more elegant way." Skip for simple,
  obvious fixes — don't over-engineer. Challenge your own work before presenting it.

### 6. Autonomous Bug Fixing
- Given a bug report or failing tests: just fix it. Point at logs/errors, then resolve them —
  minimal context-switching for the user.

## Core Principles
- **Simplicity first** — make every change as simple as possible; touch minimal code.
- **No laziness** — find root causes, no temporary fixes; senior-developer standards.
- **Minimal impact** — change only what's necessary; avoid introducing bugs.

## Setup (MOOSEDev memory)
Repo-local `.mcp.json` runs `moosedev --connect` with `MOOSEDEV_DATA_DIR=.moosedev`. The whole
MOOSEDev setup is local only: `.moosedev/` (including `kg.nq`), `.mcp.json` and `.claude/` are
gitignored and never pushed.

## Project specifics
Durable decisions live in MOOSEDev; this is only a short index.

- **Layout:** `src/pipeline`, `src/configs` (one YAML per run, `_base.yaml` = shared recipe),
  `src/datasets`, `src/train_tasks` (SFT) · `src/rl/` (GRPO/ARPO; see `src/rl/RUNBOOK.md`) ·
  `src/eval/` (decode, scoring, HF-backed report) · `training_pipeline.py` (run / eval /
  select-best) · `research_plan/` (experiment plan, `rl_notes/RL_STAGE_REPORT.md`) · `results/`.
- **Hardware:** one NVIDIA GB10 DGX Spark (~120 GB unified memory); SFT is a full fine-tune with
  Adafactor; RL is a LoRA adapter on the same machine.
- **Run as a module from the repo root** (`python -m src....`); never put `src/` on `PYTHONPATH`.
- **Tests:** `uv run --no-sync pytest tests/`.
- **Self-hosted models (Vezilka LiteLLM):** `test_models_vezilka.py` at the repo root is the
  permanent reference for how to reach them (key in `.env`, `GET /models`, `POST
  /chat/completions`). Keep it; do not delete or move it.
- **Results** are pushed to Hugging Face by the eval scripts; `src/eval/results_report.py`
  rebuilds `results/` from HF.
