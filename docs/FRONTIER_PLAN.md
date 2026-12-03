# Cost vs quality frontier (RQ3): implementation plan

Hand-off plan, written 2026-12-03 for the thesis report (deadline 2026-12-11). Base
commit: `6e57394`. Read `README.md`, `docs/CODE_NOTES.md` and `docs/EXPERIMENT_PLAN.md`
(RQ3) first. Work in your own git worktree. Do not commit; the work is reviewed first.
Timebox: everything below is built and smoke-tested by the end of **2026-12-04**.

## The question

Does our framework give the best task success and belief accuracy per character of
shared context, against no sharing, one agent alone, LLM notes, retrieval-augmented
generation and a Mem0-style memory?

## Scope for the report (fixed)

| Arm | Shares | Retrieval | Status |
| --- | --- | --- | --- |
| `none` | nothing | — | exists |
| `solo` | one agent sees and does everything | — | exists |
| `text_notes` | LLM-written notes | BM25 | exists; **check it works on vLLM** (Part 3) |
| `rag_baseline:standard` | raw observations | dense (StandardRAG) | exists; **point it at vLLM and mxbai** (Part 4) |
| `mem0_style` | LLM-extracted facts, Mem0 update | dense | **new** (Part 2) |
| `ours` (preset `ours_typed_ppr`) | typed facts, ladder alignment, property types | typed PPR | exists |

- **Budgets:** every sharing arm runs at **500 and 2,000 characters** (Part 1). `none` and
  `solo` run once.
- **Grids:** matching, vertex cover (36 graphs each), ALFWorld (`valid_unseen` 0-59),
  WebShop (goals 0-99).
- **Probes:** `probe_every=3`, `probe_retrieval=decision`, in the same runs (a probe
  never changes an action; `ash.runner` tests this), on the three probe grids.
- Dropped for the report (kept for the paper): HippoRAG, Zep-style, the ablation.
- About 4 x 2 x 232 + 2 x 232 = **2,320 runs**.

## Part 1: character budgets (half a day)

Today every arm returns its top `retrieve_k` items joined by newlines, and one item means
very different amounts: a triple (about 30 characters), a note (at most 60), a raw
observation (up to 1,200). A common character budget is the fair control.

- `SharingConfig.budget_chars: int = 0` (0 = no budget, today's behaviour).
- Each sharing class gains `recall_items(role, terms, k) -> list[str]`, its ranked items,
  and `recall` becomes `"\n".join(recall_items(...))`, so nothing changes when no budget
  is set. Classes: `NoSharing`, `TextNotesSharing`, `FactsTextSharing`,
  `RAGBaselineSharing`, `GlobalAlignmentSharing` (keep its disputed-line rendering inside
  `recall_items`), and the new `Mem0StyleSharing`.
- `ash.sharing.fit(items, budget) -> str`: keep whole items in rank order while the
  running total (items plus one newline between them) stays within the budget; if the next
  item does not fit, cut it to the remaining characters. One rule for every arm, so a
  long RAG passage is cut, not dropped, and every arm can use its whole budget.
- `run_protocol` uses `fit(sharing.recall_items(role, terms, k), budget)` when
  `budget_chars > 0`. With a budget, ask for enough items to fill it:
  `k = max(retrieve_k, 64)`.
- `context_chars_mean` (already in `main.run_one`) then reports what was actually shown;
  `prompt_tokens_mean` gives the whole-prompt cost.
- Self-tests (`ash/sharing.py` `demo()`, `ash.runner`): `fit` keeps whole items in order,
  cuts only the last, never exceeds the budget, and returns `""` for budget 0 items;
  `budget_chars=0` leaves every arm's `recall` output byte-identical to today.

## Part 2: Mem0-style memory as a live arm (one day)

The offline update rule is `experiments/memory/mem0_style.py`. `ash/` must not import
from `experiments/`, so move it:

- `ash/mem0_baseline/memory.py`: the `Mem0StyleMemory` class, unchanged in behaviour
  (Mem0's update prompt, the 10 most similar stored facts by embedding, ADD / UPDATE /
  DELETE / NONE). Move the prompt file to `ash/prompts/mem0_update.txt`, keeping its
  attribution header. `experiments/memory/mem0_style.py` then imports from `ash`, so the
  offline test uses the same code.
- `ash/mem0_baseline/sharing.py`: `Mem0StyleSharing`, a sharing mode like
  `FactsTextSharing`:
  - `record`: the LLM extractor (the same one ours uses, `make_extractor`) gives each
    agent's new facts; a client keeps them with their round seen.
  - `sync`: each client's new facts go through `Mem0StyleMemory.apply`, one model call
    per fact, as Mem0 does. Every stored item remembers the agent that added it.
  - `recall_items`: dense retrieval (`ash/global_alignment/dense.py`, with a cache kept
    across rounds, as `GlobalAlignmentSharing` does) over the stored items, excluding
    items only this agent added (no echo).
- `SharingMode.mem0_style`; `make_sharing` builds it with `make_provider(cfg.extractor_llm)`
  and `make_embedder(cfg.embedder)`.
- Preset in `experiments/arms.yaml`: `mem0_style: {sharing.mode: mem0_style,
  extractor.mode: llm}`.
- Report `memory_calls` per run (model calls made by the memory), next to the agents'.
- Self-tests: with a scripted model and encoder, the worked example (desk, held, fridge)
  ends as the offline test says; an agent never gets its own items back; `sync` makes one
  call per new fact.

## Part 3: check the LLM-notes arm on vLLM (half a day)

In the first paper grid, `text_notes` wrote about the step's format ("round 0", "agent
scout", "Wait for instruction.") instead of its content, on vLLM only.

- Run `text_notes` on one matching graph and one WebShop goal on vLLM, with
  `log_trajectory=true`, and read the notes in `kg/`.
- If they still describe the format: find why (the prompt the writer gets on vLLM versus
  Ollama; `ignore_keys`; the JSON schema) and fix it in `ash/text_notes/writer.py` or
  `ash/prompts/notes.txt`. The fix must not touch any other arm.
- Acceptance: notes state facts from the observation ("Christian is connected to Douglas",
  "B08K7LDM7Q offers size: large") in both grids.

## Part 4: configuration for the server

- `rag.llm_model`, `rag.llm_base_url`: the vLLM server (`Qwen/Qwen2.5-7B-Instruct`,
  `http://localhost:8100/v1`), not Ollama's `qwen2.5:7b`, so every model call uses the
  same model and backend.
- `rag.embedding_model`: `mxbai-embed-large`, the embedder every other dense component
  uses (`embedder.model`).
- Set these in `ash/configs/config.yaml`, not on the command line, so `load_config()` and
  the grid agree.

## Part 5: WebShop prompts (half a day, timeboxed)

On vLLM, goals 500-504, arms `none`, `ours_typed_ppr`, `solo`, 6 rounds x 2 steps. Fix
only what the trajectories show is broken (the searcher pasting the whole instruction;
the buyer looping or buying blindly), in `ash/prompts/webshop/`, the same prompts for
every arm. Stop at the end of the timebox, whatever the scores.

## Part 6: run script and smoke run

- `scripts/paper/frontier.sh`, in the style of `scripts/paper/rq1.sh`: for each grid, the
  six arms, `sharing.budget_chars` 500 and 2000 for the sharing arms (`none` and `solo`
  once), probes on, through `scripts/run_ladder.sh`. `DRY_RUN=1` prints the commands and
  the run count.
- **Smoke run before launching** (2026-12-04): every arm at both budgets on 2 tasks per
  grid. Check by hand: no crashes; `context_chars_mean` never above the budget; Mem0-style
  makes model calls; notes describe content; StandardRAG returns passages.

## Out of scope

HippoRAG, Zep-style as a live arm, the ablation, other models: these go to the paper runs
after 2026-12-11.
