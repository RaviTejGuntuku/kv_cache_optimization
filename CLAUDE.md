# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

## 5. Work Incrementally

**Validate the smallest useful slice before scaling up.**

- Start with smoke tests that prove dependencies, paths, permissions, and hardware access.
- Prefer short pilots that exercise the real measurement path before launching full experiments.
- Increase scope one variable at a time: request count, model size, runtime, then system variants.
- After each step, inspect concrete artifacts such as logs, summaries, metrics files, or exit codes.
- Do not recommend a long run until the shorter run has shown the software stack and instrumentation work.

---

## Canonical ASAP Vista result retrieval

For ASAP prefetch runs on Vista, always use the repository helper rather than
manual `rsync` or the older Headroom 1/2 helper:

```bash
bash scripts/pull_and_analyze_asap_prefetch_results.sh \
  ravitejg \
  /scratch/11504/ravitejg/asap_prefetch_results/<exact-run-directory>
```

It preserves the run basename under `experiments/results/`, verifies the raw
checksums with `.venv-analysis/bin/python`, and generates local analysis.
See `docs/asap_prefetch_vista_result_retrieval.md`.

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
