# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## GPU Execution Authority

- GPU experiments may run on Vista GH nodes or RunPod.
- The user manually builds and publishes container images. Agents may request and submit Vista GPU allocations and jobs when authorized by the user, including diagnostic sessions. Before submission, state the intended node count, partition, and runtime; stay within the authorized scope and report the resulting job ID.
- Before provisioning, starting, or resuming a RunPod instance, agents must obtain explicit user permission for that specific billed session and report the selected GPU, hourly price, and intended runtime when available.
- The RunPod lifecycle guard remains enabled by default. Agents may deactivate it only after obtaining separate, explicit user permission that acknowledges the risk of continued billing; permission to use RunPod alone is not permission to deactivate the guard.
- When the lifecycle guard is deactivated, agents must report that state clearly, monitor the pod while work is active, and restore the guard or stop/terminate the pod when the approved work completes.
- Agents must use the maintained RunPod lifecycle tooling and must not invoke obsolete RunPod launch scripts or bypass creation and termination confirmations.
- Long-running Vista studies must emit useful stdout progress, including the current stage and enough context to diagnose a stalled or failed run.
- Raw GPU measurement data stays on the remote GPU host; analysis and graphs are derived only after syncing those raw artifacts to the user's Mac.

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

## 5. Commit Small Changes

**Commit every small, self-contained change, even if the larger task is not complete.**

- Prefer checkpoints that capture one coherent edit at a time.
- Do not bundle unrelated fixes, experiments, or cleanup into the same commit.
- A commit can be useful even when follow-up work remains, as long as the committed state is internally consistent.

## 6. Work Incrementally

**Validate the smallest useful slice before scaling up.**

- Start with smoke tests that prove dependencies, paths, permissions, and hardware access.
- Prefer short pilots that exercise the real measurement path before launching full experiments.
- Increase scope one variable at a time: request count, model size, runtime, then system variants.
- After each step, inspect concrete artifacts such as logs, summaries, metrics files, or exit codes.
- Do not recommend a long run until the shorter run has shown the software stack and instrumentation work.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
