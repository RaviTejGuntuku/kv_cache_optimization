# Reasoning-on time-to-completion diagnostic

Requested2026-11-28 after observing reasoning-on timeouts. Preserve the original144attempts and optimized72reasoning-off cohort unchanged.

After the original study finishes, freeze the set of reasoning-on attempts whose status is generation_deadline. Rerun those exact task/configuration/seed combinations in a separately named diagnostic cohort with the original implementation snapshot. Do not retry within an attempt or replace original failures. Hold schemas, prompts, sampling, masks, and model revision fixed; change only the wall-clock allowance.

Remove the short task deadline for this diagnostic; the remaining authorized GPU session is the operational ceiling (reserve time to flush and sync). Actual model context capacity remains a stopping condition. Record completion time, validity, reasoning and answer tokens/times, hole count, and the phase active at the original timeout threshold. Persist partial traces periodically so interruption is observable. If allocation time ends first, classify right-censored, not nontermination or successful completion.

Compare observed completion fractions at2,5,10,and20minutes from the same longer trace where those times were observed. Do not rerun once per threshold. Eventual completion in one seeded run does not establish a universal sufficient timeout. Report context exhaustion and invalid output separately. For timeouts occurring in final-answer generation, do not attribute the whole delay to reasoning.

Use only the already authorized single GPU while it is running. Additional GPUs or resumed billed sessions require permission. If the current session cannot accommodate this diagnostic plus the authorized optimized72study, report the remaining work rather than silently extending spending. Add diagnostic results as a distinct website section.


## Stopping-policy amendment (2026-11-28, latest user decision)

Supersedes the earlier no-short-deadline policy: use a five-minute (300-second)
generation cutoff per evaluation, including all reasoning and answer calls. Stop
earlier for documented clear degeneration where the frozen rule permits it.
A timeout alone is not proof of a loop. Preserve partial tokens and label the
cutoff separately from context exhaustion, compiler rejection and invalid output.
Completed historical measurements are unchanged. The already-active diagnostic
uses its existing graceful signal handler plus user_cutoffs provenance sidecars;
these distinguish user-requested stops from allocation-expiry censoring.
