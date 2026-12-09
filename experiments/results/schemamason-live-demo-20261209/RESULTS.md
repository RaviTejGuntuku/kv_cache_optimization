# Verified live flight comparison

Primary run: `20261209T175344Z-72de8eee`. Pinned Qwen3-8B, BF16, strict deterministic greedy seed 0, reasoning off. Secure RTX4090. Three arms executed serially through the live SSE API. Raw files synced to this Mac and SHA-256 verified.

| Method | Full-schema verdict | Compile + fulfill | Generation after preparation |
|---|---|---:|---:|
| unconstrained | Invalid | 1.600 s | 1.470 s |
| xgrammar_any_order | Invalid | 2.265 s | 2.144 s |
| ours | Valid | 4.358 s | 0.577 s |

Both unconstrained and XGrammar returned `action: rebook`, `offerId: off_4821`, and the forbidden `flightId: flt_7319`. The full schema’s `then/not` rejects this. SchemaMason returned `{"action":"rebook","seats":2,"offerId":"off_4821"}`, which passes the schema and matches the supplied flight reference.

These are individual instrumented demo timings, not stable performance estimates. Compilation is included in the first column and excluded from the second; model loading and queue waiting are excluded. Streaming has overhead. This is finite evidence about these pinned versions/settings, not a general failure rate or formal verification.

All three methods emitted genuine streaming events before their final results. SchemaMason’s stream is labeled field answers, not a final document. Full events and native/model traces remain in the raw run directory.

The separate UI repeat `20261209T175643Z-59e8dc41` also displayed the same valid/invalid split; it is retained separately and is not an extra attempt folded into the primary result. The custom boolean API smoke `20261209T175722Z-ebf05775` passed all three methods. Browser checks covered malformed JSON input, presentation mode, export download, selected historical evidence, and a 390px mobile viewport without horizontal overflow.

Historical fallback source hashes and full-schema results were rechecked for M-eval-267, M-eval-286, and M-eval-290. These are selected historical failures; a fresh fallback run was not needed because the unchanged flight task already separated the methods.

## Live service

Open http://127.0.0.1:8788. Operation and demo script: root DEMO.md. Pod y36f31k9g9ua4y remains RUNNING at $0.89/hour for interactive use. Automatic guards are disabled under the user’s accepted continued-billing instruction; continuous sync remains active. Manual stop required after use.

## Presentation uptime authorized — 2026-12-09T18:14:25.555564+00:00

User explicitly requests keeping the live demo available through the December 9, 5 p.m. America/Chicago presentation. Keep demo pod y36f31k9g9ua4y and its model server running; do not stop at 2 p.m. or automatically at 5 p.m. No automatic billing guard is enabled. Sync remains active; monitor now reconnects a dead SSH tunnel without restarting inference. Mac idle sleep is inhibited for monitor lifetime; Mac must remain open and online. Latest health check: ready, pinned Qwen3-8B, strict determinism enabled. Stop only after presentation use is finished or user requests it. This instruction concerns the dedicated demo pod, not indefinite retention of completed full-experiment pods.

## Demo presentation readiness — 2026-12-09T21:00:51.974085+00:00

Dedicated demo pod `y36f31k9g9ua4y`: RUNNING, Secure RTX 4090 at $0.89/hour. Website http://127.0.0.1:8788 verified ready, pinned Qwen3-8B, strict BF16 deterministic greedy decoding. Guard and automatic stop deadline remain disabled by explicit continued-billing authorization. **Stop status: not stopped, intentionally serving the presentation.** No new pod provisioned.

Five additional examples are installed: unsupported regex lookahead, one-token hole-budget refusal (32-token successful comparison), vessel inspection, race-record semantic error (recorded), and live invoice arithmetic semantic error. Primary live runs and exact outputs: `experiments/results/schemamason-live-demo-20261209/additional-examples-audit.json`. Raw GPU artifacts synced to this Mac under `experiments/results/schemamason-live-demo-20261209/raw/` and SHA-256 checked. Invoice expected 1919228289 cents; ours returned 6739100000 (schema valid, semantic fail). Corpus vessel/race tasks conservatively reject context admission in current live configuration; historical examples clearly labeled. No general correctness/admission-coverage claim.

Remote supervisor PID31688 (`scripts/keep_schemamason_demo_alive.sh`) recovered an intentionally ended idle server: replacement PID31964, fresh output `/workspace/schemamason-live-demo/results/server-20261209T205900Z-3584`, model load27.37s. It does not retry interrupted requests or provision GPUs. Live process IDs may change; inspect supervisor log. Mac sync monitor PID59466, tunnel recovery and caffeinate active. No 5PM stop cutoff. Keep Mac open/online. Stop supervisor/server only after presentation use or explicit user instruction, then use maintained pod stop tooling.

Instructions, expected facts, limitations, and demo order: root `DEMO.md`, also served at `/DEMO.md` via the website's Demo guide link. Core inference/compiler files were not updated in this demo deployment.
