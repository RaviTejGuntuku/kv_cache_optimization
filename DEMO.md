# SchemaMason live demo

Open **http://127.0.0.1:8788** on this Mac. The page is served by the dedicated GPU through an SSH tunnel; it is not a public website.

## What this demonstrates

One prompt and its complete JSON Schema go through unconstrained decoding, XGrammar (`any_order=True`, jump-forward enabled), and SchemaMason. A single resident, pinned **Qwen3-8B** model runs the three methods **serially** on the same GPU. The UI is side by side; execution is not concurrent. Queue delay is excluded from the per-method timing.

The baseline methods stream actual generated document text, including forced spans. SchemaMason streams its actual **field answers**, clearly labeled as intermediate answers, and then displays the constructor's final JSON. This is not fabricated character-by-character playback. Intermediate answers are not claimed to be JSON documents.

Each final output is checked against the **full input schema**, independently of decoder masks. Malformed JSON, schema-invalid JSON, rejection, incomplete generation, and execution errors have distinct states. A green schema verdict says nothing about source-faithfulness or factual correctness. There is no output repair, answer injection, or retry within a submitted comparison.

## Recommended presentation sequence

1. Before presenting, check that the header identifies **Qwen/Qwen3-8B** and the GPU, and that Run comparison is enabled. Keep the Mac awake and the tunnel connected.
2. Select **Holiday flight change**. Briefly show the customer's request and two offers. The cheapest suitable offer is `off_4821`, for two seats.
3. Point to the contract: `action: rebook` requires `offerId` and forbids `flightId`; standby requires the opposite. This is a conditional constraint, beyond valid JSON syntax.
4. Click **Run comparison** (or Cmd/Ctrl+Enter), then **Presentation view** (it formats whitespace in final JSON for readability; raw exported output stays exact). Explain that the panels run sequentially to avoid GPU contention; queued panels are not stalled.
5. Read the observed outcomes, including all-pass outcomes. Do not promise that unconstrained or XGrammar will fail on the flight prompt. The correct flight answer is `{"action":"rebook","seats":2,"offerId":"off_4821"}`; alternate formatting/order is fine.
6. If the flight example does not separate the methods, choose **Vessel inspection**. Its historical XGrammar output selected a structural inspection while omitting the required thickness measurements. Run a new comparison if there is time. **Kombucha batch** and **Cheese fermentation** are two other selected conditional-constraint cases.
7. For a reliable, explanation without another model run of the *observed historical failure*, select a fallback and click **Recorded evidence**. The page explicitly labels these December 8 results as recorded, selected after inspecting failures, and using the historical byte-policy configuration. Do not describe this as a new live token-policy run. It displays saved outputs immediately; it does not fake a stream.
8. Use **Export this run** to save the prompt, full schema, displayed results, and received event stream. Preserve the run ID on any slide or screenshot.

Useful wording: “The whole schema is the contract. Here is what each implementation actually returned, and here is the independent validator's result.” Avoid claiming universal failure rates, formal verification, or universal admission coverage from selected examples.

## Live versus recorded evidence

The three recorded fallbacks were independently revalidated on the Mac and their source SHA-256 values checked: all three have valid unconstrained and SchemaMason outputs and invalid XGrammar outputs. See `experiments/results/schemamason-live-demo-20261209/historical-example-audit.json` and `docs/flight_motivating_example/fallback-comparison.json` for exact outputs and provenance. These were selected because they exhibit failures; they are not a representative evaluation set.

Fresh flight/fallback outcomes and run IDs are recorded in `experiments/results/schemamason-live-demo-20261209/RESULTS.md` after GPU verification. Never substitute historical outputs into a live response.

## Inputs and runtime settings

- Editable prompt and full schema; JSON object or boolean schemas are accepted at the API boundary. Individual engines may reject unsupported constructs.
- Local `$ref` / `$dynamicRef` only; remote references are refused before GPU execution. Requests are limited to 1 MiB and prompts to 65,536 characters.
- Pinned revision: `b968826d9c46dd6066d109eabc6255188de91218`.
- BF16, strict deterministic algorithms, greedy decoding, seed 0, reasoning disabled, TF32 off; existing deterministic math-SDPA configuration.
- SchemaMason: 4096 tokens per hole including EOS; 8-token context headroom; preserved semantic context and unchanged deterministic v3 prompt bundle. The schema is supplied to both document baselines; SchemaMason uses its established question interface.
- A 300-second generation observation cap remains. A timeout/incomplete result is not a correctness guarantee or a compile-time refusal.
- Every click creates a new immutable run. Repeated clicks are separate demonstration runs, not additional attempts folded into the original result.
- Demo latency includes live trace/stream instrumentation and is **not** a substitute for the dedicated performance experiment. Compilation-to-fulfillment and generation after preparation are shown separately. No stable-performance claim is made from one run.

## Start / reconnect

Current pod details: `experiments/results/schemamason-live-demo-20261209/pod.json`. Resolve changed SSH endpoints with the maintained tool:

```sh
scripts/runpod_idle_guard.sh --env /Users/tejguntuku/.runpod_idle_guard/schemamason-live-demo-20261209.env --resolve-ssh
```

The current tunnel is:

```sh
ssh -N -i ~/.ssh/id_ed25519 \
  -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L 127.0.0.1:8788:127.0.0.1:8788 \
  -p 14981 root@213.173.109.93
```

Do not open a second tunnel if the recorded tunnel PID is still running. The GPU server binds only loopback. Model loading can take minutes; inspect `server-launch.log` for `DEMO_READY` before expecting the page.

To start a fresh server process **on the pod**, after `scripts/setup_schemamason_runpod.sh` has passed CUDA/native-build checks:

```sh
cd /workspace/schemamason-live-demo/source
bash scripts/run_schemamason_demo.sh \
  /workspace/schemamason-live-demo/results/server-NEW-UNIQUE-ID 8788
```

Use a fresh output directory and ensure no other model server is using the GPU. Do not rerun setup over its existing evidence directory. Python dependencies and native binaries are those of the pinned project setup. This command neither provisions resources nor changes existing experimental workers.

## Results, syncing, and resource state

Dedicated demo pod: `y36f31k9g9ua4y`, Secure RTX 4090, **$0.89/hour**. With the existing Qwen experiment pods, the observed combined rate is **$3.35/hour**. Guards/automatic stops are disabled under the user's continued-billing instruction; the demo pod must be manually stopped or its protection restored after use. The page does not stop or delete resources.

GPU raw data: `/workspace/schemamason-live-demo/results/server-*/runs/<run-id>/` contains the request, per-method preparation/results, and actual timestamped SSE events. The server continues preserving a run if its browser disconnects. Reopening the page does not silently repeat that request.

Mac copy: `experiments/results/schemamason-live-demo-20261209/raw/`. `scripts/monitor_schemamason_demo.py` syncs about every 30 seconds plus transfer time and verifies completed run SHA-256 manifests. Check `sync-status.json` for `verified_runs` and any error. It does **not** stop the GPU. Monitor/tunnel PIDs and logs live beside that file. Existing full-experiment monitoring is separate.

After the demo is no longer needed, sync/verify, then use the maintained reversible stop:

```sh
scripts/runpod_idle_guard.sh --env /Users/tejguntuku/.runpod_idle_guard/schemamason-live-demo-20261209.env --stop
```

Do not delete a pod or raw data to clean up a presentation. A stopped pod may retain storage charges.

## Troubleshooting

- **GPU unavailable:** inspect tunnel/server logs and pod status; don't click repeatedly to create more work.
- **GPU busy (409):** another browser or request owns the single model. Wait for it to finish. Closing a browser does not cancel the GPU run.
- **Compiling:** some schemas require substantial AOT work. Heartbeats keep the stream open, but do not imply token generation. A rejection can follow lengthy compilation; show it honestly.
- **Schema invalid:** expand/read the exact validation errors and compare their paths with the input schema. This is independent of semantic correctness.
- **Rejected / no document:** distinguish compiler refusal and context admission from malformed JSON or truncated generation. Current broad correctness gates remain 3/7; this demo is finite evidence, not a formal proof.
- **Connection interrupted:** preserve the run ID and use synced raw results. Don't present a partial stream as a complete document.

## Presentation uptime authorized — 2026-12-09T18:14:25.555564+00:00

User explicitly requests keeping the live demo available through the December 9, 5 p.m. America/Chicago presentation. Keep demo pod y36f31k9g9ua4y and its model server running; do not stop at 2 p.m. or automatically at 5 p.m. No automatic billing guard is enabled. Sync remains active; monitor now reconnects a dead SSH tunnel without restarting inference. Mac idle sleep is inhibited for monitor lifetime; Mac must remain open and online. Latest health check: ready, pinned Qwen3-8B, strict determinism enabled. Stop only after presentation use is finished or user requests it. This instruction concerns the dedicated demo pod, not indefinite retention of completed full-experiment pods.

## Renamed-key robustness check (December 9)

Live run `20261209T181801Z-c9fe8b58` kept the flight prompt unchanged and consistently renamed `offerId` to `bookingOfferId` and `flightId` to `standbyFlightId` throughout the schema. SchemaMason compiled and returned `{"action":"rebook","seats":2,"bookingOfferId":"off_4821"}`, independently schema-valid. Unconstrained and XGrammar also returned schema-valid JSON in this variation. The original failure split is example-specific, not guaranteed after prompt/schema edits. Raw artifacts are synced and hash-verified under `experiments/results/schemamason-live-demo-20261209/raw/server-20261209T175140Z/runs/20261209T181801Z-c9fe8b58/`.

For a live edit, change property references consistently in `properties`, `required`, and conditionals. A syntactically valid JSON Schema may still be unsupported or rejected by token/context admission. Accepted schemas should complete with a schema-conformant document; this check supports that behavior for renamed keys, not a universal correctness proof or a guarantee against infrastructure errors.

Slide 5 of the existing presentation now shows the actual original flight outputs, with baseline `flightId` highlighted red. Speaker notes identify the primary run, settings, and this renamed-key result.
