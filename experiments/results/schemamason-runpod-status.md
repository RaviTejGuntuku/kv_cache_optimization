# SchemaMason RunPod status

Updated: 2026-12-09T00:43:10.330644+00:00

Status: preflight; no pods created by this session. Existing account pods are not yet verified.

Authorization: four separate Secure Cloud pods, one L40S and one pinned model each; at most three hours per pod at $1.30/GPU-hour, $15.60 total compute plus storage. Guard must remain enabled; interactive CREATE required. The four-pod layout supersedes the configuration file.

Configuration: `/tmp/schemamason-experimental-configuration.md`.

| Model | Pinned revision | Pod ID | Scheduled progress | Synced raw result path | Confirmed stop |
|---|---|---|---|---|---|
| Qwen/Qwen3-8B | b968826d9c46dd6066d109eabc6255188de91218 | Not created | 0/240 | None | N/A |
| Qwen/Qwen3-14B | 40c069824f4251a91eefaf281ebe4c544efd3e18 | Not created | 0/240 | None | N/A |
| mistralai/Mistral-7B-Instruct-v0.3 | c170c708c41dac9275d15a8fff4eca08d52bab71 | Not created | 0/240 | None | N/A |
| mistralai/Mistral-Nemo-Instruct-2407 | 04d8a90549d23fc6bd7f642064003592df51e9b3 | Not created | 0/240 | None | N/A |

## Preflight findings and blockers

- Direct guard resolution fails in the sandbox: `curl: (6) Could not resolve host: api.runpod.io`. Escalated network check requested. The dry-run's “no resolvable RunPod pod” is not proof of an empty account.
- Live availability, price, and duplicate-run check remain unverified.
- launchd guard is loaded at a 300-second interval; observed last exit code is 1.
- Existing profile currently ends with four A100-SXM4-80GB GPUs and a 14400-second limit. It must not be used to create this session as-is.
- Maintained guard has per-profile state/lock files and SESSION_STOP_AT enforcement, but four independently scheduled profiles have not yet been configured or verified.
- Image digest, software versions, GPU smoke checks, full telemetry coverage, and input hashes remain to be verified.

## Required execution gates

1. Verify account pods, live Secure L40S price/availability, image, and four-pod guard deadline enforcement.
2. Create using interactive CREATE; record each pod ID and deadline immediately.
3. Run GPU smoke checks before the 960-cell schedule. BF16, strict determinism, greedy, seed 0, reasoning off, one attempt per cell.
4. Monitor, sync raw artifacts to this Mac, verify integrity, and stop each pod when complete. Record confirmed API stop status.
