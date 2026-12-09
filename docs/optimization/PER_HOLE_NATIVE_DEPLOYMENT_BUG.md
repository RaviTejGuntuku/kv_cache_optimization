# Per-hole GPU mismatch: stale native executable

December 9, 2026. The interrupted per-hole rerun's Qwen3-4B M-eval-140 control failed LOCAL_TOKEN_BUDGET_MISMATCH before emitting a token for /structural_notes. Qwen3-8B completed that control successfully. This is separate from the first per-hole patch's missing C++ enforcement, which was found locally and corrected in ac67b3785.

## Evidence

The Qwen4 patch build log reports Built target schema-runtime without compiling runtime/main.cpp. A source archive preserved a main.cpp timestamp older than the existing object file. CMake's incremental timestamp check therefore retained the pre-patch executable. The final synced Qwen4 binary does not contain the newly added `Invalid per-hole token limit` validation string; the synced Qwen8 binary does. Qwen8's patch build log includes rebuilding main.cpp and linking schema-runtime.

CPU replay of Qwen4's exact first eight GPU hole token sequences followed by the ninth local frontier succeeds using the current Mac runtime. A separate seeded-random run of the same control also succeeds. The runtime counter assertion correctly detected the stale executable rather than allowing it to violate the smaller per-hole reservation.

## Fix

The per-hole runner now always invokes CMake --clean-first before loading a model, records runtime/mask-server binary SHA256 hashes, and runs the production token-completion tests against those executables. The optional-frontier whitespace regression uses a smaller per-hole cap than the global cap; it detects exactly the implementation missing from the stale binary. The general RunPod setup build also uses --clean-first so older archived source timestamps cannot preserve incompatible C++ objects.

Both experiment pods remain stopped. No new GPU verification is claimed. The failed and interrupted raw measurements remain unchanged and separate from the original completed cohort. User subsequently authorized resuming local repair. Admission coverage work is separate from this deployment correction.
