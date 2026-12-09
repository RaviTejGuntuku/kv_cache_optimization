from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarking.setup.validate_headroom_1_pair import validate_pair


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


class HeadroomOnePairValidationTest(unittest.TestCase):
    def _make_run(self, root: Path, condition: str, reuse_prefill_ms: float) -> Path:
        run_dir = root / condition
        _write_json(
            run_dir / "run_manifest.json",
            {
                "condition": condition,
                "batch_size": 1,
                "model": "model",
                "turn_shapes": [{"turn": 1}, {"turn": 2}],
            },
        )
        _write_json(run_dir / "pilot_validation.json", {"passed": True})
        rows = []
        for turn, prompt, output, new_input, reusable in (
            (1, 16, 16, 16, 0),
            (2, 32, 32, 0, 32),
        ):
            cached = max(0, reusable - 16)
            row = {
                "measured": True,
                "condition": condition,
                "batch_size": 1,
                "repetition": 1,
                "turn": turn,
                "conversation_id": "conversation_00",
                "prompt_token_sha256": f"prompt-{turn}",
                "output_token_sha256": f"output-{turn}",
                "first_kv_block": list(range(16)),
                "prompt_tokens": prompt,
                "output_tokens": output,
                "new_input_tokens": new_input,
                "reusable_tokens": reusable,
                "reusable_blocks": reusable // 16,
                "num_cached_tokens": cached,
                "dram_hit_tokens": cached if condition == "lmcache" else 0,
                "hbm_hit_tokens": cached if condition == "hbm_oracle" else 0,
                "lmcache_materialized_tokens": cached if condition == "lmcache" else 0,
                "lmcache_headroom_timing_records": [],
            }
            rows.append(row)
        _write_jsonl(run_dir / "raw" / "requests.jsonl", rows)
        _write_jsonl(
            run_dir / "raw" / "cohorts.jsonl",
            [
                {
                    "measured": True,
                    "condition": condition,
                    "batch_size": 1,
                    "repetition": 1,
                    "turn": 1,
                    "reusable_blocks_per_conversation": 0,
                    "end_to_end_prefill_makespan_ms": (
                        100.0 if condition == "lmcache" else 90.0
                    ),
                },
                {
                    "measured": True,
                    "condition": condition,
                    "batch_size": 1,
                    "repetition": 1,
                    "turn": 2,
                    "reusable_blocks_per_conversation": 2,
                    "end_to_end_prefill_makespan_ms": reuse_prefill_ms,
                },
            ],
        )
        return run_dir

    def test_pair_fails_on_oracle_inversion(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lmcache = self._make_run(root, "lmcache", 100.0)
            oracle = self._make_run(root, "hbm_oracle", 60.0)
            self.assertTrue(validate_pair(lmcache, oracle)["passed"])
            oracle = self._make_run(root, "hbm_oracle", 110.0)
            self.assertFalse(validate_pair(lmcache, oracle)["passed"])


if __name__ == "__main__":
    unittest.main()
