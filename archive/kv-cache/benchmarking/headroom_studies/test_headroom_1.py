from __future__ import annotations

import unittest

from benchmarking.headroom_studies.headroom_1 import (
    FULL_PREFILL_TOKENS,
    KV_BLOCK_TOKENS,
    deterministic_input_tokens,
    scaled_prefill_schedule,
    turn_shapes,
    validate_disjoint_first_blocks,
    validate_turn_transition,
)


class HeadroomOneWorkloadTest(unittest.TestCase):
    def test_full_schedule_matches_spec(self) -> None:
        shapes = turn_shapes(FULL_PREFILL_TOKENS)
        self.assertEqual([shape.reusable_blocks for shape in shapes], [0, 32, 64, 192, 576])
        self.assertEqual([shape.prompt_tokens for shape in shapes], [256, 512, 1536, 4608, 13824])
        self.assertEqual([shape.output_tokens for shape in shapes], [256, 512, 1536, 4608, 13824])
        self.assertEqual([shape.new_input_tokens for shape in shapes], [256, 0, 512, 1536, 4608])

    def test_schedule_can_scale_after_capacity_probe(self) -> None:
        self.assertEqual(scaled_prefill_schedule(64, turns=3), (64, 128, 384))
        with self.assertRaisesRegex(ValueError, "multiple of 16"):
            scaled_prefill_schedule(63)

    def test_conversations_have_disjoint_first_blocks(self) -> None:
        prompts = [
            deterministic_input_tokens(
                batch_size=4,
                turn=1,
                conversation_index=index,
                run_index=0,
                count=64,
                vocab_size=8192,
                seed=17,
            )
            for index in range(4)
        ]
        validate_disjoint_first_blocks(prompts)
        self.assertEqual(len({tuple(prompt[:KV_BLOCK_TOKENS]) for prompt in prompts}), 4)

    def test_tokens_are_reproducible(self) -> None:
        kwargs = dict(
            batch_size=4,
            turn=2,
            conversation_index=3,
            run_index=2,
            count=128,
            vocab_size=8192,
            seed=99,
        )
        self.assertEqual(deterministic_input_tokens(**kwargs), deterministic_input_tokens(**kwargs))

    def test_repetitions_do_not_reuse_first_blocks(self) -> None:
        first_blocks = {
            tuple(
                deterministic_input_tokens(
                    batch_size=4,
                    turn=1,
                    conversation_index=conversation_index,
                    run_index=run_index,
                    count=64,
                    vocab_size=8192,
                    seed=17,
                )[:KV_BLOCK_TOKENS]
            )
            for run_index in range(3)
            for conversation_index in range(4)
        }
        self.assertEqual(len(first_blocks), 12)

    def test_transition_requires_complete_previous_exchange(self) -> None:
        shape = turn_shapes((64, 128))[1]
        history = list(range(shape.reusable_tokens))
        prompt = history + [7] * shape.new_input_tokens
        output = [8] * shape.output_tokens
        self.assertEqual(shape.new_input_tokens, 0)
        self.assertEqual(len(prompt), len(output))
        validate_turn_transition(
            previous_conversation_tokens=history,
            prompt_token_ids=prompt,
            output_token_ids=output,
            shape=shape,
        )
        with self.assertRaisesRegex(ValueError, "complete previous"):
            validate_turn_transition(
                previous_conversation_tokens=history,
                prompt_token_ids=[-1, *prompt[1:]],
                output_token_ids=output,
                shape=shape,
            )


if __name__ == "__main__":
    unittest.main()
