from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable


MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
KV_BLOCK_TOKENS = 16
FULL_BATCH_SIZES = (1, 4, 8, 16, 32)
TURN_MULTIPLIERS = (1, 2, 6, 18, 54)
FULL_PREFILL_TOKENS = tuple(256 * multiplier for multiplier in TURN_MULTIPLIERS)
PILOT_BATCH_SIZES = (1, 4)


def scaled_prefill_schedule(base_unit: int, *, turns: int = 5) -> tuple[int, ...]:
    if base_unit <= 0 or base_unit % KV_BLOCK_TOKENS:
        raise ValueError("Base unit must be a positive multiple of 16 tokens")
    if not 1 <= turns <= len(TURN_MULTIPLIERS):
        raise ValueError(f"turns must be in [1, {len(TURN_MULTIPLIERS)}]")
    return tuple(base_unit * multiplier for multiplier in TURN_MULTIPLIERS[:turns])


@dataclass(frozen=True)
class TurnShape:
    turn: int
    new_input_tokens: int
    output_tokens: int
    reusable_tokens: int
    prompt_tokens: int
    reusable_blocks: int


@dataclass
class Conversation:
    conversation_id: str
    token_ids: list[int]

    def prompt_for_turn(self, new_input_token_ids: Iterable[int]) -> list[int]:
        return [*self.token_ids, *new_input_token_ids]

    def finish_turn(
        self,
        *,
        prompt_token_ids: Iterable[int],
        output_token_ids: Iterable[int],
    ) -> None:
        self.token_ids = [*prompt_token_ids, *output_token_ids]


def turn_shapes(prefill_tokens: Iterable[int]) -> tuple[TurnShape, ...]:
    reusable_tokens = 0
    shapes: list[TurnShape] = []
    for turn, prompt_tokens in enumerate(prefill_tokens, start=1):
        if prompt_tokens <= 0 or prompt_tokens % KV_BLOCK_TOKENS:
            raise ValueError("Each prefill length must be a positive multiple of 16 tokens")
        if prompt_tokens < reusable_tokens:
            raise ValueError("Prefill length cannot be shorter than the reusable history")
        new_tokens = prompt_tokens - reusable_tokens
        shapes.append(
            TurnShape(
                turn=turn,
                new_input_tokens=new_tokens,
                output_tokens=prompt_tokens,
                reusable_tokens=reusable_tokens,
                prompt_tokens=prompt_tokens,
                reusable_blocks=reusable_tokens // KV_BLOCK_TOKENS,
            )
        )
        reusable_tokens = prompt_tokens + prompt_tokens
    return tuple(shapes)


def deterministic_input_tokens(
    *,
    batch_size: int,
    turn: int,
    conversation_index: int,
    run_index: int,
    count: int,
    vocab_size: int,
    seed: int,
    forbidden_token_ids: Iterable[int] = (),
) -> list[int]:
    """Return exact-length, reproducible tokens with disjoint first blocks.

    The first block is drawn from a conversation-specific region. This makes
    accidental cross-conversation prefix hits impossible and easy to validate.
    Remaining tokens are pseudorandom because their semantics are irrelevant to
    the timing experiment.
    """

    if not 0 <= conversation_index < batch_size:
        raise ValueError("conversation_index must be in [0, batch_size)")
    if vocab_size < 4096:
        raise ValueError("vocab_size is unexpectedly small")
    forbidden = set(int(token_id) for token_id in forbidden_token_ids)
    usable_low = 1024
    usable_high = vocab_size
    first_block_index = run_index * batch_size + conversation_index
    if usable_high - usable_low < (first_block_index + 1) * KV_BLOCK_TOKENS:
        raise ValueError("Vocabulary is too small for disjoint first blocks")

    first_block_start = usable_low + first_block_index * KV_BLOCK_TOKENS
    first_block = list(range(first_block_start, first_block_start + KV_BLOCK_TOKENS))
    if forbidden.intersection(first_block):
        raise ValueError("A disjoint-prefix token is also a forbidden special token")

    rng = random.Random(
        (seed << 32)
        ^ (run_index << 24)
        ^ (batch_size << 16)
        ^ (turn << 8)
        ^ conversation_index
    )
    allowed = [token_id for token_id in range(usable_low, usable_high) if token_id not in forbidden]
    tail_count = max(0, count - KV_BLOCK_TOKENS)
    return [*first_block[:count], *(rng.choice(allowed) for _ in range(tail_count))]


def validate_disjoint_first_blocks(prompts: Iterable[list[int]]) -> None:
    blocks = [tuple(prompt[:KV_BLOCK_TOKENS]) for prompt in prompts]
    if any(len(block) != KV_BLOCK_TOKENS for block in blocks):
        raise ValueError("Every prompt must contain a complete first KV block")
    if len(blocks) != len(set(blocks)):
        raise ValueError("Conversations share a first KV block")


def validate_turn_transition(
    *,
    previous_conversation_tokens: list[int],
    prompt_token_ids: list[int],
    output_token_ids: list[int],
    shape: TurnShape,
) -> None:
    if prompt_token_ids[: shape.reusable_tokens] != previous_conversation_tokens:
        raise ValueError("Prompt does not reuse the complete previous prompt and response")
    if len(previous_conversation_tokens) != shape.reusable_tokens:
        raise ValueError("Previous conversation length does not match the turn schedule")
    if len(prompt_token_ids) != shape.prompt_tokens:
        raise ValueError("Prompt length does not match the turn schedule")
    if len(output_token_ids) != shape.output_tokens:
        raise ValueError("Forced output length does not match the turn schedule")
