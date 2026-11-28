"""Single-request Qwen3 KV eviction with original RoPE positions (Transformers 4.57.1)."""
import contextlib
import math
import time
import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


class EvictionEngine:
    def __init__(self, model, policy, capacity=None, seed=0, retention=None):
        if policy not in {'full_kv', 'fifo', 'random', 'h2o'}:
            raise ValueError(policy)
        self.model, self.policy, self.capacity = model, policy, capacity
        if retention is not None and not 0 < retention <= 1:
            raise ValueError('Retention must be in (0, 1]')
        self.retention = retention
        self.scores, self.positions = {}, {}
        self.generator = torch.Generator(device=model.device).manual_seed(seed)
        self.logical_positions = None
        self.native_attention = ALL_ATTENTION_FUNCTIONS['sdpa']

    def attention(self, module, query, key, value, attention_mask, **kwargs):
        result = self.native_attention(module, query, key, value, attention_mask, **kwargs)
        layer = module.layer_idx
        heads, length = key.shape[1:3]
        logical_positions = self.logical_positions.to(key.device)
        new = logical_positions[None, :].expand(heads, -1)
        self.positions[layer] = torch.cat((self.positions[layer], new), -1) if layer in self.positions else new.clone()
        if self.policy != 'h2o':
            return result
        qlen, groups = query.shape[2], query.shape[1] // heads
        scores = torch.zeros((heads, length), device=key.device, dtype=torch.float32)
        if layer in self.scores:
            scores[:, :self.scores[layer].shape[-1]] = self.scores[layer]
        # Chunk the diagnostic score calculation; never materialize a full n*n matrix.
        for start in range(0, qlen, 128):
            stop = min(qlen, start + 128)
            q = query[:, :, start:stop].reshape(1, heads, groups, stop-start, query.shape[-1])
            weights = torch.matmul(q, key[:, :, None].transpose(-1, -2)).float() * kwargs['scaling']
            causal = self.positions[layer][:, None, :] > logical_positions[start:stop][None, :, None]
            weights.masked_fill_(causal[None, :, None], -torch.inf)
            if attention_mask is not None:
                mask = attention_mask[..., start:stop, :length]
                if mask.shape[1] not in (1, query.shape[1]):
                    raise ValueError('Unsupported attention mask')
                mask = mask.expand(1, query.shape[1], stop-start, length).reshape(1, heads, groups, stop-start, length)
                if mask.dtype == torch.bool:
                    weights.masked_fill_(~mask, -torch.inf)
                else:
                    weights += mask
            scores += weights.softmax(-1).sum(dim=(0, 2, 3))
        self.scores[layer] = scores
        return result

    @contextlib.contextmanager
    def installed(self):
        ALL_ATTENTION_FUNCTIONS.register('sdpa', self.attention)
        try:
            yield
        finally:
            ALL_ATTENTION_FUNCTIONS.register('sdpa', self.native_attention)

    def prune(self, cache):
        events = []
        if self.policy == 'full_kv':
            return events
        if self.retention is not None:
            # Uniform head dimensions: metadata per retained entry is int64 position
            # plus float32 accumulated H2O score. Full reference counts KV only.
            layer = cache.layers[0]
            per_entry = 2 * layer.keys.shape[-1] * layer.keys.element_size()
            metadata = 8 + (4 if self.policy == 'h2o' else 0)
            processed = int(self.logical_positions[-1].item()) + 1
            self.capacity = math.floor(self.retention * processed * per_entry / (per_entry + metadata))
            if self.capacity < 1:
                raise ValueError('Retention budget cannot fit one KV entry plus metadata')
        for layer_id, layer in enumerate(cache.layers):
            length = layer.keys.shape[2]
            if length <= self.capacity:
                continue
            heads, dim = layer.keys.shape[1], layer.keys.shape[-1]
            recent = self.capacity if self.policy == 'fifo' else self.capacity // 2
            older = length - recent
            count = self.capacity - recent
            if self.policy == 'fifo':
                chosen = torch.empty((heads, 0), device=layer.keys.device, dtype=torch.long)
            elif self.policy == 'h2o':
                # Stable descending order over reversed positions prefers newer ties.
                importance = self.scores[layer_id][:, :older]
                chosen = older-1-torch.argsort(importance.flip(-1), dim=-1, descending=True, stable=True)[:, :count]
            else:
                importance = torch.rand((heads, older), generator=self.generator, device=layer.keys.device)
                chosen = importance.topk(count, dim=-1).indices
            tail = torch.arange(older, length, device=chosen.device)[None, :].expand(heads, -1)
            keep = torch.cat((chosen, tail), -1).sort(-1).values
            removed = torch.ones((heads, length), dtype=torch.bool, device=keep.device)
            removed.scatter_(1, keep, False)
            oldpos = self.positions[layer_id]
            removed_positions = oldpos[removed].reshape(heads, length-self.capacity).cpu().tolist()
            for head, positions in enumerate(removed_positions):
                events.append({'action':'evict', 'layer':layer_id, 'kv_head':head, 'positions':positions,
                               'bytes':len(positions)*2*dim*layer.keys.element_size()})
            index = keep[None, :, :, None].expand(1, heads, self.capacity, dim)
            layer.keys = layer.keys.gather(2, index)
            layer.values = layer.values.gather(2, index)
            self.positions[layer_id] = oldpos.gather(1, keep)
            if self.policy == 'h2o':
                self.scores[layer_id] = self.scores[layer_id].gather(1, keep)
        return events

    def state(self, cache):
        payload = sum(x.keys.numel()*x.keys.element_size()+x.values.numel()*x.values.element_size() for x in cache.layers)
        metadata = sum(x.numel()*x.element_size() for x in [*self.positions.values(), *self.scores.values()])
        return payload, metadata

    @torch.inference_mode()
    def generate(self, ids, max_new_tokens, deadline, eos_ids, constraint=None, progress=None, should_stop=None, collect_steps=True):
        cache = DynamicCache(config=self.model.config)
        steps, output = [], []
        self.logical_positions = torch.arange(ids.shape[1], device=ids.device)
        with self.installed():
            logits = self.model(input_ids=ids, past_key_values=cache, position_ids=self.logical_positions[None], use_cache=True, logits_to_keep=1).logits[:, -1]
            events = self.prune(cache)
            payload, meta = self.state(cache)
            initial = {'step':0, 'token_id':None, 'retained_kv_bytes':payload, 'metadata_bytes':meta, 'evictions':events}
            if collect_steps: steps.append(initial)
            if progress: progress(output, initial)
            finish = 'length'
            i = 0
            while max_new_tokens is None or i < max_new_tokens:
                if should_stop and should_stop():
                    finish = 'user_stop'; break
                if time.time() >= deadline:
                    finish = 'deadline'; break
                if constraint is not None:
                    constraint.mask(logits)
                token = int(logits.argmax(-1).item())
                if constraint is not None:
                    constraint.accept(token)
                if token in eos_ids:
                    finish = 'eos'; break
                if ids.shape[1]+i >= self.model.config.max_position_embeddings:
                    finish = 'position_limit'; break
                output.append(token)
                # These logits predict output i+2. Pruning affects the NEXT forward,
                # which consumes output i+2 and predicts output i+3 (1-based).
                self.logical_positions = torch.tensor([ids.shape[1]+i], device=ids.device)
                logits = self.model(input_ids=torch.tensor([[token]], device=ids.device), past_key_values=cache,
                                    position_ids=self.logical_positions[None], use_cache=True, logits_to_keep=1).logits[:, -1]
                events = self.prune(cache)
                payload, meta = self.state(cache)
                step = {'step':i+1, 'token_id':token, 'retained_kv_bytes':payload, 'metadata_bytes':meta, 'evictions':events}
                if collect_steps: steps.append(step)
                if progress: progress(output, step)
                i += 1
        return output, steps, finish
