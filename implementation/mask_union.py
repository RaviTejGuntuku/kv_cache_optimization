"""Union of token-mask languages without modifying logits of accepted tokens."""


class MaskUnion:
    def __init__(self, masks):
        self.masks = list(masks)
        self.allowed = [None] * len(self.masks)
        self.position = 0

    def __call__(self, scores, generated):
        import torch
        if len(generated) not in (self.position, self.position + 1):
            raise ValueError('NONSEQUENTIAL_MASK_CALL')
        if len(generated) == self.position + 1:
            token = generated[-1]
            for i, allowed in enumerate(self.allowed):
                if self.masks[i] is not None and (allowed is None or not allowed[token].item()):
                    if hasattr(self.masks[i], 'cancel'):
                        self.masks[i].cancel()
                    self.masks[i] = None
            self.position += 1
        result = torch.full_like(scores, -float('inf'))
        for i, mask in enumerate(self.masks):
            if mask is not None:
                candidate = mask(scores.clone(), generated)
                self.allowed[i] = torch.isfinite(candidate[0])
                result = torch.maximum(result, candidate)
        return result

    def cancel(self):
        for mask in self.masks:
            if mask is not None and hasattr(mask, 'cancel'):
                mask.cancel()
        self.masks = [None] * len(self.masks)
