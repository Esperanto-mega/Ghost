"""Response-only projection for the Qwen2 checkpoints used by Ghost."""

import torch
import torch.nn.functional as F
from transformers import Qwen2ForCausalLM as BaseQwen2ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast


class ResponseCollator:
    def __init__(self, collator):
        self.collator = collator

    def __call__(self, batch):
        inputs = self.collator(batch)
        # Compute the ragged indices on CPU. Column t predicts label t + 1.
        labels = inputs["labels"]
        rows, cols = labels[:, 1:].ne(-100).nonzero(as_tuple=True)
        if "negative_labels" in inputs:
            neg = inputs.pop("negative_labels")
            nr, nc = neg[:, 1:].ne(-100).nonzero(as_tuple=True)
            inputs["negative_targets"] = neg[nr, nc + 1]
            rows = torch.cat((rows, nr + labels.size(0)))
            cols = torch.cat((cols, nc))
            # Both halves are right padded. Extending them preserves the indices.
            width = max(labels.size(1), neg.size(1))
            for key, value in (("input_ids", self.collator.tokenizer.pad_token_id),
                               ("attention_mask", 0)):
                halves = (inputs[key], inputs.pop("negative_" + key))
                inputs[key] = torch.cat([F.pad(x, (0, width - x.size(1)), value=value)
                                         for x in halves])
        inputs["response_positions"] = torch.stack((rows, cols))
        return inputs


class Qwen2ForCausalLM(BaseQwen2ForCausalLM):
    # Retain the standard architecture name and keys for AutoModel checkpoints.
    def forward(self, input_ids=None, attention_mask=None, labels=None, *,
                response_positions=None, negative_targets=None, ul_alpha=1.0,
                num_items_in_batch=None, logits_to_keep=0, **kwargs):
        if response_positions is None:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask,
                                   labels=labels, logits_to_keep=logits_to_keep,
                                   num_items_in_batch=num_items_in_batch, **kwargs)

        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)[0]
        rows, cols = response_positions
        logits = self.lm_head(hidden[rows, cols])
        n = rows.numel() - (negative_targets.numel() if negative_targets is not None else 0)
        targets = labels[rows[:n], cols[:n] + 1]
        # Stage 1 passes the token count for the accumulation window. ULTrainer
        # uses independent per-microbatch means for positive and negative tokens.
        count = num_items_in_batch if num_items_in_batch is not None else n
        loss = F.cross_entropy(logits[:n].float(), targets, reduction="sum")
        loss = loss / (count.clamp_min(1) if torch.is_tensor(count) else max(count, 1))
        if negative_targets is not None and negative_targets.numel():
            log_probs = F.log_softmax(logits[n:], dim=-1)
            log_p = log_probs.gather(1, negative_targets[:, None]).squeeze(1)
            ul = -(1.0 - log_p.exp()).clamp_min(1e-5).log()
            loss = loss + ul_alpha * ul.float().mean()
        return CausalLMOutputWithPast(loss=loss)
