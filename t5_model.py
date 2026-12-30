"""TIGER-sized T5 with Ghost's token-averaged asymmetric unlikelihood loss."""

import torch
import torch.nn.functional as F
from transformers import T5Config, T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput, Seq2SeqLMOutput

from t5_data import index_fingerprint


def tiger_config(vocabulary, indices, max_his_len=20, ul_alpha=0.1):
    # TIGER, Section 4: 4 encoder/decoder layers, 6 x 64 attention, 128-d inputs.
    return T5Config(
        vocab_size=len(vocabulary), d_model=128, d_kv=64, d_ff=1024,
        num_layers=4, num_decoder_layers=4, num_heads=6,
        dropout_rate=0.1, feed_forward_proj="relu", tie_word_embeddings=True,
        pad_token_id=0, eos_token_id=1, decoder_start_token_id=0,
        ghost_sid_tokens=vocabulary.tokens,
        ghost_num_user_tokens=vocabulary.num_user_tokens,
        ghost_index_fingerprint=index_fingerprint(indices),
        ghost_max_his_len=max_his_len, ghost_ul_alpha=ul_alpha,
    )


class GhostT5ForConditionalGeneration(T5ForConditionalGeneration):
    def forward(self, input_ids=None, attention_mask=None, labels=None,
                negative_labels=None, num_items_in_batch=None, **kwargs):
        alpha = self.config.ghost_ul_alpha
        if labels is not None:
            kwargs.setdefault("use_cache", False)
        if negative_labels is None or alpha == 0:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask,
                                   labels=labels, **kwargs)

        negative_rows = negative_labels.ne(-100).any(dim=1).nonzero().flatten()
        if not negative_rows.numel():
            return super().forward(input_ids=input_ids, attention_mask=attention_mask,
                                   labels=labels, **kwargs)

        # Each history is encoded once; positive/negative decoders share its states.
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                               return_dict=True)
        batch_size = labels.size(0)
        rows = torch.cat((torch.arange(batch_size, device=labels.device), negative_rows))
        negative_labels = negative_labels.index_select(0, negative_rows)
        width = max(labels.size(1), negative_labels.size(1))
        positive = F.pad(labels, (0, width - labels.size(1)), value=-100)
        negative = F.pad(negative_labels, (0, width - negative_labels.size(1)), value=-100)
        decoder_labels = torch.cat((positive, negative))
        outputs = super().forward(
            encoder_outputs=BaseModelOutput(
                last_hidden_state=encoded.last_hidden_state.index_select(0, rows)),
            attention_mask=attention_mask.index_select(0, rows),
            decoder_input_ids=self._shift_right(decoder_labels),
            use_cache=False, return_dict=True,
        )
        logits = outputs.logits.float()
        nll = F.cross_entropy(logits[:batch_size].reshape(-1, logits.size(-1)),
                              positive.reshape(-1), ignore_index=-100)
        valid = negative.ne(-100)
        log_probs = F.log_softmax(logits[batch_size:][valid], dim=-1)
        log_p = log_probs.gather(1, negative[valid].unsqueeze(1)).squeeze(1)
        ul = -(1.0 - log_p.exp()).clamp_min(1e-5).log().mean()
        return Seq2SeqLMOutput(loss=nll + alpha * ul,
                               logits=outputs.logits[:batch_size, :labels.size(1)])
