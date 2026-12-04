"""A reference implementation of the MTP head, built on upstream's own modules.

`transformers` has **no** MTP support: `Qwen4MoeForConditionalGeneration` sets
``_keys_to_ignore_on_load_unexpected = [r"^mtp\\."]``, so the checkpoint's
``mtp.*`` weights are silently dropped and no reference numbers exist for
them.  This module therefore *assembles* the head from upstream's classes:

* ``Qwen4MoeTextGatedResidual``  — the hyper-connection mix/combine,
* ``Qwen4MoeTextAttention``      — the QSA sparse attention (indexer included),
* ``Qwen4MoeTextSparseMoeBlock`` — the 256-expert MoE plus the shared expert,
* ``Qwen4MoeTextRMSNorm``        — the Gemma-style ``1 + w`` norms.

so every number in the head comes from upstream's code path.  Only the wiring
is ours, and it follows the specification in ``docs/MTP.md`` (which is itself
reconstructed from vLLM's and SGLang's MTP implementations):

* the input is the **embedding of the token whose successor is predicted**,
  added to the **hc-wide hidden state** of the trunk (broadcast over the
  streams), after two ``1 + w`` RMSNorms;
* the hidden-side norm takes **one** RMS over all ``hc_count * hidden``
  elements (vLLM and SGLang agree; llama.cpp differs);
* ``fc_hidden``'s weight is **shared** by the ``hc_count`` streams;
* the head emits **two** tensors: ``sample_hidden`` (one stream, for the
  shared ``lm_head``) and ``multi_hidden`` (the pre-final-mixer hc-wide
  state, for the next draft step).

The head reads **one position ahead of the target**: row ``p`` fuses the
trunk's hidden state at position ``p`` with the embedding of the token at
position ``p + 1`` and predicts the token at position ``p + 2``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextAttention,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRMSNorm,
    Qwen4MoeTextSparseMoeBlock,
)

# The checkpoint's `mtp.*` names, mapped onto this module's parameter names.
#
#   mtp.fc_embedding.weight              -> fc_embedding.weight
#   mtp.pre_fc_norm_hidden.weight        -> pre_fc_norm_hidden.weight
#   mtp.layers.0.<x>                     -> <x>
#   mtp.hyper_connection_mixer.<x>       -> hyper_connection_mixer.<x>
def checkpoint_name_to_param(name: str) -> str | None:
    if not name.startswith("mtp."):
        return None
    rest = name[len("mtp.") :]
    if rest.startswith("layers.0."):
        rest = rest[len("layers.0.") :]
    return rest


class MtpHead(nn.Module):
    """The MTP head, assembled from upstream's modules."""

    def __init__(self, config, embed_tokens: nn.Embedding):
        super().__init__()
        self.config = config
        self.embed_tokens = embed_tokens
        h = config.hidden_size
        hc = config.hc_count
        hdim = hc * h

        # the two pre-FC norms: `1 + w`, one RMS over the whole width
        self.pre_fc_norm_embedding = Qwen4MoeTextRMSNorm(h, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen4MoeTextRMSNorm(hdim, eps=config.rms_norm_eps)
        # the two projections that fuse the embedding with the hidden state
        self.fc_embedding = nn.Linear(h, h, bias=False)
        self.fc_hidden = nn.Linear(h, h, bias=False)

        # the head's own decoder layer
        self.attn_hyper_connection = Qwen4MoeTextGatedResidual(config)
        self.mlp_hyper_connection = Qwen4MoeTextGatedResidual(config)
        self.self_attn = Qwen4MoeTextAttention(config, 0)
        self.mlp = Qwen4MoeTextSparseMoeBlock(config)
        # the final mixer collapses the multi stream into the lm_head's input
        self.hyper_connection_mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)

    # ------------------------------------------------------------------
    def load_checkpoint_weights(self, weights: dict[str, torch.Tensor]) -> None:
        """Load the checkpoint's `mtp.*` tensors into this module."""
        own = dict(self.named_parameters())
        own.update(dict(self.named_buffers()))
        missing = []
        for name, tensor in weights.items():
            if not name.startswith("mtp."):
                continue
            param = checkpoint_name_to_param(name)
            if param is None or param not in own:
                missing.append(name)
                continue
            target = own[param]
            if tuple(target.shape) != tuple(tensor.shape):
                raise ValueError(f"{name}: shape {tuple(tensor.shape)} != {tuple(target.shape)}")
            with torch.no_grad():
                target.copy_(tensor.to(target.dtype))
        if missing:
            raise ValueError(f"unexpected MTP tensors: {missing}")

    # ------------------------------------------------------------------
    def fuse(self, token_ids: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """The additive fusion: `fc_hidden(S~) + fc_embedding(x~)`.

        `hidden` is the trunk's pre-final-mixer hc-wide state, `[B, T, HC*H]`.
        """
        b, t, hdim = hidden.shape
        h = self.config.hidden_size
        hc = self.config.hc_count
        x = self.embed_tokens(token_ids)
        x = self.pre_fc_norm_embedding(x)
        s = self.pre_fc_norm_hidden(hidden)
        z = self.fc_embedding(x)
        f = self.fc_hidden(s.reshape(b * t, hc, h)).reshape(b, t, hc, h)
        return (f + z.unsqueeze(-2)).reshape(b, t, hdim)

    def forward(
        self,
        token_ids: torch.Tensor,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        cache,
        rotary_emb,
        capture: dict | None = None,
    ):
        """Run the head over `token_ids` / `hidden`.

        Returns `(sample_hidden, multi_hidden)`.  When `capture` is given, the
        head's own stage tensors are stored in it, so a check can pin the
        wiring *inside* the layer and not only at its two outputs.
        """
        b, t, hdim = hidden.shape
        hc = self.config.hc_count
        h = self.config.hidden_size

        fused = self.fuse(token_ids, hidden)
        pos_emb = rotary_emb(fused, position_ids)
        # the compression mask the indexer needs (a full sequence: the
        # cumulative valid-token counts)
        mask = create_compression_mask(
            self.config,
            fused,
            attention_mask=None,
            cache=cache,
            layer_idx=0,
        )

        mixed, hyper, inj = self.attn_hyper_connection(fused)
        attn_out, _ = self.self_attn(
            mixed,
            pos_emb,
            attention_mask=mask,
            cache=cache,
        )
        after_attn = hyper + (attn_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        mixed2, hyper2, inj2 = self.mlp_hyper_connection(after_attn)
        mlp_out = self.mlp(mixed2)
        multi_hidden = hyper2 + (mlp_out.unsqueeze(-2) * inj2.unsqueeze(-1)).flatten(-2)

        sample_hidden = self.hyper_connection_mixer(multi_hidden)
        assert sample_hidden.shape[-1] == h and multi_hidden.shape[-1] == hc * h
        if capture is not None:
            capture["attn_mixed"] = mixed
            capture["attn_block"] = attn_out
            capture["after_attn"] = after_attn
            capture["mlp_mixed"] = mixed2
            capture["mlp_block"] = mlp_out
        return sample_hidden, multi_hidden


def build_mtp_head(config, embed_tokens, weights: dict[str, torch.Tensor]) -> MtpHead:
    """Build the reference head and load the checkpoint's `mtp.*` weights."""
    head = MtpHead(config, embed_tokens)
    head.load_checkpoint_weights(weights)
    return head
