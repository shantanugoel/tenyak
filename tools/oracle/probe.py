"""Observation-only hooks that capture the Qwen4-MoE internals we want to diff.

Nothing in this module changes the model's behaviour: every hook only *reads* the
inputs/outputs that upstream already computed.  That matters, because upstream
uses a couple of tie-sensitive operations (notably ``Tensor.topk`` inside the QSA
indexer) whose results we must not perturb.

Captured per forward pass
-------------------------
``layer_in`` / ``layer_out``
    The input and output hidden states of every decoder layer.  Note that the
    residual stream is ``hc_count * hidden_size`` wide (hyper-connections), so
    these are *not* the ``hidden_size``-wide tensors that feed the LM head.
``router``
    ``(logits, softmax_probs, topk_indices, topk_weights)`` of the MoE router.
    ``topk_weights`` are the *normalised* routing weights (because
    ``norm_topk_prob`` is on), i.e. exactly what multiplies the expert outputs.
``indexer``
    The physical KV indices selected by the QSA indexer, shape
    ``(batch, queries, budget + compress_ratio - 1)``.  ``-1`` marks "no token".
``ngram_ids`` / ``ngram_embed``
    The n-gram embedding row ids that PLE gathered (captured from the
    ``nn.Embedding`` call, so they are the *actual* ids, not a re-derivation) and
    the resulting embeddings.
``gdn``
    Per-layer Gated DeltaNet internals, read off the submodules: the four
    ``in_proj_*`` outputs, the raw ``conv1d`` output (before the SiLU), the
    pre-norm ``core`` attention output and its ``gate`` (both read from the
    gated-RMSNorm's inputs), the gated-RMSNorm output, and ``out_proj``.
    These exist so a mismatch can be localised to a single stage instead of
    only being visible at the layer output.
"""

from __future__ import annotations

import torch
from torch import nn


class OracleProbe:
    """Installs forward hooks on a ``Qwen4MoeForConditionalGeneration``."""

    def __init__(self, model):
        self.model = model
        self.text_model = model.model.language_model
        self.config = self.text_model.config
        self.layer_types = list(self.config.layer_types)

        self.layer_in: dict[int, torch.Tensor] = {}
        self.layer_out: dict[int, torch.Tensor] = {}
        self.router: dict[int, dict[str, torch.Tensor]] = {}
        self.indexer: dict[int, torch.Tensor] = {}
        self.ngram_ids: dict[int, torch.Tensor] = {}
        self.ngram_embed: dict[int, torch.Tensor] = {}
        self.gdn: dict[int, dict[str, torch.Tensor]] = {}
        self.mlp_out: dict[int, torch.Tensor] = {}
        self.moe_parts: dict[int, dict[str, torch.Tensor]] = {}
        self.final_hidden: torch.Tensor | None = None
        self.position_ids: torch.Tensor | None = None
        self.rope_cos: torch.Tensor | None = None
        self.rope_sin: torch.Tensor | None = None

        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    # -- lifecycle ---------------------------------------------------------
    def install(self) -> "OracleProbe":
        mixer = getattr(self.text_model, "hyper_connection_mixer", None)
        if mixer is not None:
            self._handles.append(mixer.register_forward_hook(self._make_mixer_hook()))
        rotary = getattr(self.text_model, "rotary_emb", None)
        if rotary is not None:
            self._handles.append(rotary.register_forward_hook(self._make_rope_hook()))
        for idx, layer in enumerate(self.text_model.layers):
            self._handles.append(
                layer.register_forward_pre_hook(self._make_layer_pre_hook(idx), with_kwargs=False)
            )
            self._handles.append(layer.register_forward_hook(self._make_layer_hook(idx)))

            if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
                self._handles.append(
                    layer.mlp.gate.register_forward_hook(self._make_router_hook(idx))
                )
            if hasattr(layer, "mlp"):
                self._handles.append(
                    layer.mlp.register_forward_hook(self._make_mlp_hook(idx))
                )
            for attr, key in (("experts", "experts"), ("shared_expert", "shared_expert")):
                mod = getattr(getattr(layer, "mlp", None), attr, None)
                if mod is not None:
                    self._handles.append(
                        mod.register_forward_hook(self._make_moe_part_hook(idx, key))
                    )
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "indexer"):
                self._handles.append(
                    layer.self_attn.indexer.register_forward_hook(self._make_indexer_hook(idx))
                )
            gdn = getattr(layer, "linear_attn", None)
            if gdn is not None:
                for attr, key in (
                    ("in_proj_qkv", "qkv"),
                    ("in_proj_z", "z"),
                    ("in_proj_b", "b"),
                    ("in_proj_a", "a"),
                    ("conv1d", "conv"),
                    ("norm", "norm_out"),
                    ("out_proj", "out"),
                ):
                    mod = getattr(gdn, attr, None)
                    if mod is not None:
                        self._handles.append(
                            mod.register_forward_hook(self._make_gdn_hook(idx, key))
                        )
                if hasattr(gdn, "norm"):
                    self._handles.append(
                        gdn.norm.register_forward_pre_hook(
                            self._make_gdn_pre_hook(idx), with_kwargs=False
                        )
                    )
            ple = getattr(layer, "ple", None)
            if ple is not None and hasattr(ple, "ple_embedding"):
                emb = ple.ple_embedding.ngram_embedding
                self._handles.append(
                    emb.register_forward_pre_hook(self._make_ngram_pre_hook(idx), with_kwargs=False)
                )
                self._handles.append(emb.register_forward_hook(self._make_ngram_hook(idx)))
        return self

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "OracleProbe":
        return self.install()

    def __exit__(self, *exc) -> None:
        self.remove()

    def reset(self) -> None:
        self.layer_in.clear()
        self.layer_out.clear()
        self.router.clear()
        self.indexer.clear()
        self.ngram_ids.clear()
        self.ngram_embed.clear()
        self.gdn.clear()
        self.mlp_out.clear()
        self.moe_parts.clear()
        self.final_hidden = None
        self.position_ids = None
        self.rope_cos = None
        self.rope_sin = None

    # -- hook factories ----------------------------------------------------
    def _make_mixer_hook(self):
        def hook(module, args, output):
            if isinstance(output, torch.Tensor):
                self.final_hidden = output.detach().clone()

        return hook

    def _make_rope_hook(self):
        def hook(module, args, output):
            # `Qwen4MoeTextRotaryEmbedding.forward(x, position_ids)` -> (cos, sin)
            if len(args) >= 2 and isinstance(args[1], torch.Tensor):
                self.position_ids = args[1].detach().clone()
            if isinstance(output, tuple) and len(output) == 2:
                self.rope_cos = output[0].detach().clone()
                self.rope_sin = output[1].detach().clone()

        return hook

    def _make_layer_pre_hook(self, idx: int):
        def hook(module, args):
            if args and isinstance(args[0], torch.Tensor):
                # Clone: a decoder layer returns the very tensor object it was
                # given, so `layer_out[i]` and `layer_in[i + 1]` would otherwise
                # alias the same storage.
                self.layer_in[idx] = args[0].detach().clone()

        return hook

    def _make_layer_hook(self, idx: int):
        def hook(module, args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if isinstance(tensor, torch.Tensor):
                self.layer_out[idx] = tensor.detach().clone()

        return hook

    def _make_router_hook(self, idx: int):
        def hook(module, args, output):
            if not isinstance(output, tuple) or len(output) < 3:
                return
            logits, scores, indices = output[0], output[1], output[2]
            # ``router_probs`` is the softmax over all experts; it is not returned
            # by the router, so recompute it from the fp32 logits (the router
            # itself computes the softmax in fp32).
            probs = torch.softmax(logits.float(), dim=-1)
            self.router[idx] = {
                "logits": logits,
                "probs": probs,
                "topk_indices": indices,
                "topk_weights": scores,
            }

        return hook

    def _make_indexer_hook(self, idx: int):
        def hook(module, args, output):
            if isinstance(output, torch.Tensor):
                self.indexer[idx] = output.detach().clone()

        return hook

    def _make_ngram_pre_hook(self, idx: int):
        def hook(module, args):
            if args and isinstance(args[0], torch.Tensor):
                self.ngram_ids[idx] = args[0].detach().clone()

        return hook

    def _make_ngram_hook(self, idx: int):
        def hook(module, args, output):
            if isinstance(output, torch.Tensor):
                # Upstream flattens the per-head embedding dims before using it:
                #   `self.ngram_embedding(ngram_ids).to(...).flatten(-2)`
                self.ngram_embed[idx] = output.detach().clone().flatten(-2)

        return hook

    def _make_moe_part_hook(self, idx: int, key: str):
        def hook(module, args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if isinstance(tensor, torch.Tensor):
                self.moe_parts.setdefault(idx, {})[key] = tensor.detach().clone()

        return hook

    def _make_mlp_hook(self, idx: int):
        def hook(module, args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if isinstance(tensor, torch.Tensor):
                self.mlp_out[idx] = tensor.detach().clone()

        return hook

    def _make_gdn_hook(self, idx: int, key: str):
        def hook(module, args, output):
            if isinstance(output, torch.Tensor):
                self.gdn.setdefault(idx, {})[key] = output.detach().clone()

        return hook

    def _make_gdn_pre_hook(self, idx: int):
        def hook(module, args):
            # `Qwen4MoeTextRMSNormGated.forward(hidden_states, gate)`
            if len(args) >= 2 and isinstance(args[0], torch.Tensor):
                entry = self.gdn.setdefault(idx, {})
                entry["core"] = args[0].detach().clone()
                entry["gate"] = args[1].detach().clone()

        return hook


def selected_group_indices(topk_indices: torch.Tensor, budget: int, compress_ratio: int) -> torch.Tensor:
    """Recover the *block* (group) indices that the QSA indexer selected.

    ``topk_indices`` is laid out as ``[group_budget * compress_ratio | tail]``
    where the first part is ``group_index * compress_ratio + offset`` and the tail
    holds the (up to ``compress_ratio - 1``) tokens of the unfinished group.  The
    group index of an entry is therefore ``index // compress_ratio``.

    Returns a tensor of shape ``(batch, queries, budget // compress_ratio)``.
    """
    group_budget = budget // compress_ratio
    head = topk_indices[..., : group_budget * compress_ratio]
    head = head.reshape(*topk_indices.shape[:-1], group_budget, compress_ratio)
    return head[..., 0].div(compress_ratio, rounding_mode="floor")
