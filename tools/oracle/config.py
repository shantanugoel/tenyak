"""Tiny, feature-complete Qwen4-MoE configuration used by the correctness oracle.

The tiny model is *not* a scaled-down toy that drops features: it exercises every
mechanism the real ``Qwen/Qwen4-35B-A3B`` checkpoint uses, so a diff against the
tiny goldens exercises the same code paths as a diff against the real ones.

Feature coverage (tiny value -> upstream value):

===============================  ==============  ==============================
mechanism                        tiny            real (Qwen4-35B-A3B)
===============================  ==============  ==============================
decoder layers                   4               40
``layer_types``                  3x linear + 1x  10x linear + 1x indexed
                                 indexed          (repeat of 4)
hyper-connections ``hc_count``   4               4
``hc_lowrank``                   32              256
Gated DeltaNet heads             4 v / 2 k       32 v / 16 k
DeltaNet head dim                16              128
DeltaNet conv kernel             4               4
DeltaNet recurrent state         [1,4,16,16]     [1,32,128,128] (fp32)
QSA attention heads              4 q / 2 kv      16 q / 2 kv
QSA head dim                     64              256
QSA indexer                      4 q / 1 kv      4 q / 1 kv
QSA indexer head dim             32              128
QSA budget / compress ratio      32 / 4          2048 / 4
MoE experts / top-k              8 / 2           256 / 8
MoE intermediate                 32              512
PLE layer (1-indexed)            2               2
``ngram_size`` / heads per ngram 3 / 8           3 / 8
``ngram_vocab_size_base``        64              10000000
``split_ngram_parts``            4               128
partial RoPE factor              0.25            0.25
mRoPE sections                   [11, 11, 10]    [11, 11, 10]
===============================  ==============  ==============================

``ngram_vocab_size_base`` is small on purpose: the upstream hash picks the *n*-th
prime strictly greater than ``base - 1`` for each of the 16 hash heads, so a small
base keeps the n-gram table tiny (1664 rows) while keeping the *exact* prime
vocabulary sizes, offsets and multipliers of the upstream algorithm.
"""

from __future__ import annotations

from transformers.models.qwen4_moe.configuration_qwen4_moe import (
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
)

# ---------------------------------------------------------------------------
# Tiny model constants
# ---------------------------------------------------------------------------

TINY_SEED = 1234

TINY_VOCAB_SIZE = 256
TINY_HIDDEN_SIZE = 128
TINY_NUM_LAYERS = 4
TINY_LAYER_TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
TINY_HC_COUNT = 4
TINY_HC_LOWRANK = 32

TINY_NUM_ATTENTION_HEADS = 4
TINY_NUM_KV_HEADS = 2
TINY_HEAD_DIM = 64

TINY_LINEAR_NUM_VALUE_HEADS = 4
TINY_LINEAR_NUM_KEY_HEADS = 2
TINY_LINEAR_KEY_HEAD_DIM = 16
TINY_LINEAR_VALUE_HEAD_DIM = 16
TINY_LINEAR_CONV_KERNEL = 4

TINY_INDEXER_N_HEADS = 4
TINY_INDEXER_KV_HEADS = 1
TINY_INDEXER_HEAD_DIM = 32
TINY_INDEXER_BUDGET = 32
TINY_INDEXER_COMPRESS_RATIO = 4

TINY_NUM_EXPERTS = 8
TINY_NUM_EXPERTS_PER_TOK = 2
TINY_MOE_INTERMEDIATE_SIZE = 32
TINY_SHARED_EXPERT_INTERMEDIATE_SIZE = 32

TINY_PLE_LAYER_IDS = [2]  # 1-indexed -> decoder layer index 1 (a linear_attention layer)
TINY_NGRAM_SIZE = 3
TINY_HEADS_PER_NGRAM = 8
TINY_NGRAM_VOCAB_SIZE_BASE = 64
TINY_MAKE_NGRAM_VOCAB_DIVISIBLE_BY = 128
TINY_SPLIT_NGRAM_PARTS = 4

TINY_ROPE_THETA = 10_000_000.0
TINY_PARTIAL_ROTARY_FACTOR = 0.25
TINY_MROPE_SECTION = [11, 11, 10]

TINY_BOS_TOKEN_ID = 0
TINY_EOS_TOKEN_ID = 1
TINY_IMAGE_TOKEN_ID = 2
TINY_VIDEO_TOKEN_ID = 3
TINY_VISION_START_TOKEN_ID = 4
TINY_VISION_END_TOKEN_ID = 5


def tiny_text_config(dtype: str = "bfloat16") -> Qwen4MoeTextConfig:
    """Return the text config of the tiny model.

    ``layer_types`` deliberately uses the upstream spelling ``"full_attention"``:
    ``Qwen4MoeTextConfig.__post_init__`` rewrites it to ``"indexed_attention"``,
    exactly like it does for the real checkpoint's ``config.json``.
    """
    return Qwen4MoeTextConfig(
        vocab_size=TINY_VOCAB_SIZE,
        hidden_size=TINY_HIDDEN_SIZE,
        num_hidden_layers=TINY_NUM_LAYERS,
        layer_types=list(TINY_LAYER_TYPES),
        num_attention_heads=TINY_NUM_ATTENTION_HEADS,
        num_key_value_heads=TINY_NUM_KV_HEADS,
        head_dim=TINY_HEAD_DIM,
        hidden_act="silu",
        max_position_embeddings=4096,
        intermediate_size=64,
        moe_intermediate_size=TINY_MOE_INTERMEDIATE_SIZE,
        shared_expert_intermediate_size=TINY_SHARED_EXPERT_INTERMEDIATE_SIZE,
        num_experts=TINY_NUM_EXPERTS,
        num_experts_per_tok=TINY_NUM_EXPERTS_PER_TOK,
        norm_topk_prob=True,
        output_router_logits=False,
        router_aux_loss_coef=0.001,
        attention_bias=False,
        attention_dropout=0.0,
        use_cache=True,
        tie_word_embeddings=False,
        pad_token_id=None,
        bos_token_id=TINY_BOS_TOKEN_ID,
        eos_token_id=TINY_EOS_TOKEN_ID,
        # hyper-connections
        hc_count=TINY_HC_COUNT,
        hc_lowrank=TINY_HC_LOWRANK,
        # per-layer embedding (n-gram)
        ple_layer_ids=list(TINY_PLE_LAYER_IDS),
        ple_embed_dim=TINY_HIDDEN_SIZE,
        ple_conv_kernel_size=4,
        ngram_size=TINY_NGRAM_SIZE,
        heads_per_ngram=TINY_HEADS_PER_NGRAM,
        ngram_vocab_size_base=TINY_NGRAM_VOCAB_SIZE_BASE,
        make_ngram_vocab_size_divisible_by=TINY_MAKE_NGRAM_VOCAB_DIVISIBLE_BY,
        seed=TINY_SEED,
        split_ngram_parts=TINY_SPLIT_NGRAM_PARTS,
        # linear attention
        linear_conv_kernel_dim=TINY_LINEAR_CONV_KERNEL,
        linear_key_head_dim=TINY_LINEAR_KEY_HEAD_DIM,
        linear_value_head_dim=TINY_LINEAR_VALUE_HEAD_DIM,
        linear_num_key_heads=TINY_LINEAR_NUM_KEY_HEADS,
        linear_num_value_heads=TINY_LINEAR_NUM_VALUE_HEADS,
        output_gate_type="sigmoid",
        # QSA indexer
        indexer_n_heads=TINY_INDEXER_N_HEADS,
        indexer_kv_heads=TINY_INDEXER_KV_HEADS,
        indexer_head_dim=TINY_INDEXER_HEAD_DIM,
        indexer_budget=TINY_INDEXER_BUDGET,
        indexer_compress_ratio=TINY_INDEXER_COMPRESS_RATIO,
        # rope
        rope_parameters={
            "rope_type": "default",
            "rope_theta": TINY_ROPE_THETA,
            "partial_rotary_factor": TINY_PARTIAL_ROTARY_FACTOR,
            "mrope_section": list(TINY_MROPE_SECTION),
            "mrope_interleaved": True,
        },
        rms_norm_eps=1e-6,
        initializer_range=0.02,
        dtype=dtype,
    )


def tiny_vision_config(dtype: str = "bfloat16") -> Qwen4MoeVisionConfig:
    """A minimal vision tower so that ``Qwen4MoeForConditionalGeneration`` is complete.

    The engine under test is text-only, but the upstream class always instantiates a
    vision tower, so the tiny checkpoint mirrors the real checkpoint's layout
    (``model.visual.*`` tensors present in ``model.safetensors``).
    """
    return Qwen4MoeVisionConfig(
        depth=2,
        hidden_size=64,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=TINY_HIDDEN_SIZE,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=2304,
        hidden_act="gelu_pytorch_tanh",
        initializer_range=0.02,
        dtype=dtype,
    )


def tiny_config(dtype: str = "bfloat16") -> Qwen4MoeConfig:
    """Return the full ``Qwen4MoeConfig`` of the tiny model."""
    return Qwen4MoeConfig(
        text_config=tiny_text_config(dtype=dtype),
        vision_config=tiny_vision_config(dtype=dtype),
        image_token_id=TINY_IMAGE_TOKEN_ID,
        video_token_id=TINY_VIDEO_TOKEN_ID,
        vision_start_token_id=TINY_VISION_START_TOKEN_ID,
        vision_end_token_id=TINY_VISION_END_TOKEN_ID,
        tie_word_embeddings=False,
        dtype=dtype,
    )
