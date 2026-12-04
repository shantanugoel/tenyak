"""Correctness oracle for the `tenyak-engine` Qwen4-MoE implementation.

This package produces *golden reference tensors* from the upstream Hugging Face
implementation of `Qwen4MoeForConditionalGeneration` so that the Rust+CUDA engine
can be diffed against it layer by layer.

Sub-modules
-----------
``tools.oracle.config``
    Builds the tiny (feature-complete, randomly initialised) model config.
``tools.oracle.tiny_model``
    Materialises ``tools/oracle/tiny-model/`` (HF layout: config.json + safetensors).
``tools.oracle.probe``
    Observation-only forward hooks that capture the internals we want to diff.
``tools.oracle.dump``
    CLI entry point: ``python -m tools.oracle.dump --model <dir> --out <dir>``.

Nothing in here is imported by the engine itself; this package is a developer tool.
"""

__all__ = ["config", "dump", "probe", "tiny_model"]
