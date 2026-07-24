# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend-specific extra kwargs needed to call a VLM's forward()/generate().

Qwen 3.5 (unlike Qwen3-VL/Cosmos-Reason2) requires an explicit `mm_token_type_ids`
tensor -- a per-token 0/1(/2) marker of text vs. image vs. video tokens, used to
compute its multimodal RoPE -- passed alongside `input_ids`. Calling it without
one either raises (`mm_token_type_ids is missing`) or, observed in practice,
silently corrupts the vision position-embedding lookup and crashes with a CUDA
device-side assert deep in `get_vision_bilinear_indices_and_weights`.

`alpamayo`'s processor pipeline (`alpamayo.processor.qwen_processor`) builds
`input_ids` by string-substituting image placeholder tokens into a chat-template
string and tokenizing the result directly -- it never calls the high-level
`AutoProcessor.__call__(text=..., images=...)` path that would compute
`mm_token_type_ids` itself. Since which positions are image/video tokens is
already fully determined by `input_ids` (via the VLM's own `image_token_id` /
`video_token_id`), it's cheap to derive rather than needing changes to that
(shared, multi-recipe) processor pipeline.
"""

import torch


# Backends confirmed (Phase 0/4 testing) to require mm_token_type_ids. Gated
# explicitly by class name rather than just "has an image_token_id", since
# Qwen3-VL/Cosmos-Reason2 also expose `image_token_id` on their config but were
# never tested against/don't need this extra kwarg -- passing it unconditionally
# to every backend risks an unexpected-kwarg break for those, for no benefit.
_NEEDS_MM_TOKEN_TYPE_IDS = {"Qwen3_5ForConditionalGeneration"}


def build_extra_vlm_kwargs(vlm: torch.nn.Module, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return any extra kwargs this specific `vlm` needs alongside `input_ids`.

    No-op (empty dict) for backends that don't need anything extra.
    """
    if type(vlm).__name__ not in _NEEDS_MM_TOKEN_TYPE_IDS:
        return {}
    image_token_id = vlm.config.image_token_id
    mm_token_type_ids = (input_ids == image_token_id).long()
    video_token_id = getattr(vlm.config, "video_token_id", None)
    if video_token_id is not None:
        mm_token_type_ids = mm_token_type_ids + 2 * (input_ids == video_token_id).long()
    return {"mm_token_type_ids": mm_token_type_ids}
