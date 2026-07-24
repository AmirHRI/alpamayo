# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cache helpers that work for both plain-attention VLM backbones (Qwen3-VL /
Cosmos-Reason2) and hybrid linear-attention backbones (e.g. Qwen 3.5's Gated
DeltaNet layers).

Standard KV-cache layers (`DynamicLayer`) track a per-position sequence and can
be cropped to an absolute target length. Linear-attention layers (e.g.
`LinearAttentionLayer`, used for Qwen 3.5's "linear_attention" `layer_types`)
track a running recurrent/conv state instead, which is not indexed by sequence
position: cropping them requires `activate_past_recording()` to have been armed
*before* the state was produced, and takes a negative "tokens to remove" delta
rather than an absolute length.

`activate_past_recording()` is a no-op for pure-KV caches (`DynamicLayer` has no
such method, and `Cache.activate_past_recording` skips layers that lack it), so
`prime_cache` / `crop_cache` are safe to call unconditionally regardless of VLM
backend.
"""

from typing import Any

from transformers import PreTrainedConfig
from transformers.cache_utils import Cache, DynamicCache, LinearAttentionCacheLayerMixin


def prime_cache(config: PreTrainedConfig) -> Cache:
    """Build a fresh cache for `config` with past-state recording armed.

    Pass the returned cache in as `past_key_values=` to the VLM's forward/
    generate call so that `crop_cache` can later roll it back correctly,
    whether or not the backbone has any linear-attention layers.
    """
    cache = DynamicCache(config=config)
    cache.activate_past_recording()
    return cache


def crop_cache(cache: Cache, target_length: int) -> None:
    """Crop `cache` back to `target_length`, handling linear-attention layers.

    `target_length` is an absolute sequence position (same convention as
    `Cache.crop`), not a delta. Requires the cache to have been built via
    `prime_cache` (or to otherwise already have past recording activated) if
    it contains any linear-attention layers.
    """
    current_length = cache.get_seq_length()
    delta = target_length - current_length
    for layer in cache.layers:
        if isinstance(layer, LinearAttentionCacheLayerMixin):
            if delta < 0:
                layer.crop(delta)
            # delta == 0: nothing to remove, and a linear-attention layer's
            # `crop` rejects a literal 0 in some versions, so skip the call.
        else:
            layer.crop(target_length)


def detach_cache_(cache: Cache) -> None:
    """In-place detach every tensor in `cache` from the autograd graph.

    Generalizes the existing `layer.keys.detach() / layer.values.detach()`
    pattern to also cover linear-attention layers' `conv_states` /
    `recurrent_states`, which are dicts of tensors rather than single
    `keys`/`values` attributes.
    """
    for layer in cache.layers:
        if isinstance(layer, LinearAttentionCacheLayerMixin):
            for state_dict in (layer.conv_states, layer.recurrent_states):
                for idx, tensor in state_dict.items():
                    if tensor is not None:
                        state_dict[idx] = tensor.detach()
        else:
            if getattr(layer, "keys", None) is not None:
                layer.keys = layer.keys.detach()
            if getattr(layer, "values", None) is not None:
                layer.values = layer.values.detach()
