# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiDraft: Long-context speculative decoding with hierarchical drafter KV."""

from vllm.v1.worker.gpu.spec_decode.hidraft.runtime import (
    HiDraftRuntime,
    maybe_create_hidraft_runtime,
)

__all__ = [
    "HiDraftRuntime",
    "maybe_create_hidraft_runtime",
]
