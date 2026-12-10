"""Explicit protocol registry: the list of codecs the server serves.

A protocol is registered by adding it here, never by importing it somewhere for its side
effects. `default_codecs()` is what `stuntllm.server.build_app()` serves when it is given
nothing.
"""

from __future__ import annotations

from collections.abc import Sequence

from stuntllm.core.jobs import FileStore
from stuntllm.protocols.anthropic_batches.codec import AnthropicBatchesCodec
from stuntllm.protocols.anthropic_files.codec import AnthropicFilesCodec
from stuntllm.protocols.anthropic_messages.codec import AnthropicMessagesCodec
from stuntllm.protocols.base import Codec
from stuntllm.protocols.bedrock_async_invoke.codec import BedrockAsyncInvokeCodec
from stuntllm.protocols.bedrock_batch.codec import BedrockBatchCodec
from stuntllm.protocols.bedrock_converse.codec import BedrockConverseCodec
from stuntllm.protocols.bedrock_invoke.codec import BedrockInvokeCodec
from stuntllm.protocols.gemini_video.codec import GeminiVideoCodec
from stuntllm.protocols.openai_batch.codec import OpenAIBatchCodec
from stuntllm.protocols.openai_chat.codec import OpenAIChatCodec
from stuntllm.protocols.openai_embeddings.codec import OpenAIEmbeddingsCodec
from stuntllm.protocols.openai_files.codec import OpenAIFilesCodec
from stuntllm.protocols.openai_realtime.codec import OpenAIRealtimeCodec
from stuntllm.protocols.openai_responses.codec import OpenAIResponsesCodec
from stuntllm.protocols.openai_videos.codec import OpenAIVideosCodec


def default_codecs() -> Sequence[Codec]:
    """Every protocol this build serves."""
    files = FileStore()
    return (
        AnthropicMessagesCodec(),
        AnthropicFilesCodec(),
        AnthropicBatchesCodec(),
        OpenAIChatCodec(),
        OpenAIResponsesCodec(),
        OpenAIEmbeddingsCodec(),
        OpenAIFilesCodec(files),
        OpenAIBatchCodec(files),
        BedrockInvokeCodec(),
        BedrockConverseCodec(),
        BedrockBatchCodec(),
        BedrockAsyncInvokeCodec(),
        OpenAIVideosCodec(),
        GeminiVideoCodec(),
        OpenAIRealtimeCodec(),
    )
