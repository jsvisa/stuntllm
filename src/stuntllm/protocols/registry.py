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
from stuntllm.protocols.anthropic_models.codec import AnthropicModelsCodec
from stuntllm.protocols.azure_openai.codec import AzureOpenAICodec
from stuntllm.protocols.base import Codec
from stuntllm.protocols.bedrock_async_invoke.codec import BedrockAsyncInvokeCodec
from stuntllm.protocols.bedrock_batch.codec import BedrockBatchCodec
from stuntllm.protocols.bedrock_converse.codec import BedrockConverseCodec
from stuntllm.protocols.bedrock_invoke.codec import BedrockInvokeCodec
from stuntllm.protocols.bedrock_rerank.codec import BedrockRerankCodec
from stuntllm.protocols.gemini.codec import GeminiCodec
from stuntllm.protocols.gemini_video.codec import GeminiVideoCodec
from stuntllm.protocols.google_auth.codec import OAuthTokenCodec
from stuntllm.protocols.openai_audio.codec import OpenAIAudioCodec
from stuntllm.protocols.openai_batch.codec import OpenAIBatchCodec
from stuntllm.protocols.openai_chat.codec import OpenAIChatCodec
from stuntllm.protocols.openai_compatible.codec import OpenAICompatibleCodec
from stuntllm.protocols.openai_embeddings.codec import OpenAIEmbeddingsCodec
from stuntllm.protocols.openai_files.codec import OpenAIFilesCodec
from stuntllm.protocols.openai_images.codec import OpenAIImagesCodec
from stuntllm.protocols.openai_models.codec import OpenAIModelsCodec
from stuntllm.protocols.openai_realtime.codec import OpenAIRealtimeCodec
from stuntllm.protocols.openai_responses.codec import OpenAIResponsesCodec
from stuntllm.protocols.openai_videos.codec import OpenAIVideosCodec
from stuntllm.protocols.rerank.codec import RerankCodec
from stuntllm.protocols.system_one.codec import SystemOneCodec
from stuntllm.protocols.vertex_ai.codec import VertexAICodec


def default_codecs() -> Sequence[Codec]:
    """Every protocol this build serves."""
    files = FileStore()
    return (
        AnthropicMessagesCodec(),
        AnthropicFilesCodec(),
        AnthropicBatchesCodec(),
        AnthropicModelsCodec(),
        OpenAIChatCodec(),
        OpenAIResponsesCodec(),
        OpenAIEmbeddingsCodec(),
        OpenAIFilesCodec(files),
        OpenAIBatchCodec(files),
        OpenAIModelsCodec(),
        BedrockInvokeCodec(),
        BedrockConverseCodec(),
        BedrockBatchCodec(),
        BedrockAsyncInvokeCodec(),
        OpenAIVideosCodec(),
        GeminiVideoCodec(),
        OpenAIRealtimeCodec(),
        GeminiCodec(),
        VertexAICodec(),
        OpenAIImagesCodec(),
        OpenAIAudioCodec(),
        AzureOpenAICodec(),
        OpenAICompatibleCodec(),
        RerankCodec(),
        BedrockRerankCodec(),
        SystemOneCodec(),
        OAuthTokenCodec(),
    )
