# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for OmniChatCompletionResponse/StreamResponse metrics field."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.helpers.serving_chat import (
    build_serving_chat,
    collect_stream,
    make_request,
    make_text_omni_output,
    parse_sse_chunks,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_omni_chat_completion_response_metrics():
    """Test OmniChatCompletionResponse metrics field works correctly."""
    from vllm.entrypoints.serve.engine.protocol import UsageInfo

    from vllm_omni.entrypoints.openai.protocol.chat_completion import (
        OmniChatCompletionResponse,
    )

    usage = UsageInfo(prompt_tokens=0, completion_tokens=0, total_tokens=0)

    # Default is None
    response = OmniChatCompletionResponse(id="test-id", created=1234567890, model="test-model", choices=[], usage=usage)
    assert response.metrics is None

    # Can set metrics and serialize
    test_metrics = {"thinker_ttft": 0.123, "talker_ttft": 0.456}
    response = OmniChatCompletionResponse(
        id="test-id",
        created=1234567890,
        model="test-model",
        choices=[],
        usage=usage,
        metrics=test_metrics,
    )
    assert response.metrics == test_metrics
    assert "thinker_ttft" in response.model_dump_json()


def test_omni_chat_completion_stream_response_metrics():
    """Test OmniChatCompletionStreamResponse metrics and modality fields."""
    from vllm_omni.entrypoints.openai.protocol.chat_completion import (
        OmniChatCompletionStreamResponse,
    )

    response = OmniChatCompletionStreamResponse(
        id="test-id",
        created=1234567890,
        model="test-model",
        choices=[],
        modality="audio",
        metrics={"stage_latency": 0.5},
    )
    assert response.modality == "audio"
    assert response.metrics == {"stage_latency": 0.5}


@pytest.mark.asyncio
async def test_stream_prompt_token_details_include_zero_cached_and_multimodal_tokens():
    serving_chat = build_serving_chat()
    serving_chat.enable_prompt_tokens_details = True
    request = make_request(modalities=["text"], include_usage=True)

    async def result_generator():
        yield make_text_omni_output(
            token_ids=[10],
            finish_reason="stop",
            num_cached_tokens=0,
        )

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=MagicMock(),
            mm_token_counts={"image": 7},
        )
    )

    chunks = parse_sse_chunks(raw_lines)
    usage = next(chunk["usage"] for chunk in chunks if chunk.get("usage"))

    assert usage["prompt_tokens_details"] == {
        "cached_tokens": 0,
        "multimodal_tokens": {"image": 7},
    }


def test_non_stream_prompt_token_details_include_zero_cached_and_multimodal_tokens():
    serving_chat = build_serving_chat()
    serving_chat.enable_prompt_tokens_details = True
    request = make_request(modalities=["text"], stream=False)
    omni_output = make_text_omni_output(
        token_ids=[10],
        finish_reason="stop",
        num_cached_tokens=0,
    )

    _, usage, _, _, _ = serving_chat._create_text_choice(
        request=request,
        omni_outputs=omni_output,
        tokenizer=MagicMock(),
        conversation=[],
        role="assistant",
        mm_token_counts={"audio": 5},
    )

    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 0
    assert usage.prompt_tokens_details.multimodal_tokens == {"audio": 5}


def test_create_image_choice_exposes_diffusion_metrics():
    """Ensure image chat content exposes profiler metrics for clients."""
    from PIL import Image

    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    stage_durations = {"prefill": 0.12, "diffusion": 1.23}
    peak_memory_mb = 3210.5
    omni_outputs = SimpleNamespace(
        request_output=None,
        stage_durations=stage_durations,
        peak_memory_mb=peak_memory_mb,
        images=[Image.new("RGB", (2, 2), color=(255, 0, 0))],
    )

    choices = OmniOpenAIServingChat._create_image_choice(  # type: ignore[misc]
        None,
        omni_outputs=omni_outputs,
        role="assistant",
        request=SimpleNamespace(return_token_ids=False),
    )

    assert len(choices) == 1
    content = choices[0].message.content
    assert isinstance(content, list)
    assert len(content) == 1
    first_item = content[0]
    assert first_item["type"] == "image_url"
    assert first_item["image_url"]["url"].startswith("data:image/png;base64,")
    assert first_item["stage_durations"] == stage_durations
    assert first_item["peak_memory_mb"] == peak_memory_mb


def _make_audio_omni_output(
    *,
    stage_metrics: dict,
    request_id: str = "test-req",
    finish_reason: str = "stop",
):
    return SimpleNamespace(
        request_id=request_id,
        stage_id=2,
        final_output_type="audio",
        finished=True,
        outputs=[
            SimpleNamespace(
                index=0,
                token_ids=[],
                finish_reason=finish_reason,
                stop_reason=None,
                multimodal_output={},
            )
        ],
        metrics={"stage_metrics": stage_metrics},
        prompt=None,
    )


def test_extract_stage0_usage_and_finish_reason():
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    metrics_str = {
        "stage_metrics": {
            "0": {"num_tokens_in": 30, "num_tokens_out": 16, "finish_reason": "length"},
            "1": {"num_tokens_in": 0, "num_tokens_out": 353, "finish_reason": "stop"},
        }
    }
    assert OmniOpenAIServingChat._extract_stage0_usage_and_finish_reason(metrics_str) == (30, 16, "length")

    metrics_int = {
        "stage_metrics": {
            0: {"num_tokens_in": 12, "num_tokens_out": 5, "finish_reason": "stop"},
        }
    }
    assert OmniOpenAIServingChat._extract_stage0_usage_and_finish_reason(metrics_int) == (12, 5, "stop")

    metrics_invalid = {
        "stage_metrics": {
            "0": {"num_tokens_in": True, "num_tokens_out": -1, "finish_reason": None},
        }
    }
    assert OmniOpenAIServingChat._extract_stage0_usage_and_finish_reason(metrics_invalid) == (0, 0, None)
    assert OmniOpenAIServingChat._extract_stage0_usage_and_finish_reason(None) is None
    assert OmniOpenAIServingChat._extract_stage0_usage_and_finish_reason({"stage_metrics": {"1": {}}}) is None


@pytest.mark.asyncio
async def test_non_stream_audio_only_reports_stage0_usage_and_finish_reason():
    from vllm.entrypoints.openai.chat_completion.protocol import ChatMessage

    from vllm_omni.entrypoints.openai.protocol.chat_completion import (
        OmniChatCompletionResponseChoice,
    )

    serving_chat = build_serving_chat()
    serving_chat._create_audio_choice = MagicMock(
        return_value=(
            [
                OmniChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=""),
                    logprobs=None,
                    finish_reason="stop",
                )
            ],
            set(),
        )
    )
    request = make_request(modalities=["audio"], stream=False)
    audio_out = _make_audio_omni_output(
        stage_metrics={
            "0": {"num_tokens_in": 30, "num_tokens_out": 16, "finish_reason": "length"},
            "1": {"num_tokens_in": 0, "num_tokens_out": 353, "finish_reason": "stop"},
            "2": {"num_tokens_in": 0, "num_tokens_out": 0, "finish_reason": "stop"},
        }
    )

    async def result_generator():
        yield audio_out

    response = await serving_chat.chat_completion_full_generator(
        request=request,
        result_generator=result_generator(),
        request_id="test-req",
        model_name="test-model",
        conversation=[],
        tokenizer=MagicMock(),
        request_metadata=MagicMock(),
    )

    assert response.metrics is None
    assert response.usage.prompt_tokens == 30
    assert response.usage.completion_tokens == 16
    assert response.usage.total_tokens == 46
    assert response.choices[0].finish_reason == "length"


@pytest.mark.asyncio
async def test_stream_audio_only_reports_stage0_usage_and_finish_reason():
    serving_chat = build_serving_chat()
    request = make_request(modalities=["audio"], stream=True, include_usage=True)
    request_metadata = MagicMock()
    audio_out = _make_audio_omni_output(
        stage_metrics={
            "0": {"num_tokens_in": 30, "num_tokens_out": 16, "finish_reason": "length"},
            "1": {"num_tokens_in": 0, "num_tokens_out": 353, "finish_reason": "stop"},
            "2": {"num_tokens_in": 0, "num_tokens_out": 0, "finish_reason": "stop"},
        }
    )

    async def result_generator():
        yield audio_out

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=request_metadata,
        )
    )

    chunks = parse_sse_chunks(raw_lines)
    audio_chunk = next(chunk for chunk in chunks if chunk.get("choices"))
    usage_chunk = next(chunk for chunk in chunks if not chunk.get("choices") and chunk.get("usage"))

    assert audio_chunk["choices"][0]["finish_reason"] == "length"
    assert audio_chunk["usage"]["prompt_tokens"] == 30
    assert usage_chunk["usage"]["prompt_tokens"] == 30
    assert usage_chunk["usage"]["completion_tokens"] == 16
    assert usage_chunk["usage"]["total_tokens"] == 46
    assert request_metadata.final_usage_info.prompt_tokens == 30
    assert request_metadata.final_usage_info.completion_tokens == 16
    assert request_metadata.final_usage_info.total_tokens == 46


@pytest.mark.asyncio
async def test_stream_text_and_audio_keeps_text_usage_and_finish_reason():
    serving_chat = build_serving_chat()
    request = make_request(modalities=["text", "audio"], stream=True, include_usage=True)
    request_metadata = MagicMock()
    text_out = make_text_omni_output(
        token_ids=[10, 11],
        finish_reason="stop",
        num_prompt_tokens=4,
    )
    audio_out = _make_audio_omni_output(
        stage_metrics={
            "0": {"num_tokens_in": 99, "num_tokens_out": 77, "finish_reason": "length"},
            "1": {"num_tokens_in": 0, "num_tokens_out": 353, "finish_reason": "stop"},
        }
    )

    async def result_generator():
        yield text_out
        yield audio_out

    raw_lines = await collect_stream(
        serving_chat.chat_completion_stream_generator(
            request=request,
            result_generator=result_generator(),
            request_id="test-req",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=request_metadata,
        )
    )

    chunks = parse_sse_chunks(raw_lines)
    finish_reasons = [
        choice["finish_reason"]
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason") is not None
    ]
    usage_chunk = next(chunk for chunk in chunks if not chunk.get("choices") and chunk.get("usage"))

    assert finish_reasons == ["stop"]
    assert usage_chunk["usage"]["prompt_tokens"] == 4
    assert usage_chunk["usage"]["completion_tokens"] == 2
    assert usage_chunk["usage"]["total_tokens"] == 6
