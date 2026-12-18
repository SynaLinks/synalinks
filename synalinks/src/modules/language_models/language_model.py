# License Apache 2.0: (c) 2025-2026 Yoan Sallami (Synalinks Team)

import contextvars
import copy
import logging
import os
import time
import warnings
from typing import NamedTuple

import litellm
import orjson
from tenacity import before_sleep_log
from tenacity import retry
from tenacity import retry_if_exception
from tenacity import stop_after_attempt

from synalinks.src.api_export import synalinks_export
from synalinks.src.backend import ChatMessage
from synalinks.src.backend import ChatMessages
from synalinks.src.backend import ChatRole
from synalinks.src.backend import JsonDataModel
from synalinks.src.backend.common.op_scope import current_op_scope
from synalinks.src.backend.common.op_scope import current_trajectory_start
from synalinks.src.backend.pydantic.chat_completions import to_chat_completion_message
from synalinks.src.backend.pydantic.media import place_tool_result_media
from synalinks.src.backend.pydantic.media import resolve_content_media
from synalinks.src.modules.core.tool import Tool
from synalinks.src.modules.module import Module
from synalinks.src.saving import serialization_lib
from synalinks.src.utils import model_catalog
from synalinks.src.utils.file_cache import FileCache
from synalinks.src.utils.nlp_utils import shorten_text
from synalinks.src.utils.retry_utils import rate_limit_aware_wait
from synalinks.src.utils.retry_utils import refused

litellm.drop_params = True
litellm.disable_aiohttp_transport = True
litellm.drop_params = True


def _safe_get(obj, key, default=None):
    """Get `key` from obj that may be a dict or a pydantic-style object."""
    if obj is None:
        return default
    if hasattr(obj, "get"):
        v = obj.get(key)
    else:
        v = getattr(obj, key, None)
    return default if v is None else v


# Stop reasons an identical retry cannot change, so they are raised straight
# through instead of consuming the retry budget.
DETERMINISTIC_FINISH_REASONS = frozenset({"length", "content_filter", "safety"})

# OpenRouter providers never routed a structured call, each for a defect seen
# when the call was pinned to it. A caller's own `provider.ignore` is added
# to these; one it routes to on purpose (`order`, `only`) is not ignored.
OPENROUTER_IGNORED_PROVIDERS = (
    # Ignores a strict `json_schema`: answers in prose, or reasoning then JSON.
    "coreweave",
    # Returns no reasoning trace with a reasoning effort, so a `thinking` the
    # schema leaves to the trace comes back empty.
    "nebius",
)

# The OpenAI-compatible endpoint of `hopscotch/` models.
HOPSCOTCH_API_BASE = "https://api.hopscotchlabs.ai/v1"

# Providers sent their own off switch for `reasoning_effort="none"`.
DISABLES_REASONING = (
    "anthropic",
    "azure",
    "bedrock",
    "deepseek",
    "gemini",
    "groq",
    "mistral",
    "openai",
    "openrouter",
    "together_ai",
    "xai",
)

_EMPTY_RESPONSE_CAUSES = {
    "length": (
        "the completion token budget was exhausted before any content or "
        "tool_calls were produced -- raise `max_tokens`, lower the reasoning "
        "effort, or shorten the prompt"
    ),
    "content_filter": "the provider blocked the completion",
    "safety": "the provider blocked the completion",
    "stop": "the model stopped without emitting anything",
    "tool_calls": "the model signalled tool calls but sent none",
}


def _empty_response_message(finish_reason):
    cause = _EMPTY_RESPONSE_CAUSES.get(
        finish_reason, "no content or tool_calls were returned"
    )
    return (
        f"Empty response from the language model "
        f"(finish_reason={finish_reason!r}): {cause}."
    )


class DeterministicStopError(ValueError):
    """An empty completion a retry cannot fix. Subclasses `ValueError` so
    existing handlers keep working."""

    def __init__(self, message, finish_reason):
        super().__init__(message)
        self.finish_reason = finish_reason


def _to_int(v):
    try:
        return int(v) if v is not None else 0
    except (TypeError, ValueError):
        return 0


# Long-tail Usage fields we sum into `<phase>_cumulated_details` for
# introspection (no dedicated metric; read via `lm.<phase>_cumulated_details`).
_PROMPT_DETAIL_KEYS = (
    "audio_tokens",
    "text_tokens",
    "image_tokens",
    "video_tokens",
    "web_search_requests",
    "character_count",
    "image_count",
    "video_length_seconds",
)
_COMPLETION_DETAIL_KEYS = (
    "audio_tokens",
    "text_tokens",
    "image_tokens",
    "video_tokens",
    "accepted_prediction_tokens",
    "rejected_prediction_tokens",
)
_SERVER_TOOL_KEYS = ("web_search_requests", "tool_search_requests")
_CACHE_CREATION_TTL_KEYS = (
    "ephemeral_5m_input_tokens",
    "ephemeral_1h_input_tokens",
)


def _copy_or_keep(value):
    """A deep copy of `value`, or `value` itself if it cannot be copied."""
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


class _PreparedRequest(NamedTuple):
    """What `LanguageModel._prepare_request` builds for one call."""

    messages: list
    schema: dict | None
    schema_had_thinking: bool
    streaming: bool
    kwargs: dict


# Usage of the LM call running in the current task, read by hooks (the MLflow
# `Monitor` hook writes it as span attributes). A ContextVar rather than an
# instance attribute so concurrent calls on one LM never see each other's.
_CURRENT_CALL_USAGE = contextvars.ContextVar("synalinks_lm_call_usage", default=None)


def current_call_usage():
    """Return the usage of the `LanguageModel` call that just ran in this task.

    `None` before any call and for streamed calls (usage is only known once
    the stream is consumed), `{"cache_hit": True}` when the response came from
    the file cache, otherwise a dict with `input_tokens`, `output_tokens`,
    `total_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`,
    `reasoning_tokens`, `cost` (`None` when the provider reports none),
    `elapsed_s` and `finish_reason`. When every attempt failed, `error` (and
    `fallback` when a fallback answered).
    """
    return _CURRENT_CALL_USAGE.get()


def _accumulate(obj, phase_prefix, increments, extras):
    """Bump ``obj.{phase_prefix}cumulated_<suffix>`` by each ``increments[suffix]``
    and merge ``extras`` into ``obj.{phase_prefix}cumulated_details``.
    """
    for suffix, delta in increments.items():
        attr = f"{phase_prefix}cumulated_{suffix}"
        setattr(obj, attr, getattr(obj, attr) + delta)
    if extras:
        details_attr = f"{phase_prefix}cumulated_details"
        details = getattr(obj, details_attr, None)
        if details is None:
            details = {}
            setattr(obj, details_attr, details)
        for k, v in extras.items():
            details[k] = details.get(k, 0) + v


def _message_to_wire(message):
    """Convert a synalinks ChatMessage to an OpenAI Chat Completions
    wire-format dict.

    Delegates to `to_chat_completion_message`, the single source of truth
    for the synalinks<->OpenAI mapping (tool-call envelopes with their
    JSON-encoded `arguments`, and `thinking`/`thinking_blocks` mapped onto
    `reasoning_content`/`thinking_blocks` for DeepSeek- and Anthropic-style
    providers). Unset
    fields are dropped, but `content` is always emitted (as null when
    empty) since some providers expect the key to be present.
    """
    wire = to_chat_completion_message(message).model_dump(exclude_none=True)
    wire.setdefault("content", None)
    return wire


def _plain_containers(value):
    """Rebuild `value` out of plain `dict`/`list` containers.

    A `Tool` assembles its schema from its own attributes, so the module's
    `Tracker` has already wrapped them as `TrackedDict`/`TrackedList`. Each
    wrapper holds a reference back to that tracker, whose `config` reaches every
    variable and submodule of the owning program — so a tracked container is not
    a leaf, it is a handle on the whole module graph.

    That matters because a provider may copy what it is handed: litellm's
    Anthropic handler runs `copy.deepcopy(optional_params)` before translating
    them. Deep-copying a tracked container therefore walks the module graph, and
    the graph has cycles (tracker -> store -> module -> tracked attribute ->
    tracker). Cycles make `copy` hand back a half-built `Tracker` from its memo,
    and `TrackedDict.__setitem__` then dereferences `tracker.config` on it,
    raising `'Tracker' object has no attribute 'config'` — which surfaced as an
    `APIConnectionError` on every Anthropic tool-calling request.

    Nothing on the wire needs the tracking behaviour, so the converters emit
    plain containers. This also keeps a provider-side copy proportional to the
    schema rather than to the program.
    """
    if isinstance(value, dict):
        return {key: _plain_containers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_containers(item) for item in value]
    return value


def tool_to_wire(tool):
    """Convert a synalinks Tool to an OpenAI Chat Completions wire-format
    tool declaration dict."""
    if not isinstance(tool, Tool):
        raise TypeError(f"Expected synalinks.modules.Tool, got {type(tool).__name__}")
    function = {
        "name": tool.name,
        "parameters": _plain_containers(tool.get_tool_schema()),
    }
    if tool.description:
        function["description"] = tool.description
    return {"type": "function", "function": function}


def _cached_message_to_chunks(json_instance):
    """Turn a cached assistant ChatMessage back into wire-shaped stream
    chunks, so a `cache_dir` hit on a `streaming=True` call can be replayed
    through a `StreamingIterator` (as a single chunk carrying the full
    content and reasoning)."""
    delta = {}
    if json_instance.get("reasoning_content"):
        delta["reasoning_content"] = json_instance["reasoning_content"]
    if json_instance.get("content"):
        delta["content"] = json_instance["content"]
    return iter([{"choices": [{"delta": delta}]}])


def _set_if_unset(kwargs, values):
    """Fill in `values` the caller did not set.

    The structured-output branches pick a payload per provider, but a caller
    who passed `response_format` or `tool_choice` of their own meant it: a
    model the branch guesses wrong about is otherwise impossible to drive
    without patching the library. Keys already present are left alone, so the
    default behaviour is unchanged.
    """
    for key, value in values.items():
        kwargs.setdefault(key, value)


SUPPORTED_PROVIDERS = (
    "anthropic",
    "azure",
    "bedrock",
    "cohere",
    "deepseek",
    "doubleword",
    "gemini",
    "groq",
    "hopscotch",
    "huggingface",
    "mirai",
    "mistral",
    "nebius",
    "ollama",
    "openai",
    "openrouter",
    "sglang",
    "together_ai",
    "vllm",
    "xai",
)


@synalinks_export(
    [
        "synalinks.LanguageModel",
        "synalinks.language_models.LanguageModel",
    ]
)
class LanguageModel(Module):
    """A language model API wrapper.

    A language model is a type of AI model designed to generate, and interpret human
    language. It is trained on large amounts of text data to learn patterns and
    structures in language. Language models can perform various tasks such as text
    generation, translation, summarization, and answering questions.

    Every supported provider uses its native *constrained structured output*
    (`response_format`), e.g. OpenAI, Azure, Ollama, Mistral, Groq or Anthropic.

    For the complete list of models, please refer to the providers documentation.
    The provider prefixes accepted in `model` (the part before the `/`) are
    returned by `LanguageModel.supported_providers()`.

    **Using OpenAI models**

    ```python
    import synalinks
    import os

    os.environ["OPENAI_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="openai/gpt-4o-mini",
    )
    ```

    **Using Groq models**

    ```python
    import synalinks
    import os

    os.environ["GROQ_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="groq/llama3-8b-8192",
    )
    ```

    **Using Anthropic models**

    ```python
    import synalinks
    import os

    os.environ["ANTHROPIC_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="anthropic/claude-3-sonnet-20240229",
    )
    ```

    **Using Mistral models**

    ```python
    import synalinks
    import os

    os.environ["MISTRAL_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="mistral/codestral-latest",
    )
    ```

    **Using Ollama models**

    ```python
    import synalinks
    import os

    language_model = synalinks.LanguageModel(
        model="ollama/mistral",
    )
    ```

    **Using Azure models**

    ```python
    import synalinks
    import os

    os.environ["AZURE_API_KEY"] = "your-api-key"
    os.environ["AZURE_API_BASE"] = "your-api-base"
    os.environ["AZURE_API_VERSION"] = "your-api-version"

    language_model = synalinks.LanguageModel(
        model="azure/<your_deployment_name>",
    )
    ```

    **Using Google Gemini models**

    ```python
    import synalinks
    import os

    os.environ["GEMINI_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="gemini/gemini-3.1-flash-lite-preview",
    )
    ```

    **Using XAI models**

    ```python
    import synalinks
    import os

    os.environ["XAI_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="xai/grok-code-fast-1",
    )
    ```

    **Using Cohere models**

    ```python
    import synalinks
    import os

    os.environ["COHERE_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="cohere/command-r-plus",
    )
    ```

    **Using DeepSeek models**

    ```python
    import synalinks
    import os

    os.environ["DEEPSEEK_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="deepseek/deepseek-chat",
    )
    ```

    **Using Together AI models**

    ```python
    import synalinks
    import os

    os.environ["TOGETHER_AI_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="together_ai/meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
    )
    ```

    **Using Nebius models**

    ```python
    import synalinks
    import os

    os.environ["NEBIUS_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="nebius/meta-llama/Llama-3.3-70B-Instruct",
    )
    ```

    **Using OpenRouter models**

    ```python
    import synalinks
    import os

    os.environ["OPENROUTER_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="openrouter/anthropic/claude-3-haiku",
    )
    ```

    **Using AWS Bedrock models**

    ```python
    import synalinks
    import os

    os.environ["AWS_ACCESS_KEY_ID"] = "your-access-key"
    os.environ["AWS_SECRET_ACCESS_KEY"] = "your-secret-key"
    os.environ["AWS_REGION_NAME"] = "us-east-1"

    language_model = synalinks.LanguageModel(
        model="bedrock/anthropic.claude-3-sonnet-20240229-v1:0",
    )
    ```

    **Using Doubleword models**

    Doubleword exposes an OpenAI-compatible API. The `doubleword/`
    prefix is rewritten to `openai/` internally and `api_base` is
    defaulted to `https://api.doubleword.ai/v1`, so structured outputs
    flow through the standard OpenAI path. Set `OPENAI_API_KEY` to your
    Doubleword API key (or pass `api_base` explicitly to override).

    ```python
    import synalinks
    import os

    os.environ["OPENAI_API_KEY"] = "your-doubleword-api-key"

    language_model = synalinks.LanguageModel(
        model="doubleword/qwen-qwen3-5-397b-a17b-fp8-dottxt",
    )
    ```

    **Using Hopscotch models**

    Hopscotch is an OpenAI-compatible LLM router. The `hopscotch/` prefix is
    rewritten to `openai/` internally and `api_base` is defaulted to
    `https://api.hopscotchlabs.ai/v1`, so structured outputs flow through the
    standard OpenAI path. Requests are sent with `HOPSCOTCH_API_KEY`, never
    `OPENAI_API_KEY`. Model IDs are pinned `provider/model` names.

    ```python
    import synalinks
    import os

    os.environ["HOPSCOTCH_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="hopscotch/z-ai/glm-5.3",
    )
    ```

    **Using vLLM models**

    vLLM serves an OpenAI-compatible API, on `http://localhost:8000/v1` by
    default. Serve a reasoning model with its reasoning parser, so the trace
    comes back as `reasoning_content` and fills `thinking`, and forbid free
    whitespace in structured outputs:

    ```bash
    vllm serve Qwen/Qwen3-8B \\
    --reasoning-parser qwen3 \\
    --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'
    ```

    With vLLM's default structured-output settings the JSON grammar allows
    any amount of whitespace between tokens, and a model (small ones above
    all) can get stuck emitting newlines and tabs until it runs out of
    tokens (`finish_reason: length`), leaving an unparsable `{`;
    `disable_any_whitespace` makes it write compact JSON instead. Serving with
    Capabilities are never detected: pass `supports_reasoning=True` (and
    `supports_vision` / `supports_audio`) when the model has them.

    The `vllm/` prefix is rewritten to `hosted_vllm/` internally and
    `api_base` is defaulted to `HOSTED_VLLM_API_BASE`, then to the local
    server. For a server started with `--api-key`, set `HOSTED_VLLM_API_KEY`.

    ```python
    import synalinks

    language_model = synalinks.LanguageModel(
        model="vllm/Qwen/Qwen3-8B",
        api_base="http://localhost:8000/v1",
    )
    ```

    **Using Mirai models**

    Mirai is an on-device inference engine for Apple silicon, similar to
    Ollama but faster (`brew install mirai`). Start the server first with the
    model registry id; it downloads the model if needed and serves an
    OpenAI-compatible API on `http://localhost:8000/v1`:

    ```bash
    mirai server --model trymirai/Qwen3.8-27B-M
    ```

    The server hosts that one model and ignores the `model` field of
    requests, so the name after `mirai/` is informational. The `mirai/`
    prefix is rewritten to `hosted_vllm/` internally (same wire format, no
    API key) and `api_base` is defaulted to the local server, so structured
    outputs flow through the JSON schema path. Pass `api_base` explicitly
    for another host or port (`--host`/`--port` on the server side).

    ```python
    import synalinks

    language_model = synalinks.LanguageModel(
        model="mirai/Qwen3.8-27B-M",
    )
    ```

    **Using SGLang models**

    SGLang serves an OpenAI-compatible API, on `http://localhost:30000/v1` by
    default:

    ```bash
    python -m sglang.launch_server --model-path Qwen/Qwen3-8B
    ```

    The `sglang/` prefix is rewritten to `hosted_vllm/` internally (same wire
    format) and `api_base` is defaulted to `SGLANG_API_BASE`, then to the local
    server, so structured outputs flow through the JSON schema path. For a
    server started with `--api-key`, set `HOSTED_VLLM_API_KEY`.

    ```python
    import synalinks

    language_model = synalinks.LanguageModel(
        model="sglang/Qwen/Qwen3-8B",
    )
    ```

    **Using a ChatGPT subscription (no API key)**

    The `codex/` prefix reaches OpenAI models through a ChatGPT subscription
    login instead of an API key. It does not go through LiteLLM: use
    `synalinks.OAuthLanguageModel`, which sends the requests through the
    locally signed-in Codex CLI (see its documentation for the setup and
    limitations).

    ```python
    import synalinks

    language_model = synalinks.OAuthLanguageModel(
        model="codex/gpt-6.1-sol",
    )
    ```

    To cascade models in case there is anything wrong with
    the model provider (hence making your pipelines more robust).
    Use the `fallback` argument like in this example:

    ```python
    import synalinks
    import os

    os.environ["GEMINI_API_KEY"] = "your-api-key"
    os.environ["ANTHROPIC_API_KEY"] = "your-api-key"

    language_model = synalinks.LanguageModel(
        model="anthropic/claude-3-sonnet-20240229",
        fallback=synalinks.LanguageModel(
            model="gemini/gemini-3.1-flash-lite-preview",
        )
    )
    ```

    **Note**: Obviously, use an `.env` file and `.gitignore` to avoid
    putting your API keys in the code or a config file that can lead to
    leackage when pushing it into repositories.

    **Controlling reasoning effort**

    Reasoning ("thinking") models can be steered with the `reasoning_effort`
    parameter, passed either as a default in the constructor or per call. It
    accepts:

    - `None` (the default): send nothing, leaving the model at its provider
      default reasoning behavior.
    - `"none"`: turn native reasoning *off*. Each provider gets its own switch:

      - Ollama: `think=False` (ignored by non-thinking models).
      - vLLM/SGLang (`vllm/`, `sglang/`, `mirai/`): the chat template's
        `enable_thinking=False` (ignored by templates without it).
      - OpenRouter, Together AI: `reasoning={"enabled": False}`.
      - Anthropic, Claude on Bedrock: `thinking={"type": "disabled"}`
        (`"between_tools"` on Claude Sonnet 5.5, which refuses `"disabled"`).
      - DeepSeek, Cohere's reasoning models: `thinking={"type": "disabled"}`.
      - OpenAI, Azure, Mistral, Groq, other Bedrock models:
        `reasoning_effort="none"`.
      - Gemini: a zero thinking budget (Gemini 2.5), the lowest thinking
        level (Gemini 3 and later).

      Sent only when the model reasons natively (see `supports_reasoning()`;
      Cohere's by their name). A model that cannot stop reasoning gets its
      lowest effort instead: xAI's Grok and the always-thinking Claude models
      (`"low"`), the OpenAI models without `"none"` (`"minimal"`, else
      `"low"`), Mistral Large 4 and GLM 5 (`"low"`), Groq's models other than
      Qwen (`"low"`), Gemini 2.5 Pro (its smallest thinking budget, 128
      tokens), and the ChatGPT backend (`codex/`). `"disable"` is the
      same as `"none"`.
    - a level, from lowest to highest `"minimal"`, `"low"`, `"medium"`,
      `"high"`, `"xhigh"`, `"max"`: forwarded to the provider as the
      reasoning effort, but only when the model reasons natively (otherwise
      it is dropped; see `supports_reasoning()`). The level is sent as
      given, never changed or dropped, even when litellm's model table does
      not list it for the model. The native trace then fills a `thinking`
      field instead of the model.

    A provider-specific setting passed explicitly (e.g. `thinking={...}` or
    `extra_body`) is sent as is and wins over `reasoning_effort`.

    ```python
    import synalinks

    language_model = synalinks.LanguageModel(
        model="openai/o3-mini",
        reasoning_effort="medium",
        supports_reasoning=True,
    )
    ```

    Args:
        model (str): The model to use.
        api_base (str): Optional. The endpoint to use.
        timeout (int): Optional. The timeout value in seconds (Default to 600).
        retry (int): Optional. The maximum number of attempts, the first
            one included (default to 5).
        retry_max_wait (int): Optional. Max seconds to wait between retries when a
            rate-limit `Retry-After` header is honored (default to 60).
        fallback (LanguageModel): Optional. The language model to fallback
            if anything is wrong.
        caching (bool): Optional. Enable caching of LM calls (Default to False).
        cache_dir (str): Optional. Directory for a persistent on-disk response
            cache. When set, every successful response is saved as a JSON
            file keyed by the full request (model, messages, schema and
            generation parameters), and identical requests are answered from
            disk without calling the provider, including across runs and
            processes. Streamed responses are cached once the stream is fully
            consumed (an abandoned stream is not cached) and a cache hit on a
            streaming call is replayed as a stream. (Default to None,
            disabled).
        supports_reasoning (bool): Optional. Whether the model returns a native
            reasoning trace: a reasoning effort is then forwarded and the
            trace fills `thinking`. Never detected: set it for a reasoning
            model (Default to None, treated as False).
        supports_vision (bool): Optional. Whether the model takes images.
            Never detected (Default to None, treated as False).
        supports_audio (bool): Optional. Whether the model takes audio.
            Never detected (Default to None, treated as False).
        name (str): Optional. The name of the module.
        description (str): Optional. The description of the module.
        hooks (list): Optional. Hooks to attach to this module's calls.
        **default_kwargs: Optional. Default generation parameters (e.g.
            `temperature`, `top_p`, `top_k`, `max_tokens`, `reasoning_effort`)
            forwarded to every call. Per-call kwargs override these. See
            "Controlling reasoning effort" above for the `reasoning_effort`
            values and their semantics. Credentials (`api_key`, `*_token`,
            `*_secret_*`, `extra_headers`...) are never serialized by
            `get_config`: set them again on load, or use environment variables.
    """

    def __init__(
        self,
        model=None,
        api_base=None,
        timeout=600,
        retry=5,
        retry_max_wait=60,
        fallback=None,
        caching=False,
        cache_dir=None,
        supports_reasoning=None,
        supports_vision=None,
        supports_audio=None,
        name=None,
        description=None,
        hooks=None,
        **default_kwargs: object,
    ):
        super().__init__(
            trainable=False,
            name=name,
            description=description,
            hooks=hooks,
        )
        # `messages` may be passed as a Pydantic DataModel; the strict
        # JsonDataModel guard would otherwise reject it.
        self._allow_non_json_data_model_positional_args = True
        if model is None:
            raise ValueError("You need to set the `model` argument for any LanguageModel")
        model_provider = model.split("/")[0]
        if model_provider == "ollama":
            # Switch from `ollama` to `ollama_chat`
            # because it have better performance due to the chat prompts
            model = model.replace("ollama", "ollama_chat", 1)
        if model_provider == "vllm":
            model = model.replace("vllm", "hosted_vllm", 1)
        if model_provider == "doubleword":
            # Doubleword is OpenAI-compatible (strict JSON schema + same
            # request/response shape); route via litellm's `openai`
            # provider with the Doubleword endpoint as `api_base`.
            model = model.replace("doubleword", "openai", 1)
            if not api_base:
                api_base = "https://api.doubleword.ai/v1"
        if model_provider == "hopscotch":
            # Hopscotch is OpenAI-compatible: route via litellm's `openai`
            # provider with the Hopscotch endpoint as `api_base`. Its key is
            # added per call (see `_prepare_request`).
            model = model.replace("hopscotch", "openai", 1)
            if not api_base:
                api_base = HOPSCOTCH_API_BASE
        if model_provider == "mirai":
            # Mirai serves a local OpenAI-compatible API without an API
            # key; `hosted_vllm` speaks that wire format and never asks
            # for one.
            model = model.replace("mirai", "hosted_vllm", 1)
            if not api_base:
                api_base = "http://localhost:8000/v1"
        if model_provider == "sglang":
            # SGLang serves the same OpenAI-compatible API as vLLM.
            model = model.replace("sglang", "hosted_vllm", 1)
            if not api_base:
                api_base = os.environ.get("SGLANG_API_BASE", "http://localhost:30000/v1")
        self.model = model
        if fallback is not None:
            # Lazy import: `get` lives in the package __init__ which imports
            # this file at load time.
            from synalinks.src.modules.language_models import get as _get_lm

            fallback = _get_lm(fallback)
        self.fallback = fallback
        if self.model.startswith("ollama") and not api_base:
            self.api_base = "http://localhost:11434"
        else:
            self.api_base = api_base
        if self.model.startswith("hosted_vllm") and not api_base:
            self.api_base = os.environ.get(
                "HOSTED_VLLM_API_BASE", "http://localhost:8000/v1"
            )
        self.timeout = timeout
        self.retry = retry
        self.retry_max_wait = retry_max_wait
        self.caching = caching
        self.cache_dir = cache_dir
        self._file_cache = FileCache(cache_dir) if cache_dir else None
        self._supports_reasoning = supports_reasoning
        self._supports_vision = supports_vision
        self._supports_audio = supports_audio
        self.default_kwargs = default_kwargs
        self.cumulated_cost = 0.0
        self.last_call_cost = 0.0
        # All-time counters across every LM call (training + inference).
        # Useful for raw debugging; operational metrics use the
        # inference-scoped counters below instead.
        self.cumulated_calls = 0
        self.cumulated_prompt_tokens = 0
        self.cumulated_completion_tokens = 0
        self.cumulated_tokens = 0
        self.cumulated_elapsed_s = 0.0
        self.cumulated_cached_tokens = 0
        self.cumulated_cache_creation_tokens = 0
        self.cumulated_reasoning_tokens = 0
        # Streaming latency counters: number of streamed calls and the summed
        # time-to-first-token / time-to-last-token (seconds, measured from the
        # provider request start). Averaged by the streaming metrics. Only
        # populated for `streaming=True` calls.
        self.cumulated_streaming_calls = 0
        self.cumulated_streaming_ttft_s = 0.0
        self.cumulated_streaming_ttlt_s = 0.0
        # Whole-trajectory time-to-first-token: for a streamed call made inside
        # an agent trajectory, the wall-clock from the (outermost) agent's start
        # to the first token of the final answer -- includes every tool-calling
        # round, unlike `streaming_ttft_s` which times the final LM call only.
        # Only populated when a `trajectory_scope` is active (see op_scope).
        self.cumulated_trajectory_calls = 0
        self.cumulated_trajectory_ttft_s = 0.0
        # Failure counters: a call that exhausts all retries (`failed_calls`)
        # and each time the `fallback` chain is invoked because of it
        # (`fallback_activations`). Successful calls bump `cumulated_calls`;
        # these are tracked separately so error rate is observable.
        self.cumulated_failed_calls = 0
        self.cumulated_fallback_activations = 0
        # Number of calls answered from the on-disk `cache_dir` cache
        # (no provider request, no token counters bumped).
        self.cumulated_cache_hits = 0
        self.cumulated_details = {}
        self.last_call_prompt_tokens = 0
        self.last_call_completion_tokens = 0
        self.last_call_tokens = 0
        self.last_call_elapsed_s = 0.0
        self.last_call_cached_tokens = 0
        self.last_call_cache_creation_tokens = 0
        self.last_call_reasoning_tokens = 0
        # Why the last completion stopped, from the response choice.
        self.last_call_finish_reason = None
        # Phase-scoped counters, populated based on `synalinks_op_scope` set
        # by the trainer: "inference" inside `predict_on_batch`, "reward"
        # inside `compute_reward`, "optimizer" inside `optimizer.optimize`.
        # Calls made outside any scope (e.g. standalone debugging) are
        # tracked only in the all-time `cumulated_*` set above.
        #
        # Tier 1 extras (first-class, drive dedicated KPI metrics):
        #   cached_tokens, cache_creation_tokens, reasoning_tokens.
        # Tier 2 long tail (multimodal split, tool use, LiteLLM overhead)
        # lives in `<phase>_cumulated_details`, a dict accumulated per call.
        for _phase in ("inference", "reward", "optimizer"):
            setattr(self, f"{_phase}_cumulated_calls", 0)
            setattr(self, f"{_phase}_cumulated_prompt_tokens", 0)
            setattr(self, f"{_phase}_cumulated_completion_tokens", 0)
            setattr(self, f"{_phase}_cumulated_tokens", 0)
            setattr(self, f"{_phase}_cumulated_elapsed_s", 0.0)
            setattr(self, f"{_phase}_cumulated_cost", 0.0)
            setattr(self, f"{_phase}_cumulated_cached_tokens", 0)
            setattr(self, f"{_phase}_cumulated_cache_creation_tokens", 0)
            setattr(self, f"{_phase}_cumulated_reasoning_tokens", 0)
            setattr(self, f"{_phase}_cumulated_failed_calls", 0)
            setattr(self, f"{_phase}_cumulated_fallback_activations", 0)
            setattr(self, f"{_phase}_cumulated_cache_hits", 0)
            setattr(self, f"{_phase}_cumulated_streaming_calls", 0)
            setattr(self, f"{_phase}_cumulated_streaming_ttft_s", 0.0)
            setattr(self, f"{_phase}_cumulated_streaming_ttlt_s", 0.0)
            setattr(self, f"{_phase}_cumulated_trajectory_calls", 0)
            setattr(self, f"{_phase}_cumulated_trajectory_ttft_s", 0.0)
            setattr(self, f"{_phase}_cumulated_details", {})
        # No state depends on the input shape, so mark built up-front and
        # skip Module's auto-build path (which would try to trace `call`).
        self.built = True

    def _record_event(self, suffix):
        """Bump an all-time + phase-scoped operational counter by 1 (used for
        `failed_calls` / `fallback_activations`). Phase follows the active
        `op_scope`, matching how successful-call counters are attributed.
        """
        op = current_op_scope()
        _accumulate(self, "", {suffix: 1}, None)
        if op is not None:
            _accumulate(self, f"{op}_", {suffix: 1}, None)

    async def call(
        self,
        messages,
        schema=None,
        tools=None,
        tool_schemas=None,
        streaming=False,
        **kwargs,
    ):
        """
        Call method to generate a response using the language model.

        Args:
            messages (dict): A formatted dict of chat messages.
            schema (dict): The target JSON schema for structed output (optional).
                If None, output a ChatMessage-like answer.
            tools (list | dict): Optional iterable or `{name: Tool}` mapping of
                `synalinks.modules.Tool` the LM may call. Mutually exclusive
                with `schema`: schema forces structured output, tools let the
                LM choose; they cannot both apply to the same call. The
                function-calling agent declares its structured answer as one
                more tool (its `final_answer`), not as a `schema`.
            tool_schemas (list): Optional iterable of already-wire-formatted
                tool declaration dicts (OpenAI `{"type": "function", ...}`
                shape) passed through verbatim, appended after any converted
                `tools`. Use this to expose tools you already have a schema for
                without wrapping them in a `synalinks.modules.Tool`. Subject to
                the same mutual exclusivity with `schema` as `tools`.
            streaming (bool): Enable streaming (optional). Default to False.
                Can be enabled only if schema is None.
            **kwargs (keyword arguments): The additional keywords arguments
                forwarded to the LM call.
        Returns:
            (dict): The generated structured response.
        """
        if not messages:
            return None
        self._check_call(schema, tools, tool_schemas, streaming)
        # Cleared per call: a cache hit or a streamed call has no choice to
        # read it from and must not report the previous call's reason.
        self.last_call_finish_reason = None
        _CURRENT_CALL_USAGE.set(None)
        input_kwargs = copy.deepcopy(kwargs)
        # The fallback is another model: it gets the schema this model takes
        # (`_wire_schema`), not the one rewritten for this call (`thinking`
        # left out, a `$ref`'s description dropped).
        input_schema = schema
        prepared = await self._prepare_request(
            messages,
            schema,
            tools,
            tool_schemas,
            streaming,
            kwargs,
            resolve_media=True,
        )
        formatted_messages, schema, schema_had_thinking, streaming, kwargs = prepared
        # Persistent on-disk cache: keyed by the fully-formatted request
        # (model, wire messages, schema and final kwargs), so any change to
        # prompts, tools or generation parameters yields a different entry.
        # The `stream` flag is excluded from the key: a streamed call stores
        # the same assistant ChatMessage a non-streamed schema-less call does
        # (streaming forces schema=None), so both share one entry; a hit is
        # replayed as a single-chunk stream when `streaming=True`.
        cache_key = None
        if self._file_cache is not None:
            cache_key = self._file_cache.make_key(
                {
                    "model": self.model,
                    "messages": formatted_messages,
                    "schema": schema,
                    "kwargs": {
                        k: v
                        for k, v in kwargs.items()
                        if k not in ("stream", "stream_options")
                    },
                }
            )
            if cache_key is not None:
                cached_json = self._file_cache.get(cache_key)
                if cached_json is not None:
                    self._record_event("cache_hits")
                    _CURRENT_CALL_USAGE.set({"cache_hit": True})
                    if streaming:
                        return StreamingIterator(_cached_message_to_chunks(cached_json))
                    return JsonDataModel(
                        json=cached_json,
                        schema=schema if schema else ChatMessage.get_schema(),
                        name=f"{self.name}_response",
                    )
        try:
            response = await self._call_with_retry(
                formatted_messages,
                schema,
                streaming,
                schema_had_thinking,
                **kwargs,
            )
            if cache_key is not None and response is not None:
                if streaming:
                    # Cache once the caller drains the stream; an abandoned
                    # stream is incomplete and is not cached.
                    file_cache = self._file_cache
                    response._on_complete = lambda json_instance: file_cache.set(
                        cache_key, json_instance
                    )
                else:
                    self._file_cache.set(cache_key, response.get_json())
            return response
        except Exception as e:
            warnings.warn(f"All retries failed for {self}: {e}")
            self._record_event("failed_calls")
            if self.fallback:
                self._record_event("fallback_activations")
                response = await self.fallback(
                    messages,
                    schema=self._wire_schema(input_schema),
                    tools=tools,
                    tool_schemas=tool_schemas,
                    streaming=streaming,
                    **input_kwargs,
                )
                # The fallback's usage is reported on its own span: this call
                # only reports its failure.
                _CURRENT_CALL_USAGE.set({"error": str(e), "fallback": True})
                return response
            else:
                _CURRENT_CALL_USAGE.set({"error": str(e)})
                return None

    async def _prepare_request(
        self, messages, schema, tools, tool_schemas, streaming, kwargs, resolve_media
    ):
        """Build the request a call sends: wire messages, final schema and kwargs.

        The one building path of `call()` and `build_request()`, so what a
        caller is told would be sent is what is sent. Reads only what the
        model declares (`supports_reasoning`, `supports_vision`,
        `supports_audio`): no request leaves. `resolve_media` inlines the
        deferred media references of the messages (a URL or a path, fetched
        or read); `build_request()` leaves them as given.

        Returns:
            (_PreparedRequest): the wire messages, the schema the LM is asked
                for, whether it had a `thinking` field, whether the call
                streams, and the final kwargs.
        """
        # Merge instance-level defaults; per-call kwargs win.
        kwargs = {**self.default_kwargs, **kwargs}
        schema = self._wire_schema(schema)
        provider = self.model.split("/")[0]

        # Single pass: messages → OpenAI wire shape (nested tool_call
        # envelopes, JSON-string arguments) and synalinks Tools → wire tool
        # declarations. The schema branches below may override `tools` /
        # `tool_choice` for providers that need structured-output-as-tool;
        # cache_control is applied to the system message after this.
        # `messages` here is typically a JsonDataModel from `ops.predict`;
        # wrap it in `ChatMessages` so its `before`-validator converts the
        # dict list into typed `ChatMessage` instances the converter needs.
        _typed_messages = (
            messages
            if hasattr(messages, "messages")
            else ChatMessages(messages=messages.get("messages", []))
        )
        formatted_messages = [_message_to_wire(m) for m in _typed_messages.messages]
        # Inline any deferred multimodal references (a dataset's image_url/
        # input_audio parts carrying a url/path) into base64 payloads, for this
        # batch only. Content already inlined at construction is left untouched.
        if resolve_media:
            formatted_messages = await resolve_content_media(formatted_messages)
        # Media returned by tools (a sandbox plot, a `read_image`, a
        # `read_audio`): images stay inside the tool result for the models
        # that take them there (Claude's `tool_result`, Gemini 3's multimodal
        # function responses; litellm maps both), the rest goes to a
        # follow-up user message, the only role the other APIs take it in.
        media_kinds = {
            part.get("type")
            for message in formatted_messages
            if message["role"] == "tool" and isinstance(message["content"], list)
            for part in message["content"]
        }
        if media_kinds & {"image_url", "input_audio"}:
            formatted_messages = place_tool_result_media(
                formatted_messages,
                native=self._tool_result_images
                or (
                    provider in ("anthropic", "vertex_ai", "bedrock")
                    and "claude" in self.model
                )
                or (provider in ("gemini", "vertex_ai") and "gemini-3" in self.model),
                vision="image_url" in media_kinds and await self.supports_vision(),
                audio="input_audio" in media_kinds and await self.supports_audio(),
            )
        if tools or tool_schemas:
            wire_tools = []
            if tools:
                if isinstance(tools, dict):
                    tools = tools.values()
                wire_tools.extend(tool_to_wire(t) for t in tools)
            if tool_schemas:
                # Already in OpenAI wire shape; pass through verbatim.
                wire_tools.extend(tool_schemas)
            kwargs["tools"] = wire_tools

        # The `reasoning_effort` values are documented in the class docstring.
        reasoning_effort = kwargs.pop("reasoning_effort", None)
        if reasoning_effort == "disable":
            reasoning_effort = "none"
        schema_had_thinking = bool(schema) and "thinking" in (
            schema.get("properties") or {}
        )
        enable_thinking = None
        prefix = self.model.split("/", 1)[0]
        row = (
            litellm.model_cost.get(self.model)
            or litellm.model_cost.get(self.model.split("/", 1)[-1])
            or {}
        )
        levels = row.get("reasoning_effort_levels") or []
        if reasoning_effort == "none":
            if prefix in ("ollama", "ollama_chat"):
                kwargs["think"] = False
            elif prefix == "codex":
                kwargs["reasoning_effort"] = "disable"
            elif prefix == "cohere" and "reasoning" in self.model:
                # Cohere's reasoning models think by default (not in litellm's table).
                extra_body = dict(kwargs.get("extra_body") or {})
                extra_body.setdefault("thinking", {"type": "disabled"})
                kwargs["extra_body"] = extra_body
            elif (
                prefix in DISABLES_REASONING
                and not (prefix == "openai" and self.api_base)
                and await self.supports_reasoning()
            ):
                claude = prefix == "anthropic" or (
                    prefix == "bedrock" and "claude" in self.model
                )
                if prefix == "openrouter":
                    # Only to a reasoner: with `require_parameters`, another has no route.
                    kwargs.setdefault("reasoning", {"enabled": False})
                elif claude and "sonnet-5-5" in self.model:
                    # Sonnet 5.5 refuses `disabled`; this skips its up-front thinking.
                    kwargs.setdefault("thinking", {"type": "between_tools"})
                elif claude and not row.get("thinking_always_on"):
                    kwargs.setdefault("thinking", {"type": "disabled"})
                elif claude or prefix == "xai":
                    kwargs["reasoning_effort"] = "low"
                elif prefix == "gemini":
                    # Gemini 2.5 Pro cannot turn thinking off: its smallest budget.
                    kwargs["reasoning_effort"] = (
                        "minimal" if "gemini-2.5-pro" in self.model else "disable"
                    )
                elif prefix == "groq":
                    # Of Groq's reasoning models only Qwen takes `none` (its docs).
                    kwargs["reasoning_effort"] = "none" if "qwen" in self.model else "low"
                elif prefix == "mistral" and any(
                    n in self.model for n in ("large-4", "glm-5")
                ):
                    # Mistral's docs: no `none` (litellm's table says otherwise).
                    kwargs["reasoning_effort"] = "low"
                elif prefix in ("deepseek", "together_ai"):
                    kwargs["reasoning_effort"] = "none"
                elif row.get("supports_none_reasoning_effort") or "none" in levels:
                    kwargs["reasoning_effort"] = "none"
                elif row.get("supports_minimal_reasoning_effort"):
                    kwargs["reasoning_effort"] = "minimal"
                else:
                    kwargs["reasoning_effort"] = levels[0] if levels else "low"
            enable_thinking = False
        elif reasoning_effort is not None:
            if await self.supports_reasoning():
                kwargs["reasoning_effort"] = reasoning_effort
                try:
                    name, provider, _, _ = litellm.get_llm_provider(
                        self.model, api_base=self.api_base
                    )
                except Exception:
                    # Not a litellm provider (`codex/`): its transport reads the kwarg.
                    provider = None
                if provider:
                    litellm_logger = logging.getLogger("LiteLLM")
                    try:
                        # Quiet: litellm logs "Dropping" for a level sent anyway below.
                        litellm_logger.disabled = True
                        as_given = litellm.utils.get_optional_params(
                            model=name,
                            custom_llm_provider=provider,
                            reasoning_effort=reasoning_effort,
                        ) != litellm.utils.get_optional_params(
                            model=name, custom_llm_provider=provider
                        )
                    except Exception:
                        # litellm refuses the level itself (e.g. Gemini's "xhigh").
                        as_given = False
                    finally:
                        litellm_logger.disabled = False
                    if not as_given:
                        # litellm would drop or refuse it: the provider gets it unchanged.
                        kwargs["extra_body"] = {
                            **(kwargs.get("extra_body") or {}),
                            "reasoning_effort": kwargs.pop("reasoning_effort"),
                        }
                enable_thinking = True
                if schema_had_thinking and self._reasoning_trace:
                    # The LM produces a native reasoning trace via
                    # `reasoning_content`; strip `thinking` from the LM
                    # schema to save tokens; we re-inject it after the call.
                    schema["properties"].pop("thinking", None)
                    required = schema.get("required")
                    if isinstance(required, list) and "thinking" in required:
                        required.remove("thinking")
        if enable_thinking is not None and self.model.startswith("hosted_vllm"):
            # Chat templates without the variable ignore it.
            extra_body = dict(kwargs.get("extra_body") or {})
            extra_body["chat_template_kwargs"] = {
                "enable_thinking": enable_thinking,
                **(extra_body.get("chat_template_kwargs") or {}),
            }
            kwargs["extra_body"] = extra_body

        if schema:
            if self.model.startswith("cohere"):
                # Cohere's v2 chat constrains to `schema`; litellm refuses the param.
                extra_body = dict(kwargs.get("extra_body") or {})
                extra_body.setdefault(
                    "response_format", {"type": "json_object", "schema": schema}
                )
                kwargs["extra_body"] = extra_body
            elif self.model.startswith("anthropic"):
                # Use response_format for Anthropic - LiteLLM handles this correctly:
                # - For newer models (sonnet-4.5, opus-4.1): uses native output_format
                # - For older models: uses tool call with proper tool_choice handling
                #   (auto when thinking is enabled, forced otherwise)
                _set_if_unset(
                    kwargs,
                    {
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "schema": schema,
                            },
                        },
                    },
                )
            elif self.model.startswith("ollama") or self.model.startswith("mistral"):
                # Use constrained structured output for ollama/mistral
                _set_if_unset(
                    kwargs,
                    {
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"schema": schema},
                            "strict": True,
                        },
                    },
                )
            elif (
                self.model.startswith("openai")
                or self.model.startswith("azure")
                or self.model.startswith("deepseek")
                or self.model.startswith("together_ai")
                or self.model.startswith("huggingface")
                or self.model.startswith("openrouter")
                or self.model.startswith("groq")
                or self.model.startswith("bedrock")
                or self.model.startswith("codex")
                or self.model.startswith("nebius")
            ):
                # Use constrained structured output for openai/azure
                # plus deepseek, together_ai, huggingface (TGI and
                # Inference Providers), openrouter, groq, nebius and bedrock, which
                # honor the same payload (litellm maps it to bedrock's
                # `outputConfig.textFormat`). For a groq or bedrock model
                # without native support, litellm falls back to a forced tool
                # call itself.
                # OpenAI/Azure require the field  "additionalProperties"
                # Also OpenAI/Azure disallow the field "description" in $ref
                if "properties" in schema:
                    for prop_key, prop_value in schema["properties"].items():
                        if "$ref" in prop_value and "description" in prop_value:
                            del prop_value["description"]
                _set_if_unset(
                    kwargs,
                    {
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "structured_output",
                                "strict": True,
                                "schema": schema,
                            },
                        }
                    },
                )
                if self.model.startswith("openrouter"):
                    # Else an endpoint ignoring `response_format` answers in prose.
                    routing = dict(kwargs.get("provider") or {})
                    routing.setdefault("require_parameters", True)
                    chosen = {
                        str(name).lower()
                        for key in ("order", "only")
                        for name in routing.get(key) or ()
                    }
                    ignored = list(routing.get("ignore") or ())
                    known = {str(name).lower() for name in ignored}
                    ignored += [
                        name
                        for name in OPENROUTER_IGNORED_PROVIDERS
                        if name not in known and name not in chosen
                    ]
                    if ignored:
                        routing["ignore"] = ignored
                    kwargs["provider"] = routing
            elif self.model.startswith("gemini"):
                _set_if_unset(
                    kwargs,
                    {
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "schema": schema,
                            },
                            "strict": True,
                        }
                    },
                )
            elif self.model.startswith("xai"):
                _set_if_unset(
                    kwargs,
                    {
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "schema": schema,
                            },
                            "strict": True,
                        }
                    },
                )
            elif self.model.startswith("hosted_vllm"):
                _set_if_unset(
                    kwargs,
                    {
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "structured_output",
                                "schema": schema,
                            },
                            "strict": True,
                        }
                    },
                )
            else:
                provider = self.model.split("/")[0]
                raise ValueError(
                    f"LM provider '{provider}' not supported yet, please ensure that"
                    " they support constrained structured output and fill an issue."
                    f" Supported providers: {', '.join(SUPPORTED_PROVIDERS)}."
                )

        if self.api_base:
            kwargs.update(
                {
                    "api_base": self.api_base,
                }
            )
            if self.api_base.rstrip("/") == HOPSCOTCH_API_BASE and not kwargs.get(
                "api_key"
            ):
                # Never let litellm fall back to `OPENAI_API_KEY` for this host.
                kwargs["api_key"] = os.environ.get("HOPSCOTCH_API_KEY")
                if not kwargs["api_key"]:
                    raise ValueError("Set `HOPSCOTCH_API_KEY` to call Hopscotch models.")
        if streaming and schema:
            streaming = False
        if streaming:
            # Ask for the final usage chunk, so the stream's tokens and cost count.
            kwargs.update({"stream": True, "stream_options": {"include_usage": True}})
        # Enable prompt caching for the system instructions
        # (that only change during training not inference)
        if provider in ("gemini", "anthropic") and formatted_messages:
            system_message_with_cache_control = {
                **formatted_messages[0],
                "cache_control": {"type": "ephemeral"},
            }
            formatted_messages[0] = system_message_with_cache_control
        return _PreparedRequest(
            formatted_messages, schema, schema_had_thinking, streaming, kwargs
        )

    async def build_request(
        self,
        messages,
        schema=None,
        tools=None,
        tool_schemas=None,
        streaming=False,
        **kwargs,
    ):
        """What a call with these arguments would send, without sending it.

        Returns the arguments `call()` hands to litellm for the same
        `messages`, `schema`, `tools`, `tool_schemas` and keyword arguments:
        the model, the wire messages and every request parameter (the
        structured-output payload, the tools, the reasoning level, the
        provider routing). Transport settings (`timeout`, `caching`) are left
        out. Nothing is sent and the file cache is not read; deferred media
        references (a URL or a path) are left as given, not fetched. The
        request is a copy: changing it changes neither the model's defaults
        nor the arguments given. A setting that cannot be copied (a client,
        an SSL context) is the object the call would send.

        ```python
        import synalinks

        lm = synalinks.LanguageModel(model="openrouter/deepseek/deepseek-v4-flash")
        request = await lm.build_request(messages, schema=Answer.get_schema())
        print(request["provider"])  # the routing OpenRouter would receive
        ```

        Args:
            messages (ChatMessages | dict): The chat messages, as `call()`
                takes them.
            schema (dict): The target JSON schema (optional).
            tools (list | dict): `synalinks.modules.Tool`s the LM may call
                (optional). Mutually exclusive with `schema`.
            tool_schemas (list): Tool declarations already in wire shape
                (optional). Mutually exclusive with `schema`.
            streaming (bool): Whether the call would stream (optional): it
                sets `stream`, as in `call()`, unless a schema is given.
            **kwargs (keyword arguments): The call's own keyword arguments.

        Returns:
            (dict): `model`, `messages` and the request parameters, or None
                when there are no messages (a call sends nothing then).

        Raises:
            ValueError: Whatever `call()` refuses before sending (a schema
                with tools, or what the model itself cannot take).
        """
        if not messages:
            return None
        self._check_call(schema, tools, tool_schemas, streaming)
        prepared = await self._prepare_request(
            messages,
            schema,
            tools,
            tool_schemas,
            streaming,
            kwargs,
            resolve_media=False,
        )
        request = {"model": self.model, "messages": prepared.messages}
        request.update(prepared.kwargs)
        return {key: _copy_or_keep(value) for key, value in request.items()}

    def _check_call(self, schema, tools, tool_schemas, streaming):
        """Refuse a call this model cannot make, before anything is built.

        Raises:
            ValueError: If `schema` comes with `tools` or `tool_schemas`.
        """
        if schema and (tools or tool_schemas):
            raise ValueError(
                "`schema` and `tools` cannot be passed to the same LM call: "
                "schema forces structured output, while tools let the LM choose "
                "which to call. Declare the structured answer as one more tool "
                "(as the function-calling agent's `final_answer`), or split into "
                "two calls."
            )

    def _wire_schema(self, schema):
        """The schema this model is asked for: a copy of the caller's.

        A subclass whose backend takes a stricter shape rewrites it here, so
        `call()` and `build_request()` both send the rewritten one.
        """
        return copy.deepcopy(schema)

    async def _acompletion(self, formatted_messages, **kwargs):
        """Send one completion request and return the provider response.

        This is the transport seam: everything around it (message
        formatting, structured-output payload, cache, retry, fallback, usage
        accounting and response parsing) is provider-agnostic. A subclass
        that does not go through LiteLLM (e.g. `OAuthLanguageModel`)
        overrides this method and returns a LiteLLM-shaped response.

        Args:
            formatted_messages (list): The chat messages in OpenAI wire shape.
            **kwargs (keyword arguments): The request parameters.

        Returns:
            (ModelResponse): The provider response.
        """
        return await litellm.acompletion(
            model=self.model,
            messages=formatted_messages,
            timeout=self.timeout,
            caching=self.caching,
            **kwargs,
        )

    def _record_usage(
        self, usage, response_cost, elapsed_s, op_scope, hidden=None, calls=1
    ):
        """Add one answered call's usage and cost to the counters (all-time and
        `op_scope`'s), for a plain call and for a stream once it completes.

        The tokens and cost of a reply are spent even when it fails to parse,
        so they always count; `calls` counts successes only (pass `0` until
        the reply is known to be valid), which is what `ErrorRate` divides by.
        """
        usage = usage or {}
        hidden = hidden or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(
            usage.get("total_tokens") or (prompt_tokens + completion_tokens)
        )
        prompt_details = _safe_get(usage, "prompt_tokens_details")
        completion_details = _safe_get(usage, "completion_tokens_details")
        server_tool = _safe_get(usage, "server_tool_use")
        cached = _to_int(_safe_get(prompt_details, "cached_tokens"))
        cache_creation = _to_int(_safe_get(prompt_details, "cache_creation_tokens"))
        reasoning = _to_int(_safe_get(completion_details, "reasoning_tokens"))
        extras = {}
        for key in _PROMPT_DETAIL_KEYS:
            v = _safe_get(prompt_details, key)
            if v:
                extras[f"prompt_{key}"] = v
        cache_create_ttl = _safe_get(prompt_details, "cache_creation_token_details")
        for key in _CACHE_CREATION_TTL_KEYS:
            v = _safe_get(cache_create_ttl, key)
            if v:
                extras[f"cache_creation_{key}"] = v
        for key in _COMPLETION_DETAIL_KEYS:
            v = _safe_get(completion_details, key)
            if v:
                extras[f"completion_{key}"] = v
        for key in _SERVER_TOOL_KEYS:
            v = _safe_get(server_tool, key)
            if v:
                extras[f"server_{key}"] = v
        overhead = (
            hidden.get("litellm_overhead_time_ms") if isinstance(hidden, dict) else None
        )
        if overhead is not None:
            extras["litellm_overhead_time_ms"] = overhead
        self.last_call_prompt_tokens = prompt_tokens
        self.last_call_completion_tokens = completion_tokens
        self.last_call_tokens = total_tokens
        self.last_call_elapsed_s = elapsed_s
        self.last_call_cached_tokens = cached
        self.last_call_cache_creation_tokens = cache_creation
        self.last_call_reasoning_tokens = reasoning
        flat_increments = {
            "calls": calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens": total_tokens,
            "elapsed_s": elapsed_s,
            "cached_tokens": cached,
            "cache_creation_tokens": cache_creation,
            "reasoning_tokens": reasoning,
        }
        if response_cost is not None:
            flat_increments["cost"] = response_cost
        _CURRENT_CALL_USAGE.set(
            {
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "cache_read_input_tokens": cached,
                "cache_creation_input_tokens": cache_creation,
                "reasoning_tokens": reasoning,
                "cost": response_cost,
                "elapsed_s": elapsed_s,
                "finish_reason": None,
            }
        )
        _accumulate(self, "", flat_increments, extras)
        if op_scope is not None:
            _accumulate(self, f"{op_scope}_", flat_increments, extras)

    async def _call_with_retry(
        self, formatted_messages, schema, streaming, schema_had_thinking, **kwargs
    ):
        """Perform the LM call with tenacity retry logic."""
        logger = logging.getLogger(__name__)

        @retry(
            stop=stop_after_attempt(self.retry),
            # Honor a rate-limit `Retry-After` header (e.g. Azure OpenAI TPM
            # throttling); fall back to exponential backoff for other errors.
            wait=rate_limit_aware_wait(max_wait=self.retry_max_wait),
            # Not an empty reply a retry cannot change, nor a refused key.
            retry=retry_if_exception(
                lambda e: not isinstance(e, DeterministicStopError) and not refused(e)
            ),
            before_sleep=before_sleep_log(logger, logging.WARNING),
            reraise=True,
        )
        async def _do_call():
            response_str = ""
            try:
                t0 = time.perf_counter()
                response = await self._acompletion(formatted_messages, **kwargs)
                elapsed_s = time.perf_counter() - t0
                op_scope = current_op_scope()
                response_cost = None
                if hasattr(response, "_hidden_params"):
                    if "response_cost" in response._hidden_params:
                        response_cost = response._hidden_params["response_cost"]
                        if response_cost is not None:
                            self.last_call_cost = response_cost
                # A stream's iterator records its usage once it completes.
                if not streaming:
                    self._record_usage(
                        response.get("usage"),
                        response_cost,
                        elapsed_s,
                        op_scope,
                        getattr(response, "_hidden_params", None),
                        calls=0,
                    )
                if streaming:
                    return StreamingIterator(
                        response,
                        language_model=self,
                        op_scope=op_scope,
                        request_start=t0,
                        trajectory_start=current_trajectory_start(),
                    )
                if not response.get("choices"):
                    raise ValueError(
                        "Empty response from the language model: no choices returned."
                    )
                response_message = response["choices"][0]["message"]
                finish_reason = _safe_get(response["choices"][0], "finish_reason")
                self.last_call_finish_reason = finish_reason
                if _CURRENT_CALL_USAGE.get():
                    _CURRENT_CALL_USAGE.get()["finish_reason"] = finish_reason
                wire_tool_calls = _safe_get(response_message, "tool_calls", None)
                refusal = _safe_get(response_message, "refusal")
                audio = _safe_get(response_message, "audio")
                if audio is not None and hasattr(audio, "model_dump"):
                    audio = audio.model_dump()
                if schema and wire_tool_calls:
                    # A reply carrying the structured output as a tool call
                    # (e.g. a caller's own tool payload): the JSON is the
                    # call's `arguments`, while `content` is empty or a
                    # short preamble. Read it wherever a tool call came
                    # back, whatever the provider.
                    arguments = _safe_get(
                        _safe_get(wire_tool_calls[0], "function"), "arguments", ""
                    )
                    if isinstance(arguments, (dict, list)):
                        arguments = orjson.dumps(arguments).decode()
                    response_str = arguments.strip() if arguments else ""
                    if not response_str:
                        raise ValueError(
                            "The language model returned a structured_output tool "
                            "call without arguments."
                        )
                else:
                    # Anthropic and other providers use response_format,
                    # which returns content in message["content"]
                    response_str = response_message["content"]
                    if not response_str and not wire_tool_calls and not audio:
                        if refusal:
                            raise ValueError(
                                "The language model refused to answer: " + refusal
                            )
                        if finish_reason in DETERMINISTIC_FINISH_REASONS:
                            raise DeterministicStopError(
                                _empty_response_message(finish_reason),
                                finish_reason,
                            )
                        raise ValueError(_empty_response_message(finish_reason))
                    response_str = response_str.strip() if response_str else ""
                reasoning_content = response_message.get("reasoning_content")
                thinking_blocks = response_message.get("thinking_blocks")
                if schema:
                    if not response_str and refusal:
                        raise ValueError(
                            "The language model refused to produce the "
                            "structured output: " + refusal
                        )
                    json_instance = orjson.loads(response_str)
                    if (
                        reasoning_content
                        and schema_had_thinking
                        and self._reasoning_trace
                    ):
                        # The trace replaces whatever the model wrote there, and
                        # comes first, where the schema holds it, as it would
                        # had the model written it.
                        json_instance.pop("thinking", None)
                        json_instance = {"thinking": reasoning_content, **json_instance}
                    elif schema_had_thinking and "thinking" not in json_instance:
                        # Left to a trace this response did not carry.
                        json_instance = {"thinking": "", **json_instance}
                else:
                    # OpenAI's nested tool-call envelope is the synalinks
                    # `ToolCall` shape (`{id, type, function: {name,
                    # arguments}}`), the `arguments` the JSON-encoded string
                    # the model wrote: parsed when the tool is called.
                    parsed_tool_calls = None
                    if wire_tool_calls:
                        parsed_tool_calls = []
                        for tc in wire_tool_calls:
                            fn = _safe_get(tc, "function")
                            args = _safe_get(fn, "arguments", "")
                            if isinstance(args, (dict, list)):
                                args = orjson.dumps(args).decode()
                            parsed_tool_calls.append(
                                {
                                    "id": _safe_get(tc, "id"),
                                    "type": "function",
                                    "function": {
                                        "name": _safe_get(fn, "name"),
                                        # A call without arguments is sent back as `{}`.
                                        "arguments": args or "{}",
                                    },
                                }
                            )
                    json_instance = {
                        "role": ChatRole.ASSISTANT,
                        "content": response_str,
                    }
                    if reasoning_content:
                        json_instance["reasoning_content"] = reasoning_content
                    if thinking_blocks:
                        json_instance["thinking_blocks"] = thinking_blocks
                    if parsed_tool_calls:
                        json_instance["tool_calls"] = parsed_tool_calls
                    if refusal:
                        json_instance["refusal"] = refusal
                    if audio:
                        json_instance["audio"] = audio
                # A valid reply: only now is it a successful call.
                self._record_event("calls")
                return JsonDataModel(
                    json=json_instance,
                    schema=schema if schema else ChatMessage.get_schema(),
                    name=f"{self.name}_response",
                )
            except Exception as e:
                warnings.warn(
                    f"Error occured while trying to call {self}: "
                    + str(e)
                    + f"\nReceived response={shorten_text(response_str)}"
                )
                raise

        return await _do_call()

    @classmethod
    def supported_providers(cls):
        """Returns the provider prefixes supported for structured output.

        These are the values accepted before the `/` in `model`, e.g.
        `"openai"` in `"openai/gpt-4o-mini"`. Some are routed to a different
        litellm provider internally (`ollama` to `ollama_chat`, `vllm` to
        `hosted_vllm`, `doubleword` to `openai`, `mirai` and `sglang` to
        `hosted_vllm`); the names listed here are the ones to write in `model`.
        Other litellm providers can still be used for plain chat completion, but
        structured output raises for them.

        ```python
        import synalinks

        print(synalinks.LanguageModel.supported_providers())
        ```

        Returns:
            (list): The sorted list of supported provider prefixes.
        """
        return list(SUPPORTED_PROVIDERS)

    @classmethod
    def provider_info(cls, provider):
        """Returns what a frontend needs to set a provider up.

        ```python
        import synalinks

        print(synalinks.LanguageModel.provider_info("ollama"))
        ```

        Args:
            provider (str): A provider prefix from `supported_providers()`.

        Returns:
            (dict): `provider`, `env` (the environment variables to set, each
                `{"name", "required", "secret"}`), `default_api_base` (or
                `None`) and `lists_models_from` (`"server"` when
                `supported_models()` asks the provider's server, else
                `"catalog"`).

        Raises:
            ValueError: If the provider is not supported.
        """
        model_catalog.check_provider(
            provider, cls.supported_providers(), "language model"
        )
        return model_catalog.provider_info(provider, model_catalog.PROVIDERS[provider])

    @classmethod
    async def supported_models(cls, provider, api_base=None):
        """Returns the language models a provider offers.

        Self-hosted providers and open catalogs (Ollama, vLLM, SGLang, Mirai,
        OpenRouter, Doubleword, Hopscotch) are asked for the models they serve, keeping
        the Ollama models that can chat. The others are listed from litellm's model table;
        for OpenAI with `OPENAI_API_KEY` set, narrowed to the models the account
        can use (with its fine-tuned models), from OpenAI's live list.

        ```python
        import synalinks

        print(await synalinks.LanguageModel.supported_models("ollama"))
        ```

        Args:
            provider (str): A provider prefix from `supported_providers()`.
            api_base (str): Optional. The server to ask, for a provider listed
                from its server or from OpenAI's live list (defaults to its base
                URL variable, then to its default endpoint, see
                `provider_info()`).

        Returns:
            (list): The sorted model IDs, ready to pass as `model`
                (e.g. `"openai/gpt-4o-mini"`).

        Raises:
            ValueError: If the provider is not supported, or no endpoint is
                known to list its models from.
            ConnectionError: If the provider's server cannot be reached.
        """
        model_catalog.check_provider(
            provider, cls.supported_providers(), "language model"
        )
        info = model_catalog.PROVIDERS[provider]
        if info.get("server"):
            return await model_catalog.server_models(
                provider, info, api_base, ollama_capability="completion"
            )
        return await model_catalog.account_models(
            provider, model_catalog.catalog_models(provider, ("chat",)), api_base
        )

    @classmethod
    def model_info(cls, model):
        """Returns a model's info from litellm's model table.

        ```python
        import synalinks

        print(synalinks.LanguageModel.model_info("openai/gpt-4o-mini"))
        ```

        Args:
            model (str): The model, e.g. `"openai/gpt-4o-mini"`.

        Returns:
            (dict): `max_input_tokens`, `max_output_tokens`,
                `input_cost_per_token`, `output_cost_per_token` (each `None`
                when unknown) and `capabilities` (e.g. `["vision"]`), or
                `None` when litellm does not know the model (e.g. a
                self-hosted one).
        """
        return model_catalog.model_info(model)

    # False when the transport returns no full trace: the model writes `thinking`.
    _reasoning_trace = True

    # True when the transport takes images inside a tool result, for any model.
    _tool_result_images = False

    async def supports_reasoning(self):
        """Whether the model reasons natively.

        Decides, ahead of a call with a reasoning effort, whether the effort is
        forwarded and whether `thinking` is left out of the schema (filled from
        the response's `reasoning_content` instead). Read from the
        `supports_reasoning` argument only: no request is sent and no model
        table is looked up.

        ```python
        import synalinks

        lm = synalinks.LanguageModel(
            model="vllm/Qwen/Qwen3-8B",
            supports_reasoning=True,
        )
        print(await lm.supports_reasoning())  # True
        ```

        Returns:
            (bool): True if the model returns a native reasoning trace.
        """
        return bool(self._supports_reasoning)

    async def supports_vision(self):
        """Whether the model accepts images in its input.

        Read from the `supports_vision` argument only: no request is sent and
        no model table is looked up.

        ```python
        import synalinks

        lm = synalinks.LanguageModel(
            model="vllm/Qwen/Qwen2.5-VL-7B-Instruct",
            supports_vision=True,
        )
        print(await lm.supports_vision())  # True
        ```

        Returns:
            (bool): True if the model takes images.
        """
        return bool(self._supports_vision)

    async def supports_audio(self):
        """Whether the model accepts audio in its input.

        Read from the `supports_audio` argument only: no request is sent and
        no model table is looked up.

        ```python
        import synalinks

        lm = synalinks.LanguageModel(
            model="gemini/gemini-2.5-flash",
            supports_audio=True,
        )
        print(await lm.supports_audio())  # True
        ```

        Returns:
            (bool): True if the model takes audio.
        """
        return bool(self._supports_audio)

    def supports_softprompt(self):
        """Whether the provider accepts soft prompts (prompt embeddings).

        Only vLLM takes embeddings in place of prompt tokens (its
        ``prompt_embeds`` input, served with ``--enable-prompt-embeds``); the
        hosted APIs take text and media only.

        Returns:
            (bool): True if the model is served by vLLM.
        """
        return self.model.startswith("hosted_vllm")

    def get_config(self):
        config = {
            "model": self.model,
            "api_base": self.api_base,
            "timeout": self.timeout,
            "retry": self.retry,
            "retry_max_wait": self.retry_max_wait,
            "caching": self.caching,
            "cache_dir": self.cache_dir,
            "supports_reasoning": self._supports_reasoning,
            "supports_vision": self._supports_vision,
            "supports_audio": self._supports_audio,
            "name": self.name,
            "description": self.description,
            **{
                k: v
                for k, v in self.default_kwargs.items()
                if not model_catalog.is_secret_kwarg(k)
            },
        }
        if self.fallback:
            fallback_config = {
                "fallback": serialization_lib.serialize_synalinks_object(
                    self.fallback,
                )
            }
            return {**fallback_config, **config}
        else:
            return config

    @classmethod
    def from_config(cls, config):
        if "fallback" in config:
            fallback = serialization_lib.deserialize_synalinks_object(
                config.pop("fallback")
            )
            return cls(fallback=fallback, **config)
        else:
            return cls(**config)

    def __repr__(self):
        api_base = f" api_base={self.api_base}" if self.api_base else ""
        return f"<LanguageModel model={self.model}{api_base}>"


class StreamingIterator:
    """Async iterator over LM stream chunks.

    Wraps litellm's `CustomStreamWrapper` (which is async-iterable via
    `__aiter__`/`__anext__`) and yields one normalized dict per
    non-empty chunk: `{"role": "assistant", "reasoning_content": ..., "content": ...}`.
    Chunks containing only role/finish markers are skipped so reasoning-only
    deltas don't terminate the stream prematurely.

    Also accepts a plain sync iterator, useful for tests that mock
    `litellm.acompletion`.

    When `language_model` and `request_start` are provided, the iterator times
    each consumed stream and, once exhausted, records two latencies onto the
    LM's operational counters (all-time + the phase captured at request time):
    the call itself, with the usage and cost of the final usage chunk, then
    time-to-first-token (request start -> first non-empty chunk) and
    time-to-last-token (request start -> final non-empty chunk). These drive
    the `AvgTimeToFirstToken` / `AvgTimeToLastToken` metrics. A stream that the
    caller abandons before exhaustion is not recorded (no terminal timing).

    When `trajectory_start` is also provided (an agent set a `trajectory_scope`),
    a third latency is recorded: whole-trajectory time-to-first-token, measured
    from the outermost agent's start (so it includes every tool-calling round)
    to the first token of the final answer. This drives
    `AvgTrajectoryTimeToFirstToken`.
    """

    def __init__(
        self,
        iterator,
        *,
        language_model=None,
        op_scope=None,
        request_start=None,
        trajectory_start=None,
    ):
        self._iterator = iterator
        self._is_async = hasattr(iterator, "__anext__") or hasattr(iterator, "__aiter__")
        self._language_model = language_model
        self._op_scope = op_scope
        self._request_start = request_start
        self._trajectory_start = trajectory_start
        self._first_token_time = None
        self._last_token_time = None
        self._recorded = False
        # Accumulates every yielded token so the full assistant message can
        # be handed to `_on_complete` (the on-disk cache writer) once the
        # stream is drained. An abandoned stream never fires the callback.
        self._content_parts = []
        self._reasoning_parts = []
        self._on_complete = None
        # The final usage chunk (`stream_options.include_usage`).
        self._usage = None
        self._cost = None

    def __aiter__(self):
        return self

    def _fire_on_complete(self):
        """Hand the fully-accumulated assistant message to `_on_complete`
        (at most once, and only when the stream actually yielded tokens)."""
        callback = self._on_complete
        if callback is None or not (self._content_parts or self._reasoning_parts):
            return
        self._on_complete = None
        json_instance = {
            "role": ChatRole.ASSISTANT,
            "content": "".join(self._content_parts),
        }
        if self._reasoning_parts:
            json_instance["reasoning_content"] = "".join(self._reasoning_parts)
        callback(json_instance)

    def _record_latencies(self):
        """Accumulate time-to-first / time-to-last token onto the LM counters.

        Idempotent and a no-op when no token was ever yielded or no timing
        context was supplied (e.g. the test-only sync-iterator path).
        """
        if self._recorded:
            return
        self._recorded = True
        lm = self._language_model
        if lm is None or self._request_start is None:
            return
        cost = self._cost
        if cost is None:
            hidden = getattr(self._iterator, "_hidden_params", None) or {}
            cost = hidden.get("response_cost")
        if cost is None and self._usage:
            try:
                cost = sum(
                    litellm.cost_per_token(
                        model=lm.model,
                        prompt_tokens=int(self._usage.get("prompt_tokens") or 0),
                        completion_tokens=int(self._usage.get("completion_tokens") or 0),
                    )
                )
            except Exception:  # noqa: BLE001
                cost = None  # A model litellm has no price for.
        if cost is not None:
            lm.last_call_cost = cost
        lm._record_usage(
            self._usage, cost, time.perf_counter() - self._request_start, self._op_scope
        )
        if self._first_token_time is None:
            return
        increments = {
            "streaming_calls": 1,
            "streaming_ttft_s": self._first_token_time - self._request_start,
            "streaming_ttlt_s": self._last_token_time - self._request_start,
        }
        # Whole-trajectory TTFT, only when this streamed call ran inside an agent
        # trajectory: time from the (outermost) agent's start to the first token.
        if self._trajectory_start is not None:
            increments["trajectory_calls"] = 1
            increments["trajectory_ttft_s"] = (
                self._first_token_time - self._trajectory_start
            )
        _accumulate(lm, "", increments, None)
        if self._op_scope is not None:
            _accumulate(lm, f"{self._op_scope}_", increments, None)

    async def __anext__(self):
        while True:
            try:
                if self._is_async:
                    chunk = await self._iterator.__anext__()
                else:
                    chunk = next(self._iterator)
            except (StopAsyncIteration, StopIteration):
                self._record_latencies()
                self._fire_on_complete()
                raise StopAsyncIteration
            usage = _safe_get(chunk, "usage")
            if usage:
                self._usage = usage
                hidden = getattr(chunk, "_hidden_params", None) or {}
                self._cost = hidden.get("response_cost", self._cost)
            if not chunk.get("choices"):
                continue  # The usage-only chunk.
            delta = chunk["choices"][0].get("delta") or {}
            content = delta.get("content")
            thinking = delta.get("reasoning_content")
            if content or thinking:
                now = time.perf_counter()
                if self._first_token_time is None:
                    self._first_token_time = now
                self._last_token_time = now
                out = {"role": ChatRole.ASSISTANT}
                if thinking:
                    out["reasoning_content"] = thinking
                    self._reasoning_parts.append(thinking)
                if content:
                    out["content"] = content
                    self._content_parts.append(content)
                return out

    async def aconsume(self, name=None):
        """Drain the stream to exhaustion and return a concrete assistant
        `ChatMessage` `JsonDataModel`.

        The result is the same shape a non-streamed schema-less LM call
        returns (role `assistant`, joined `content`, joined `reasoning_content`
        when present), so a drained stream is indistinguishable downstream from
        an ordinary prediction -- which is what lets the batched predict /
        evaluate loops stream and still score the output. Exhausting the stream
        here also records the time-to-first / time-to-last token latencies.
        """
        content_parts = []
        reasoning_parts = []
        async for chunk in self:
            content = chunk.get("content")
            reasoning = chunk.get("reasoning_content")
            if content:
                content_parts.append(content)
            if reasoning:
                reasoning_parts.append(reasoning)
        json_instance = {
            "role": ChatRole.ASSISTANT,
            "content": "".join(content_parts),
        }
        if reasoning_parts:
            json_instance["reasoning_content"] = "".join(reasoning_parts)
        return JsonDataModel(
            json=json_instance,
            schema=ChatMessage.get_schema(),
            name=name,
        )
