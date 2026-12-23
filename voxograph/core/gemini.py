"""voxograph.core.gemini - Gemini provider (google-genai).

Gemini-specific code only: the SDK client, generation config, one
text-generation call, and the ordered Gemini model catalogue. Provider
dispatch, retry/fallback, and the phonetic rewrite pipeline live in
``voxograph.core.ai``.
"""


import threading

from .constants import (
    GEMINI_MODELS,
    _AI_MAX_OUTPUT_TOKENS,
    _GEMINI_REQUEST_TIMEOUT_MS,
)


# Per-model thinking mode discovered at runtime so models that reject
# thinking_budget=0 (e.g. gemini-3.5-flash-lite) fall back cleanly without
# tripping INVALID_ARGUMENT on every request.
_THINKING_MODE_FALLBACK = ('budget_0', 'level_minimal', 'default')
_MODEL_THINKING_MODE = {}
_MODEL_THINKING_MODE_LOCK = threading.Lock()


def _import_genai():
    """Import google-genai lazily so non-Gemini paths stay usable without it."""
    from google import genai
    from google.genai import types
    return genai, types


def _ai_generate_config(thinking_mode='budget_0'):
    """Build the generation config shared by every Gemini call.

    Thinking is disabled by default (thinking_budget=0) so hidden reasoning
    tokens do not consume the max_output_tokens budget needed for long
    phonetic rewrites. Models that reject thinking_budget=0 fall back to
    ThinkingLevel.MINIMAL and then to the model default in _gemini_generate().
    """
    _genai, types = _import_genai()
    kwargs = dict(
        max_output_tokens=_AI_MAX_OUTPUT_TOKENS,
        # These calls declare no tools, so AFC has nothing to execute. Without
        # this the SDK still runs its AFC wrapper and logs a multi-line
        # "Direct use of automatic function calling (AFC) ..." warning before
        # the first request. Disabling it keeps the request path plain and the
        # console clean (the code never uses tools, so no Chat session needed).
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    if thinking_mode == 'budget_0':
        kwargs['thinking_config'] = types.ThinkingConfig(thinking_budget=0)
    elif thinking_mode == 'level_minimal':
        kwargs['thinking_config'] = types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.MINIMAL)
    return types.GenerateContentConfig(**kwargs)


# ---------------------------------------------------------------------------
# Gemini API usage guidance (AFC)
# ---------------------------------------------------------------------------
# Automatic Function Calling (AFC) is how the google-genai SDK executes the
# function calls the model returns. Whenever Gemini is invoked with tools /
# function declarations, drive AFC through a Chat session:
#
#   chat = client.chats.create(model=model, config=config_with_tools)
#   chat.send_message(contents)          # non-streaming  → recommended
#   chat.send_message_stream(contents)   # streaming      → recommended
#
# Direct use of AFC through Models.generate_content / Models.generate_content_stream
# is NOT recommended: those raw entry points bypass chat-managed context, and the
# SDK logs the warning "Direct use of automatic function calling (AFC) in
# Models.generate_content_stream is not recommended. Instead, we recommend to use
# AFC in Chat.send_message_stream." Use Chat.send_message (or
# Chat.send_message_stream) instead. The plain no-tools call below is the only
# place the code may still hit client.models.generate_content directly.


def _gemini_client(api_key):
    """Build a Gemini client whose HTTP requests time out after
    _GEMINI_REQUEST_TIMEOUT_SECS seconds."""
    genai, types = _import_genai()
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=_GEMINI_REQUEST_TIMEOUT_MS),
    )


def gemini_models_for():
    """Ordered Gemini fallback list (newest/flashiest first)."""
    return GEMINI_MODELS


def _gemini_generate(api_key, model, contents):
    """One non-streaming Gemini text-generation call."""
    client = _gemini_client(api_key)
    try:
        with _MODEL_THINKING_MODE_LOCK:
            start_mode = _MODEL_THINKING_MODE.get(model, _THINKING_MODE_FALLBACK[0])
        start_idx = (_THINKING_MODE_FALLBACK.index(start_mode)
                     if start_mode in _THINKING_MODE_FALLBACK else 0)
        modes = _THINKING_MODE_FALLBACK[start_idx:]

        response = None
        for idx, mode in enumerate(modes):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=_ai_generate_config(thinking_mode=mode),
                )
                if idx > 0 or start_mode != mode:
                    with _MODEL_THINKING_MODE_LOCK:
                        _MODEL_THINKING_MODE[model] = mode
                break
            except Exception as exc:
                if idx < len(modes) - 1 and 'INVALID_ARGUMENT' in str(exc):
                    continue
                raise
    finally:
        close = getattr(client, 'close', None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    candidates = getattr(response, 'candidates', None) or []
    if candidates:
        finish_reason = str(getattr(candidates[0], 'finish_reason', '') or '')
        if 'MAX_TOKENS' in finish_reason.upper():
            from .ai import AITruncatedError
            usage = getattr(response, 'usage_metadata', None)
            detail = ''
            if usage is not None:
                out_toks = getattr(usage, 'candidates_token_count', None)
                thought_toks = getattr(usage, 'thoughts_token_count', None)
                parts = []
                if out_toks is not None:
                    parts.append(f'output_tokens={out_toks}')
                if thought_toks:
                    parts.append(f'thought_tokens={thought_toks}')
                if parts:
                    detail = f" ({', '.join(parts)}, limit={_AI_MAX_OUTPUT_TOKENS})"
            raise AITruncatedError(
                f'Gemini model {model} hit max_output_tokens and truncated the response{detail}.')
    return response
