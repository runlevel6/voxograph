"""voxograph.core.ai - Provider-agnostic AI processing.

This module owns everything that is not specific to a single provider:
request dispatch, API-key handling, the timeout / fallback / retry machinery,
engine-specific phonetic ruleset selection, and the whole chapter-rewrite
pipeline (packing, splitting, and phonetics correction).

Provider-specific request construction and model catalogues live in
``voxograph.core.gemini`` and ``voxograph.core.deepseek``.
"""


import math
import threading
import time

from .constants import (
    AI_PROVIDER_DEEPSEEK, AI_PROVIDER_GEMINI,
    _AI_CLAUSE_BREAK_RE, _AI_MIN_AGGREGATE_CHARS, _AI_MIN_AGGREGATE_TOKENS,
    _AI_MIN_PREFIX_CHARS, _AI_PARAGRAPH_BREAK_RE, _AI_PART_JOIN,
    _AI_PART_MARKER, _AI_REWRITE_MAX_CHARS, _AI_SENTENCE_BREAK_RE,
    _AI_TRUNCATION_MAX_SPLITS, _AI_TRUNCATION_MIN_SPLIT_CHARS,
    _CHATTERBOX_PHONETIC_RULES, _CHATTERBOX_TAG_RULES,
    _DAILY_QUOTA_ERROR_MARKERS, _GEMINI_REQUEST_TIMEOUT_SECS,
    _GEMINI_RETRY_DELAYS_SECS, _NON_RETRYABLE_ERROR_MARKERS,
    _PHONETIC_RULES, _QUOTA_DAILY_RETRY_DELAY_SECS, _QUOTA_ERROR_MARKERS,
    _QUOTA_RETRY_DELAY_RE,
)
from .deepseek import (
    DeepSeekAPIError,
    _DEEPSEEK_NON_RETRYABLE_STATUS,
    _deepseek_generate,
    _is_deepseek_model,
    deepseek_models_for,
)
from .gemini import _gemini_generate, gemini_models_for


# ---------------------------------------------------------------------------
# Provider dispatch
# ---------------------------------------------------------------------------


def ai_provider_for_model(model):
    """Return the provider that serves `model`."""
    return AI_PROVIDER_DEEPSEEK if _is_deepseek_model(model) else AI_PROVIDER_GEMINI


def _ai_models_for(model):
    """Fallback list for the provider that serves `model`.

    Each provider owns its own catalogue; this only routes the request to the
    right one. DeepSeek models are few, so the requested model is tried first
    and the remaining DeepSeek models follow. Gemini keeps its long curated
    list regardless of which Gemini sentinel the caller passed.
    """
    if _is_deepseek_model(model):
        return deepseek_models_for(model)
    return gemini_models_for()


def _ai_generate_content(api_key, model, contents):
    """Dispatch one text-generation request to the provider for `model`."""
    if _is_deepseek_model(model):
        return _deepseek_generate(api_key, model, contents)
    return _gemini_generate(api_key, model, contents)


# ---------------------------------------------------------------------------
# API key handling
# ---------------------------------------------------------------------------


def _sanitize_api_key(api_key):
    if not api_key:
        return ''
    cleaned = api_key.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ').strip()
    if cleaned != api_key or any(c.isspace() for c in api_key):
        cleaned = ' '.join(cleaned.split())
    return cleaned


def _api_key_problem(api_key, model):
    """Return a user-facing key problem, or None when the key looks usable."""
    api_key = _sanitize_api_key(api_key)
    if not api_key:
        return 'API key is missing.'
    if _is_deepseek_model(model):
        if not api_key.startswith('sk-'):
            return "DeepSeek API keys typically start with 'sk-'."
    elif not api_key.startswith('AIza'):
        return "Gemini API keys typically start with 'AIza'."
    return None


# ---------------------------------------------------------------------------
# Timeout / fallback / retry (shared by every provider)
# ---------------------------------------------------------------------------


class AITimeoutError(RuntimeError):
    """No response from an AI model within _GEMINI_REQUEST_TIMEOUT_SECS.

    The message carries no non-retryable marker, so the model-fallback loop
    treats it as transient and moves straight on to the next model."""


class AITruncatedError(RuntimeError):
    """The AI model hit its output token limit and truncated the response.

    Retrying the exact same request on the same or another model wastes time,
    so the fallback/retry wrappers propagate this immediately and let the
    rewrite pipeline split the chunk and retry smaller pieces."""


# Historical name kept so existing imports keep working.
GeminiTimeoutError = AITimeoutError


def _render_progress_bar(elapsed, total, width=20):
    """Render a text progress bar showing elapsed/total progress."""
    fraction = max(0.0, min(1.0, elapsed / total))
    filled = int(width * fraction)
    bar = '█' * filled + '░' * (width - filled)
    return f'[{bar}]'


def _call_gemini_with_timeout(func, *args, timeout=_GEMINI_REQUEST_TIMEOUT_SECS,
                              stop_event=None, label=None, **kwargs):
    """Run func(*args, **kwargs) under a watchdog and print a live progress bar.

    The call runs in a daemon worker thread so the main thread can update the
    progress bar each second. If func does not return within `timeout`
    seconds, an AITimeoutError is raised so the caller can try the next model.
    The worker also carries the same HTTP timeout on its client, so a hung
    request is abandoned on both the watchdog and the socket side.
    """
    outcome = {}

    def _run():
        try:
            outcome['value'] = func(*args, **kwargs)
        except BaseException as exc:  # reported to the caller below
            outcome['exc'] = exc

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    start = time.monotonic()
    label = label or 'model'
    printed = False

    while worker.is_alive():
        elapsed = time.monotonic() - start
        remaining = timeout - elapsed
        if remaining <= 0:
            break
        if stop_event and stop_event.is_set():
            break
        bar = _render_progress_bar(elapsed, timeout)
        print(f'\033[96m[AI] {label}: waiting for response {bar} '
              f'{math.ceil(remaining)}s left\033[0m', end='\r', flush=True)
        printed = True
        worker.join(min(1.0, remaining))

    if printed:
        # Move to a fresh line so subsequent output does not overwrite the bar.
        print()

    if stop_event and stop_event.is_set():
        raise RuntimeError('Stopped by user.')
    if worker.is_alive():
        raise AITimeoutError(
            f'No response from {label} within {timeout}s.')
    if 'exc' in outcome:
        raise outcome['exc']
    return outcome['value']


def _is_daily_quota_error(exc) -> bool:
    """True when the model has exhausted its *daily* quota.

    Gemini reports this as RESOURCE_EXHAUSTED with a QuotaFailure whose quotaId
    is per-model (``GenerateRequestsPerDayPerProjectPerModel-FreeTier``) and a
    ``retryDelay`` measured in hours. Such a model is useless for this run, but
    other models keep their own quota, so the caller should skip it and move on
    instead of aborting the whole fallback.
    """
    msg = str(exc)
    if not any(marker in msg for marker in _QUOTA_ERROR_MARKERS):
        return False
    if any(marker in msg for marker in _DAILY_QUOTA_ERROR_MARKERS):
        return True
    match = _QUOTA_RETRY_DELAY_RE.search(msg)
    if match:
        try:
            return float(match.group(1)) > _QUOTA_DAILY_RETRY_DELAY_SECS
        except ValueError:
            return False
    return False


def _try_gemini_models(func, *args, stop_event=None, post_event=None, models=None, **kwargs):
    """
    Try calling func(model, *args, **kwargs) with each model in `models`
    (the Gemini catalogue by default) until one succeeds. func must accept
    `model` as its first argument.

    When a DeepSeek model is selected, the caller passes the DeepSeek model
    list so the same fallback/retry machinery drives either provider.

    Each model is tried once; a busy/unavailable model (retryable error, e.g.
    503) waits 1 minute and retries the SAME model once before moving on — a
    demand spike is usually temporary and the first model is often still the
    best bet. A model that produces no response within
    _GEMINI_REQUEST_TIMEOUT_SECS is abandoned and the next model is tried.
    Only when EVERY model fails in a pass does the whole list wait a backoff
    delay and get retried (1, 2, 3, then 4 minutes); after the last round the
    final exception is raised.

    Daily-quota errors are model-specific (Gemini's free tier is limited per
    model). An exhausted model is marked for the rest of the run and every
    subsequent request skips it outright instead of burning a full
    _GEMINI_REQUEST_TIMEOUT_SECS wait to rediscover it — the logs showed the
    same model being tried on every chapter request. The remaining models are
    still tried. If every model in a pass is out of daily quota, the run gives
    up at once instead of waiting for a reset that is hours away.

    Permanent errors (bad key, permission denied, invalid argument) are not
    model-specific, so they abort immediately without trying other models.
    """
    last_exc = None
    model_list = tuple(models or gemini_models_for())
    total_rounds = len(_GEMINI_RETRY_DELAYS_SECS) + 1
    give_up_for_quota = False
    for round_index in range(total_rounds):
        if round_index > 0:
            print(f'\033[96m[AI] Retry round {round_index}/{total_rounds - 1} '
                  f'(all {len(model_list)} models)\033[0m')
        failed_models = 0
        quota_models = 0
        available = [m for m in model_list if not _is_exhausted(m)]
        if not available:
            give_up_for_quota = True
            print('\033[91m[AI] Every model is out of daily quota. '
                  'Not waiting for a reset that is hours away.\033[0m')
            break
        for i, model in enumerate(model_list):
            if stop_event and stop_event.is_set():
                if last_exc:
                    raise last_exc
                raise RuntimeError('Stopped by user.')
            if _is_exhausted(model):
                continue
            print(f'\033[96m[AI] Trying model {i+1}/{len(model_list)}: {model}\033[0m')
            try:
                return _call_gemini_with_timeout(func, model, *args,
                                                 stop_event=stop_event, label=model, **kwargs)
            except AITruncatedError:
                raise
            except AITimeoutError as e:
                last_exc = e
                failed_models += 1
                print(f'\033[93m[AI] Model {model} gave no response within '
                      f'{_GEMINI_REQUEST_TIMEOUT_SECS}s. Trying next model...\033[0m')
                continue
            except Exception as e:
                last_exc = e
                failed_models += 1
                if stop_event and stop_event.is_set():
                    raise
                # Model not found (404): skip this model permanently for this
                # run and try the next one instead of aborting the whole list.
                if _is_model_not_found_error(e):
                    _mark_exhausted(model)
                    quota_models += 1
                    print(f'\033[93m[AI] Model {model} is unavailable (not found). '
                          f'Trying next model...\033[0m')
                    continue
                # Permanent error: not model-specific, so no point trying others.
                if not _is_retryable_gemini_error(e):
                    print(f'\033[91m[AI] Model {model} failed with non-retryable error: {e}\033[0m')
                    print('\033[91m[AI] Stopping model fallback (error is not model-specific)\033[0m')
                    raise
                # Daily quota is enforced per model: skip this one for the rest
                # of the run (a 1-minute retry cannot help) and keep the
                # fallback going — never re-try it on the next request.
                if _is_daily_quota_error(e):
                    _mark_exhausted(model)
                    quota_models += 1
                    print(f'\033[93m[AI] Model {model} is out of daily quota. '
                          f'Trying next model...\033[0m')
                    continue
                # Busy/unavailable (e.g. 503): wait 1 minute and retry the
                # SAME model once — a demand spike is usually temporary and
                # the first model is often still the best bet. If the retry
                # also fails, move on to the next model.
                print(f'\033[93m[AI] Model {model} failed: {e}. Waiting 1 '
                      f'minute before retrying {model}...\033[0m')
                _sleep_with_stop_event(60, stop_event)
                if stop_event and stop_event.is_set():
                    if last_exc:
                        raise last_exc
                    raise RuntimeError('Stopped by user.')
                print(f'\033[96m[AI] Retrying model {i+1}/{len(model_list)}: '
                      f'{model}\033[0m')
                try:
                    return _call_gemini_with_timeout(func, model, *args,
                                                     stop_event=stop_event, label=model, **kwargs)
                except AITruncatedError:
                    raise
                except Exception as retry_exc:
                    last_exc = retry_exc
                    if stop_event and stop_event.is_set():
                        raise
                    if _is_model_not_found_error(retry_exc):
                        _mark_exhausted(model)
                        quota_models += 1
                        print(f'\033[93m[AI] Model {model} is unavailable (not found). '
                              f'Trying next model...\033[0m')
                        continue
                    if not _is_retryable_gemini_error(retry_exc):
                        print(f'\033[91m[AI] Model {model} retry failed with '
                              f'non-retryable error: {retry_exc}\033[0m')
                        print('\033[91m[AI] Stopping model fallback '
                              '(error is not model-specific)\033[0m')
                        raise
                    if _is_daily_quota_error(retry_exc):
                        _mark_exhausted(model)
                        quota_models += 1
                        print(f'\033[93m[AI] Model {model} is out of daily quota. '
                              f'Trying next model...\033[0m')
                        continue
                    print(f'\033[93m[AI] Model {model} retry also failed: '
                          f'{retry_exc}. Trying next model...\033[0m')
        if failed_models and quota_models == failed_models:
            give_up_for_quota = True
            print('\033[91m[AI] Every model is out of daily quota or unavailable. '
                  'Not waiting for a reset that is hours away.\033[0m')
            break
        if round_index < len(_GEMINI_RETRY_DELAYS_SECS):
            delay = _GEMINI_RETRY_DELAYS_SECS[round_index]
            print(f'\033[93m[AI] All {len(model_list)} models failed. Waiting '
                  f'{delay // 60} minute(s) before retrying the full list '
                  f'(round {round_index + 2}/{total_rounds})...\033[0m')
            _sleep_with_stop_event(delay, stop_event)
    if last_exc is None:
        last_exc = RuntimeError('Every AI model is out of daily quota or unavailable.')
    if post_event and _is_retryable_gemini_error(last_exc):
        post_event('CORE_AI_RETRY_EXHAUSTED', message=f'All models failed. Last error: {last_exc}')
    if not give_up_for_quota:
        print(f'\033[91m[AI] All {len(model_list)} models failed across '
              f'{total_rounds} round(s). Giving up.\033[0m')
    raise last_exc


# Models known to be out of daily quota (or 404 unavailable) during THIS day.
# Once a model reports a daily-quota error it is useless for the rest of the
# day (the free-tier quota is per model per day), so subsequent requests skip
# it outright. The set automatically resets when the calendar date rolls over,
# and callers can also call clear_exhausted_models() (e.g. when switching keys).
_EXHAUSTED_MODELS = set()
_EXHAUSTED_MODELS_DATE = time.strftime('%Y-%m-%d')
_EXHAUSTED_MODELS_LOCK = threading.Lock()


def _reset_exhausted_if_new_day():
    global _EXHAUSTED_MODELS_DATE
    today = time.strftime('%Y-%m-%d')
    if today != _EXHAUSTED_MODELS_DATE:
        _EXHAUSTED_MODELS.clear()
        _EXHAUSTED_MODELS_DATE = today


def clear_exhausted_models():
    """Clear the cached set of daily-quota-exhausted models."""
    with _EXHAUSTED_MODELS_LOCK:
        _EXHAUSTED_MODELS.clear()


def _is_exhausted(model):
    with _EXHAUSTED_MODELS_LOCK:
        _reset_exhausted_if_new_day()
        return model in _EXHAUSTED_MODELS


def _mark_exhausted(model):
    with _EXHAUSTED_MODELS_LOCK:
        _reset_exhausted_if_new_day()
        _EXHAUSTED_MODELS.add(model)


def _is_model_not_found_error(exc) -> bool:
    """True when the error indicates this specific model does not exist (404)."""
    if isinstance(exc, DeepSeekAPIError):
        return exc.status_code == 404
    msg = str(exc)
    return 'NOT_FOUND' in msg or '404' in msg


def _is_retryable_gemini_error(exc) -> bool:
    if isinstance(exc, AITruncatedError):
        return False
    if isinstance(exc, DeepSeekAPIError):
        return exc.status_code not in _DEEPSEEK_NON_RETRYABLE_STATUS
    msg = str(exc)
    return not any(marker in msg for marker in _NON_RETRYABLE_ERROR_MARKERS)


def _sleep_with_stop_event(seconds, stop_event=None):
    """Sleep in small increments so a stop_event can interrupt promptly
    instead of blocking for the full backoff duration."""
    elapsed = 0.0
    step = 1.0
    while elapsed < seconds:
        if stop_event and stop_event.is_set():
            return
        time.sleep(min(step, seconds - elapsed))
        elapsed += step


def _call_gemini_with_retry(func, *args, stop_event=None, post_event=None, **kwargs):
    """
    Call func(*args, **kwargs), retrying on failure with an increasing
    backoff of 1, 2, 3, then 4 minutes (4 retries / 5 attempts total).
    Permanent-looking errors (invalid model, bad key, permission denied)
    are not retried, and neither is a daily-quota error: its reset is hours
    away, so the backoff schedule cannot outlast it. If stop_event fires
    during a backoff wait, the last exception is raised immediately.

    Returns func's return value on success, or raises the last exception
    once attempts are exhausted. If post_event is provided, it is called
    with event name 'CORE_AI_RETRY_EXHAUSTED' and the error message when
    all retries are exhausted due to transient errors.
    """
    last_exc = None
    total_attempts = len(_GEMINI_RETRY_DELAYS_SECS) + 1
    for attempt in range(total_attempts):
        if stop_event and stop_event.is_set():
            if last_exc:
                raise last_exc
            raise RuntimeError('Stopped by user.')
        if attempt > 0:
            print(f'\033[96m[AI] Retry attempt {attempt}/{total_attempts - 1}\033[0m')
        try:
            return _call_gemini_with_timeout(func, *args, stop_event=stop_event, **kwargs)
        except AITruncatedError:
            raise
        except Exception as e:
            last_exc = e
            if _is_daily_quota_error(e):
                print('\033[91m[AI] Daily quota exhausted; not retrying.\033[0m')
                break
            more_attempts_left = attempt < len(_GEMINI_RETRY_DELAYS_SECS)
            if more_attempts_left and _is_retryable_gemini_error(e):
                delay = _GEMINI_RETRY_DELAYS_SECS[attempt]
                print(f'\033[93m[AI] Call failed ({e}). Retrying in {delay // 60} '
                      f'minute(s)... (attempt {attempt + 2}/{total_attempts})\033[0m')
                _sleep_with_stop_event(delay, stop_event)
            else:
                if not more_attempts_left:
                    print(f'\033[91m[AI] All retry attempts exhausted ({total_attempts} total)\033[0m')
                break
    if post_event and last_exc and _is_retryable_gemini_error(last_exc):
        post_event('CORE_AI_RETRY_EXHAUSTED', message=str(last_exc))
    raise last_exc


# ---------------------------------------------------------------------------
# Phonetic ruleset selection
# ---------------------------------------------------------------------------


def _phonetic_rules_for(tts_engine, chatterbox_model=None):
    """Pick the rewrite ruleset for the engine that will actually speak the text.

    Kokoro gets the phonetic rules alone (it has no tag vocabulary). Chatterbox
    gets the plain-English respelling rules, plus the expressive-tag ruleset
    only for the Turbo model — the 19 tags are trained into Turbo's tokenizer
    and Multilingual V3 would read them as literal words.
    """
    if tts_engine != 'chatterbox':
        return _PHONETIC_RULES
    rules = _CHATTERBOX_PHONETIC_RULES
    if chatterbox_model == 'turbo':
        rules = rules + '\n\n' + _CHATTERBOX_TAG_RULES
    return rules


# ---------------------------------------------------------------------------
# Phonetic rewrite pipeline
# ---------------------------------------------------------------------------


def check_phonetic_transcription_ai(text, api_key, model='gemini-flash',
                                    stop_event=None, tts_engine='kokoro',
                                    chatterbox_model=None, use_model_fallback=True):
    """
    Use an AI model (Gemini or DeepSeek, selected by `model`) to analyze text
    for potential TTS pronunciation issues and provide phonetic guidance.

    Returns a string with the AI's explanation/suggestions, followed by the
    actual rewritten text — produced by the same correct_phonetics_ai() /
    _ai_rewrite_single_chunk() path used during real synthesis — so what's
    shown here is exactly what would be sent to the TTS engine, not just a
    description of the changes.

    The analysis prompt below shares _PHONETIC_RULES with
    _ai_rewrite_single_chunk so the explanation and the actual rewrite can
    never disagree about what counts as an issue worth fixing.

    If `use_model_fallback` is True (default), tries the provider's model list
    in order until one succeeds. If False, uses the specified `model` only.
    """
    if not text.strip():
        return "Error: text is empty."

    api_key = _sanitize_api_key(api_key)
    problem = _api_key_problem(api_key, model)
    if problem:
        return f"Error: {problem} Please paste it in the AI Phonetic Check section."

    rules = _phonetic_rules_for(tts_engine, chatterbox_model)
    engine_name = 'Chatterbox' if tts_engine == 'chatterbox' else 'Kokoro'

    def _do_call(m):
        return _ai_generate_content(
            api_key,
            m,
            (
                f"You are a phonetic transcription expert for a {engine_name} text-to-speech system. "
                "Analyze the following text from an audiobook and identify words or phrases "
                "that might be mispronounced by the TTS engine, using EXACTLY the same rules "
                "that will be used to actually rewrite this text (listed below), so your analysis "
                "matches what the rewrite step will do.\n\n"
                f"{rules}\n\n"
                "For each issue found, provide:\n"
                "1. The problematic word/phrase\n"
                "2. Why it might be mispronounced\n"
                "3. The suggested rewrite that will actually be applied\n"
                "4. A short explanation of the change\n\n"
                "Remember: foreign proper nouns are a MANDATORY category — do not skip any of "
                "them in your analysis, even if you're only approximating the pronunciation.\n\n"
                "If the text looks clean with no obvious issues, say so and provide a brief confirmation.\n\n"
                f"Text to analyze:\n\"\"\"\n{text}\n\"\"\""
            ),
        )

    try:
        if use_model_fallback:
            response = _try_gemini_models(
                _do_call, stop_event=stop_event, models=_ai_models_for(model))
        else:
            response = _call_gemini_with_retry(lambda: _do_call(model), stop_event=stop_event)
        analysis = response.text.strip()
    except Exception as e:
        msg = str(e)
        if '404' in msg and 'NOT_FOUND' in msg:
            if _is_deepseek_model(model):
                suggestions = 'deepseek-flash or deepseek-v4-pro'
            else:
                suggestions = 'gemini-flash (the GUI tries every flash/flash-lite model)'
            return (f"Error: the model '{model}' is not available for your API key/account. "
                    f"Please pick a current model in the GUI (e.g. {suggestions}) and try again."
                    f"\n\nDetails: {msg}")
        return f"Error during AI analysis: {msg}"

    # Produce the actual TTS-bound text using the exact same rewrite path
    # (including chunking for long text) that main() uses before synthesis,
    # so the preview matches reality rather than just describing changes.
    rewritten_text = correct_phonetics_ai(text, api_key, model=model,
                                          stop_event=stop_event, tts_engine=tts_engine,
                                          chatterbox_model=chatterbox_model,
                                          use_model_fallback=use_model_fallback)

    return (
        f"{analysis}\n\n"
        f"{'=' * 60}\n"
        f"REWRITTEN TEXT (this is what will be sent to the TTS engine)\n"
        f"{'=' * 60}\n\n"
        f"{rewritten_text}"
    )


def _ai_split_hard(segment, max_chars):
    """Last resort for a segment with no usable punctuation: break at word
    boundaries, hard-slicing a single monstrously long token if needed."""
    out, current = [], ''
    for word in segment.split():
        candidate = f'{current} {word}'.strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            out.append(current)
        while len(word) > max_chars:
            out.append(word[:max_chars])
            word = word[max_chars:]
        current = word
    if current:
        out.append(current)
    return out


def _ai_split_overlong(segment, max_chars, _level=0):
    """Break one block that exceeds max_chars at the coarsest real boundary
    available, preferring the end of a nearby paragraph: newline -> sentence
    (.?!) -> clause (,;:) -> word -> hard split. `_level` is the next boundary
    class to try; recursion into an over-long piece resumes one class finer so
    a boundary is never reused on the same text."""
    if len(segment) <= max_chars:
        return [segment]

    levels = (
        ('\n', _AI_PARAGRAPH_BREAK_RE),
        (' ', _AI_SENTENCE_BREAK_RE),
        (' ', _AI_CLAUSE_BREAK_RE),
    )
    for level in range(_level, len(levels)):
        sep, regex = levels[level]
        units = [u.strip() for u in regex.split(segment) if u.strip()]
        if len(units) <= 1:
            continue
        chunks, current = [], ''
        for unit in units:
            if len(unit) > max_chars:
                if current:
                    chunks.append(current)
                    current = ''
                chunks.extend(_ai_split_overlong(unit, max_chars, level + 1))
                continue
            candidate = f'{current}{sep}{unit}' if current else unit
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = unit
        if current:
            chunks.append(current)
        return chunks
    return _ai_split_hard(segment, max_chars)


def _ai_split_paragraphs(text, max_chars):
    """Split text into chunks of <= max_chars, joining whole paragraphs back
    together greedily. A paragraph that is itself over the limit is broken at
    the coarsest real boundary (see _ai_split_overlong) instead of being
    sliced at an arbitrary character offset."""
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p for p in text.split('\n\n') if p]
    chunks, current = [], ''
    for para in paragraphs:
        pieces = [para] if len(para) <= max_chars else _ai_split_overlong(para, max_chars)
        for piece in pieces:
            if not current:
                current = piece
                continue
            if len(current) + 2 + len(piece) <= max_chars:
                current = current + '\n\n' + piece
            else:
                chunks.append(current)
                current = piece
    if current:
        chunks.append(current)
    return chunks


def _ai_take_prefix(text, budget):
    """Split `text` into (prefix, rest) with `len(prefix) <= budget`, cutting
    at the coarsest real boundary that fits: paragraph -> sentence (.?!) ->
    clause (,;:) -> word, then a hard cut as a last resort. Both halves are
    stripped, so joining them back with a blank line restores the structure."""
    if budget <= 0:
        return '', text
    if len(text) <= budget:
        return text, ''

    window = text[:budget]
    for regex in (_AI_PARAGRAPH_BREAK_RE, _AI_SENTENCE_BREAK_RE, _AI_CLAUSE_BREAK_RE):
        matches = list(regex.finditer(window))
        if not matches:
            continue
        cut = matches[-1].end()
        prefix, rest = text[:cut].strip(), text[cut:].strip()
        if prefix:
            return prefix, rest

    cut = window.rfind(' ')
    if cut > 0:
        return text[:cut].strip(), text[cut + 1:].strip()
    return text[:budget].strip(), text[budget:].strip()


def _ai_pack_units(chapters, max_chars, min_chars):
    """Pack (chapter_index, text) pairs into AI request units of <= max_chars.

    Whole chapters are joined greedily until the next one would overflow. When
    a unit would close below min_chars, the leading part of the next chapter is
    pulled in (splitting that chapter at the coarsest boundary that fits) so
    small chapters ride along with their neighbour instead of becoming their
    own tiny request. Over-long chapters are pre-split into <= max_chars
    fragments, which participate in the same packing.

    Returns a list of units, each a list of (chapter_index, piece_text).
    """
    fragments = []
    for chapter_index, text in chapters:
        if len(text) <= max_chars:
            fragments.append((chapter_index, text))
        else:
            for piece in _ai_split_paragraphs(text, max_chars):
                fragments.append((chapter_index, piece))

    units = []
    current = []
    current_len = 0
    index = 0
    while index < len(fragments):
        chapter_index, text = fragments[index]
        sep_len = len(_AI_PART_JOIN) if current else 0
        if current and current_len + sep_len + len(text) > max_chars:
            budget = max_chars - current_len - sep_len
            if current_len < min_chars and budget >= _AI_MIN_PREFIX_CHARS:
                prefix, rest = _ai_take_prefix(text, budget)
                if prefix:
                    current.append((chapter_index, prefix))
                    units.append(current)
                    current, current_len = [], 0
                    fragments[index] = (chapter_index, rest)
                    if not rest:
                        index += 1
                    continue
                units.append(current)
                current, current_len = [], 0
                continue
            units.append(current)
            current, current_len = [], 0
            continue
        current.append((chapter_index, text))
        current_len += sep_len + len(text)
        index += 1
    if current:
        units.append(current)
    return units


def correct_phonetics_ai(text, api_key, model='gemini-flash',
                         stop_event=None, post_event=None,
                         chapter_index=None, chapter_total=None, tts_engine='kokoro',
                         chatterbox_model=None, use_model_fallback=True):
    """
    Use an AI model (Gemini or DeepSeek, selected by `model`) to silently
    rewrite text for TTS-friendly pronunciation.

    For long inputs the text is split into chunks of at most
    ~_AI_REWRITE_MAX_TOKENS tokens (≈ 36K chars) and each chunk is rewritten
    in its own request. The chunks are joined with blank lines to mirror the
    paragraph structure of the input.

    `tts_engine` selects which phonetic ruleset to apply: Kokoro accepts inline
    IPA overrides, while Chatterbox must be fed plain-English respellings only.

    If `use_model_fallback` is True (default), tries the provider's model list
    in order until one succeeds. If False, uses the specified `model` only.

    Returns the corrected text string suitable for direct use as TTS input.
    If AI cannot be reached or returns invalid output, the original text is
    returned unchanged so the caller can still proceed with TTS.
    """
    if not text.strip():
        return text

    api_key = _sanitize_api_key(api_key)
    if _api_key_problem(api_key, model):
        return text

    chunks = _ai_split_paragraphs(text, _AI_REWRITE_MAX_CHARS)
    if len(chunks) == 1:
        return _ai_rewrite_single_chunk(chunks[0], api_key, model, stop_event=stop_event,
                                        post_event=post_event, tts_engine=tts_engine,
                                        chatterbox_model=chatterbox_model, use_model_fallback=use_model_fallback)

    rewritten = []
    for idx, chunk in enumerate(chunks, start=1):
        if stop_event and stop_event.is_set():
            return text
        if post_event:
            post_event('CORE_AI_REWRITE', chapter_index=chapter_index,
                       chapter_total=chapter_total,
                       chunk_index=idx, chunk_total=len(chunks))
        out = _ai_rewrite_single_chunk(chunk, api_key, model, stop_event=stop_event,
                                       post_event=post_event, tts_engine=tts_engine,
                                       chatterbox_model=chatterbox_model, use_model_fallback=use_model_fallback)
        if out == chunk:
            rewritten.append(chunk)
        else:
            rewritten.append(out)
    return '\n\n'.join(rewritten)


def _ai_rewrite_combined_unit(unit, api_key, model, stop_event=None, post_event=None,
                              tts_engine='kokoro', chatterbox_model=None, use_model_fallback=True):
    """Rewrite several chapters in one AI request, joined by
    _AI_PART_MARKER, and return a list of rewritten pieces matching `unit`.

    Falls back to one request per piece if the combined response hits the
    output token limit or does not preserve the separators (or returns a piece
    count that does not match), so a stray marker or truncation can never
    merge or drop a chapter's text.
    """
    combined = _AI_PART_JOIN.join(text for _, text in unit)
    try:
        rewritten = _ai_rewrite_single_chunk(
            combined, api_key, model, stop_event=stop_event, post_event=post_event,
            tts_engine=tts_engine, chatterbox_model=chatterbox_model,
            part_separator=_AI_PART_MARKER, part_count=len(unit),
            use_model_fallback=use_model_fallback, _raise_on_truncation=True)
    except AITruncatedError as exc:
        print(f'\033[93m[AI] Combined chapter request truncated ({exc}); '
              'rewriting each chapter separately.\033[0m')
        rewritten = None

    if rewritten is not None:
        parts = [part.strip() for part in rewritten.split(_AI_PART_MARKER)]
        if len(parts) == len(unit) and all(parts):
            return parts
        print('\033[93mAI rewrite did not preserve chapter separators; '
              'rewriting each chapter separately.\033[0m')

    results = []
    for _, text in unit:
        if stop_event and stop_event.is_set():
            results.append(text)
            continue
        results.append(
            _ai_rewrite_single_chunk(
                text, api_key, model, stop_event=stop_event,
                post_event=post_event, tts_engine=tts_engine,
                chatterbox_model=chatterbox_model, use_model_fallback=use_model_fallback))
    return results


def _rewrite_packed_unit(unit, api_key, model, stop_event=None, post_event=None,
                         tts_engine='kokoro', chatterbox_model=None, use_model_fallback=True):
    """Rewrite exactly one packed AI unit and return the rewritten piece texts
    in the same order as `unit`. A single-piece unit is a plain request; a
    multi-piece unit is joined with the part marker and split back."""
    if len(unit) == 1:
        return [_ai_rewrite_single_chunk(
            unit[0][1], api_key, model, stop_event=stop_event, post_event=post_event,
            tts_engine=tts_engine, chatterbox_model=chatterbox_model, use_model_fallback=use_model_fallback)]
    return _ai_rewrite_combined_unit(
        unit, api_key, model, stop_event=stop_event, post_event=post_event,
        tts_engine=tts_engine, chatterbox_model=chatterbox_model, use_model_fallback=use_model_fallback)


def _iter_correct_phonetics_ai_pieces(chapters, api_key, model='gemini-flash',
                                      stop_event=None, post_event=None, tts_engine='kokoro',
                                      chatterbox_model=None, chapter_total=None, use_model_fallback=True):
    """Rewrite a run of chapters for TTS and yield every piece as it returns.

    Same packing and per-request rewriting as
    iter_correct_phonetics_ai_chapters, but WITHOUT its all-or-nothing chapter
    gate: each rewritten piece is handed to the caller the moment its request
    comes back, tagged with `is_last_piece` (True on the final piece of a
    chapter). That lets the synthesis loop start speaking a long chapter after
    its first fragment instead of waiting for the whole chapter to be
    rewritten — a 300K+ char chapter is split into a dozen units, so the gate
    used to leave the TTS loop silent for a dozen back-to-back AI requests.

    Yields (chapter_index, rewritten_piece, is_last_piece). A chapter that fits
    in one piece yields exactly one tuple with is_last_piece=True.
    """
    if not chapters:
        return

    api_key = _sanitize_api_key(api_key)
    if _api_key_problem(api_key, model):
        return

    units = _ai_pack_units(chapters, _AI_REWRITE_MAX_CHARS, _AI_MIN_AGGREGATE_CHARS)

    # How many pieces each chapter is split into across the units, so the last
    # one can be flagged for the caller.
    pieces_total = {}
    for unit in units:
        for chapter_index, _text in unit:
            pieces_total[chapter_index] = pieces_total.get(chapter_index, 0) + 1

    pieces_seen = {}
    for index, unit in enumerate(units, start=1):
        if stop_event and stop_event.is_set():
            return
        if post_event:
            post_event('CORE_AI_REWRITE', chapter_index=unit[0][0],
                       chapter_total=chapter_total,
                       chunk_index=index, chunk_total=len(units))
        rewritten = _rewrite_packed_unit(
            unit, api_key, model, stop_event=stop_event, post_event=post_event,
            tts_engine=tts_engine, chatterbox_model=chatterbox_model, use_model_fallback=use_model_fallback)
        for (chapter_index, _text), out in zip(unit, rewritten):
            seen = pieces_seen.get(chapter_index, 0) + 1
            pieces_seen[chapter_index] = seen
            yield chapter_index, out, seen >= pieces_total[chapter_index]


def iter_correct_phonetics_ai_chapters(chapters, api_key, model='gemini-flash',
                                       stop_event=None, post_event=None, tts_engine='kokoro',
                                       chatterbox_model=None, chapter_total=None, use_model_fallback=True):
    """Rewrite a run of chapters for TTS, one packed AI request at a time.

    `chapters` is a list of (chapter_index, text). Chapters below
    ~1K tokens are merged with the leading part of the next chapter, and
    every request is kept at or below ~9K tokens (whole chapters are packed
    first, splitting a chapter at a real boundary only to top up a request
    that would otherwise close too small).

    Yields (chapter_index, rewritten_text) as soon as every piece of that
    chapter has been rewritten, in chapter order. Because this is a generator,
    the caller drives it lazily: TTS can run on each chapter before the next
    AI request is issued, spreading the API calls out in time (AI -> TTS ->
    AI -> TTS) instead of firing every request up front.

    If `use_model_fallback` is True (default), tries the provider's model list
    in order until one succeeds. If False, uses the specified `model` only.
    """
    pieces_by_chapter = {}
    for chapter_index, out, is_last in _iter_correct_phonetics_ai_pieces(
            chapters, api_key, model=model, stop_event=stop_event, post_event=post_event,
            tts_engine=tts_engine, chatterbox_model=chatterbox_model,
            chapter_total=chapter_total, use_model_fallback=use_model_fallback):
        pieces = pieces_by_chapter.setdefault(chapter_index, [])
        pieces.append(out)
        if is_last:
            yield chapter_index, '\n\n'.join(piece for piece in pieces if piece)


def correct_phonetics_ai_chapters(chapters, api_key, model='gemini-flash',
                                  stop_event=None, post_event=None, tts_engine='kokoro',
                                  chatterbox_model=None, chapter_total=None, use_model_fallback=True):
    """Rewrite a run of chapters for TTS, packing them into AI requests.

    Eager variant of iter_correct_phonetics_ai_chapters: consumes the whole
    series up front and returns a dict mapping chapter_index -> rewritten text.
    Chapters are joined back with blank lines, mirroring correct_phonetics_ai's
    multi-chunk output.

    If `use_model_fallback` is True (default), tries the provider's model list
    in order until one succeeds. If False, uses the specified `model` only.
    """
    return dict(iter_correct_phonetics_ai_chapters(
        chapters, api_key, model=model, stop_event=stop_event, post_event=post_event,
        tts_engine=tts_engine, chatterbox_model=chatterbox_model,
        chapter_total=chapter_total, use_model_fallback=use_model_fallback))


def _ai_rewrite_single_chunk(text, api_key, model='gemini-flash', stop_event=None, post_event=None,
                             tts_engine='kokoro', chatterbox_model=None,
                             part_separator=None, part_count=0, use_model_fallback=True,
                             _raise_on_truncation=False, _split_depth=0):
    """Single-chunk AI call used by correct_phonetics_ai. Falls back to
    the original text on any failure or invalid output (after retries).

    Uses a two-section output format (NAMES_FOUND then REWRITTEN_TEXT) to
    force the model to explicitly enumerate foreign/unusual proper nouns
    before it writes the rewrite. Shares the engine-specific ruleset with
    check_phonetic_transcription_ai so both prompts apply identical rules.

    When `part_separator` is set, `text` is several chapters joined by that
    exact marker; the model is told to preserve every marker so the caller can
    split the rewrite back into chapters.

    If `use_model_fallback` is True (default), tries the provider's model list
    in order until one succeeds. If False, uses the specified `model` only.
    """
    engine_name = 'Chatterbox' if tts_engine == 'chatterbox' else 'Kokoro'
    rules = _phonetic_rules_for(tts_engine, chatterbox_model)

    separator_instruction = ''
    if part_separator and part_count > 1:
        separator_instruction = (
            f"The text is made of {part_count} chapters joined by the exact separator "
            f"`{part_separator}`. Rewrite the whole text as one, but keep every separator "
            "EXACTLY as written, in place, on its own — never translate, edit, remove, "
            "duplicate or reorder a separator. The separators are the only reason the "
            "rewritten chapters can be split back apart.\n\n"
        )

    def _do_call(m):
        return _ai_generate_content(
            api_key,
            m,
            (
                f"You are a phonetic preprocessing step for the {engine_name} TTS engine. "
                "You will do this in two steps, and your response MUST contain both "
                "sections below, in order, with the exact headers shown.\n\n"
                "STEP 1 — Find every proper noun in the text that does not use standard "
                "English spelling or pronunciation: place names, personal names, military "
                "unit/formation names, or any other proper noun with accented letters "
                "(é, è, ç, œ, ü, etc.), unusual consonant clusters, silent letters, or "
                "foreign-language endings. List each one exactly as it appears in the text, "
                "one per line. If there are none, write 'None found.'\n\n"
                "STEP 2 — Rewrite the full text so the TTS engine reads it correctly. Keep "
                "the meaning, punctuation, and sentence structure exactly the same, changing "
                "only what the rules below require. Apply these rules:\n\n"
                f"{rules}\n\n"
                "Every proper noun you listed in Step 1 MUST be changed in some way in the "
                "Step 2 rewrite.\n\n"
                f"{separator_instruction}"
                "FORMAT YOUR RESPONSE EXACTLY LIKE THIS (including the headers, nothing before or after):\n"
                "===NAMES_FOUND===\n"
                "<one name per line, or 'None found.'>\n"
                "===REWRITTEN_TEXT===\n"
                "<the full rewritten text, nothing else — no commentary, no quotes, no labels>\n\n"
                f"Text:\n\"\"\"\n{text}\n\"\"\""
            ),
        )

    try:
        if use_model_fallback:
            response = _try_gemini_models(
                _do_call, stop_event=stop_event, post_event=post_event,
                models=_ai_models_for(model))
        else:
            response = _call_gemini_with_retry(lambda: _do_call(model), stop_event=stop_event, post_event=post_event)
    except AITruncatedError as e:
        if _raise_on_truncation:
            raise
        if (_split_depth < _AI_TRUNCATION_MAX_SPLITS
                and len(text) >= _AI_TRUNCATION_MIN_SPLIT_CHARS):
            prefix, rest = _ai_take_prefix(text, len(text) // 2)
            if prefix and rest and len(prefix) < len(text) and len(rest) < len(text):
                print(f'\033[93m[AI] Response truncated ({e}); splitting '
                      f'{len(text):,}-char chunk into {len(prefix):,} + {len(rest):,} '
                      f'chars and retrying...\033[0m')
                prefix_out = _ai_rewrite_single_chunk(
                    prefix, api_key, model, stop_event=stop_event, post_event=post_event,
                    tts_engine=tts_engine, chatterbox_model=chatterbox_model,
                    use_model_fallback=use_model_fallback, _split_depth=_split_depth + 1)
                if stop_event and stop_event.is_set():
                    return text
                rest_out = _ai_rewrite_single_chunk(
                    rest, api_key, model, stop_event=stop_event, post_event=post_event,
                    tts_engine=tts_engine, chatterbox_model=chatterbox_model,
                    use_model_fallback=use_model_fallback, _split_depth=_split_depth + 1)
                return f'{prefix_out}\n\n{rest_out}'
        print(f'\033[91mAI rewrite truncated and cannot be split further, '
              f'keeping original text for this chunk: {e}\033[0m')
        return text
    except Exception as e:
        print(f'\033[91mAI rewrite failed, keeping original text for this chunk: {e}\033[0m')
        return text

    raw = (response.text or '').strip()
    if not raw or raw.startswith('Error'):
        return text

    corrected = _extract_rewritten_section(raw)
    if corrected is None:
        print('\033[93mAI response missing REWRITTEN_TEXT header; using raw response as-is.\033[0m')
        corrected = raw

    if not corrected or len(corrected) > len(text) * 2:
        return text
    if len(text) >= 200 and len(corrected) < len(text) * 0.5:
        print(f'\033[93mAI rewrite shrank text drastically '
              f'({len(text)} -> {len(corrected)} chars); keeping original text.\033[0m')
        return text
    return corrected


def _extract_rewritten_section(raw: str):
    """Pull the REWRITTEN_TEXT section out of the two-section AI response.
    Returns None if the expected header isn't present, so the caller can
    fall back gracefully instead of silently shipping the names list (or
    other junk) to the TTS engine."""
    marker = '===REWRITTEN_TEXT==='
    idx = raw.find(marker)
    if idx == -1:
        return None

    names_section = raw[:idx].replace('===NAMES_FOUND===', '').strip()
    if names_section and names_section.lower() != 'none found.':
        found = [line.strip() for line in names_section.splitlines() if line.strip()]
        print(f'AI flagged {len(found)} foreign/unusual proper noun(s): {", ".join(found)}')

    return raw[idx + len(marker):].strip()
