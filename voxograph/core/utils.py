"""voxograph.core.utils - Small shared helpers (clamping, fades, time formatting)."""


import math
import numpy as np
from string import Formatter

from .constants import sample_rate


def _clamp_unit_float(value, default):
    """Coerce `value` to a float in [0, 1], falling back to `default`."""
    try:
        num = float(value)
        if not math.isfinite(num):
            return float(default)
        return min(1.0, max(0.0, num))
    except (TypeError, ValueError):
        return float(default)


def _clamp_float(value, low, high, default):
    """Coerce `value` to a float within [low, high], falling back to `default`."""
    try:
        num = float(value)
        if not math.isfinite(num):
            return float(default)
        return min(float(high), max(float(low), num))
    except (TypeError, ValueError):
        return float(default)


def _clamp_int(value, low, high, default):
    """Coerce `value` to an int within [low, high], falling back to `default`."""
    try:
        num = float(value)
        if not math.isfinite(num):
            return int(default)
        return min(int(high), max(int(low), int(round(num))))
    except (TypeError, ValueError):
        return int(default)
def _apply_fade(audio, fade_ms=5.0):
    """Apply a short fade-in/out so segment boundaries never click."""
    fade_samples = min(int(sample_rate * fade_ms / 1000.0), len(audio) // 4)
    if fade_samples <= 0:
        return audio
    ramp = np.linspace(0.0, 1.0, fade_samples, dtype=audio.dtype)
    audio = audio.copy()
    audio[:fade_samples] *= ramp
    audio[-fade_samples:] *= ramp[::-1]
    return audio


def _trim_silence(audio, threshold=0.005, min_keep_seconds=0.5):
    """Drop near-silent head/tail from a generated audio segment.

    Used to remove trailing silence tokens that Chatterbox Turbo emits
    instead of the stop token. A no-op when the result would be shorter
    than `min_keep_seconds`.
    """
    if audio.size == 0:
        return audio
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if loud.size == 0:
        return audio
    start, end = int(loud[0]), int(loud[-1]) + 1
    if (end - start) < sample_rate * min_keep_seconds:
        return audio
    return audio[start:end]


def _compress_internal_silence(audio, threshold=0.005, max_silence_ms=1000,
                               target_ms=400):
    """Shorten near-silent runs longer than `max_silence_ms` to `target_ms`.

    Chatterbox Turbo can emit multi-second near-silence in the middle of a
    chunk. `_trim_silence` only removes head/tail silence, so those gaps would
    survive into the chapter WAV as dead air. Shortening them keeps the speech
    on both sides while leaving natural pauses (<= `max_silence_ms`) untouched.
    """
    if audio.size == 0:
        return audio
    max_len = int(sample_rate * max_silence_ms / 1000.0)
    keep_len = int(sample_rate * target_ms / 1000.0)
    if max_len <= keep_len:
        return audio
    silent = np.abs(audio) <= threshold
    padded = np.concatenate(([False], silent, [False]))
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    starts, ends = edges[0::2], edges[1::2]
    if starts.size == 0:
        return audio
    pieces = []
    prev = 0
    for start, end in zip(starts, ends):
        if end - start <= max_len:
            continue
        pieces.append(audio[prev:start + keep_len])
        prev = end
    if not pieces:
        return audio
    pieces.append(audio[prev:])
    return np.concatenate(pieces)


def _insert_silence_between(segments, silence_ms):
    """Join `segments` with `silence_ms` of zeros between each pair.

    A no-op when there is 0 or 1 segment, or when silence_ms <= 0.
    """
    if len(segments) <= 1 or silence_ms <= 0:
        return segments
    gap = np.zeros(int(sample_rate * silence_ms / 1000.0), dtype=np.float32)
    out = []
    for seg in segments:
        if out:
            out.append(gap)
        out.append(seg)
    return out
def strfdelta(tdelta, fmt='{D:02}d {H:02}h {M:02}m {S:02}s'):
    remainder = max(0, int(tdelta))
    f = Formatter()
    desired_fields = [field_tuple[1] for field_tuple in f.parse(fmt)]
    possible_fields = ('W', 'D', 'H', 'M', 'S')
    constants = {'W': 604800, 'D': 86400, 'H': 3600, 'M': 60, 'S': 1}
    values = {}
    for field in possible_fields:
        if field in desired_fields and field in constants:
            values[field], remainder = divmod(remainder, constants[field])
    return f.format(fmt, **values)
