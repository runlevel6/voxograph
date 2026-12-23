#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chatterbox audio generation bridge (Multilingual V3 and Turbo).

Reads a JSON request from stdin, generates a WAV, and writes JSON result
to stdout. Designed to be invoked from another Python venv via subprocess.

Two modes:

  * one-shot (default): read one JSON object from stdin, write one JSON
    result to stdout, exit. This is what the preview button uses.

  * --serve: read newline-delimited JSON requests from stdin forever and
    write one newline-delimited JSON result per request to stdout. The
    model stays loaded in-process, so full-book synthesis pays the model
    load cost exactly once. Used by voxograph core.main().
"""
import sys

# Third-party libraries (notably perth) print to stdout while loading the model.
# Keep the real stdout pristine so the parent process receives only our JSON
# result, and route everything else to stderr.
_REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr

import ctypes
import gc
import json
import os
import traceback
import numpy as np
import torch
import soundfile as sf
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

# Pin torch's intra-op thread count once, before any model is loaded.
# Chatterbox does not benefit from torch's default (all cores) and
# oversubscribes the CPU; 4 threads keeps generation steady.
torch.set_num_threads(4)


MODEL = None
# Which Chatterbox family member is currently loaded: 'multilingual' or 'turbo'.
MODEL_KIND = None
# Cache key for prepared voice conditionals so --serve does not reload,
# resample, and re-embed the exact same reference WAV on every chunk.
_CONDS_KEY = None

# Run periodic host/CUDA memory cleanup in --serve mode to prevent glibc arena
# fragmentation and unused allocator cache growth across multi-hour books.
_MEM_TRIM_INTERVAL = 25
_LIBC = None

# Supported Chatterbox models. Both clone a voice from a reference WAV; they
# differ in speed/size (Turbo is ~350M, English-only) and in the controls they
# honor (Turbo has no CFG/exaggeration; it adds native paralinguistic tags like
# [laugh] and [cough]).
CHATTERBOX_MODELS = ('multilingual', 'turbo')


def _trim_memory():
    """Release unreferenced Python objects, fragmented glibc arenas, and unused CUDA cache."""
    global _LIBC
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL("libc.so.6")
        _LIBC.malloc_trim(0)
    except Exception:
        pass


def _conditionals_key(device, model_kind, audio_prompt_path, exaggeration):
    """Build a cache key for prepared speaker conditionals."""
    if not audio_prompt_path:
        return None
    try:
        st = os.stat(audio_prompt_path)
        file_sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        file_sig = None
    return (device, model_kind, audio_prompt_path, file_sig, exaggeration)


def _to_numpy(wav):
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().numpy()
    elif hasattr(wav, "cpu"):
        wav = wav.cpu().numpy()
    return np.asarray(wav).flatten().astype(np.float32)


def _harden_watermarker(model):
    """Prevent PerthNet's CPU Conv1d watermarker from leaking host RAM.

    ChatterboxTurboTTS.generate() omits torch.inference_mode(), so PerthNet's
    encoder runs with autograd enabled and leaks ~20+ MB of CPU RAM per chunk
    (~50 GB over a full book). Even with inference_mode(), oneDNN caches a
    Conv1d primitive per unique chunk spectrogram length; disabling mkldnn
    specifically around apply_watermark keeps RSS flat across thousands of
    variable-length chunks without affecting GPU or CPU TTS kernels.
    """
    wm = getattr(model, "watermarker", None)
    if wm is None or getattr(wm, "_voxograph_hardened", False):
        return
    perth_net = getattr(wm, "perth_net", None)
    if perth_net is not None and hasattr(perth_net, "eval"):
        perth_net.eval()
    orig_apply = getattr(wm, "apply_watermark", None)
    if callable(orig_apply):
        def _safe_apply_watermark(*args, **kwargs):
            with torch.inference_mode(), torch.backends.mkldnn.flags(enabled=False):
                return orig_apply(*args, **kwargs)
        wm.apply_watermark = _safe_apply_watermark
    wm._voxograph_hardened = True


def _get_model(device, t3_model, model_kind):
    global MODEL, MODEL_KIND, _CONDS_KEY
    if MODEL is None or MODEL_KIND != model_kind:
        if model_kind == 'turbo':
            from chatterbox.tts_turbo import ChatterboxTurboTTS
            MODEL = ChatterboxTurboTTS.from_pretrained(device=device)
        else:
            MODEL = ChatterboxMultilingualTTS.from_pretrained(
                device=device, t3_model=t3_model
            )
        _harden_watermarker(MODEL)
        MODEL_KIND = model_kind
        _CONDS_KEY = None
    return MODEL


def _generate_request(data):
    """Generate one WAV from a parsed request dict and return the result dict."""
    text = data.get("text", "")
    if not text.strip():
        raise ValueError("Missing or empty 'text'")

    output_path = data.get("output_path", "")
    if not output_path:
        raise ValueError("Missing 'output_path'")

    device = data.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    language_id = data.get("language_id", "en")
    audio_prompt_path = data.get("audio_prompt_path")
    t3_model = data.get("t3_model", "t3_mtl23ls_v3.safetensors")
    model_kind = str(data.get("model", "multilingual")).lower()
    if model_kind not in CHATTERBOX_MODELS:
        model_kind = "multilingual"
    # Chatterbox has no speed control; these two shape delivery instead.
    # exaggeration: expressiveness/drama (higher also speeds pacing up).
    # cfg_weight: adherence to the reference clip's style/pacing (0.3 slows
    # and clarifies a fast reference; 0 avoids accent bleeding cross-lingually).
    # Both are ignored by Turbo, which warns when either is non-zero, so keep
    # them at 0.0 for Turbo.
    exaggeration = float(data.get("exaggeration", 0.5))
    cfg_weight = float(data.get("cfg_weight", 0.5))
    if model_kind == "turbo":
        exaggeration = 0.0
        cfg_weight = 0.0

    # Turbo exposes sampling knobs that Multilingual does not; defaults mirror
    # ChatterboxTurboTTS.generate() so an absent key changes nothing.
    temperature = max(0.0, float(data.get("turbo_temperature", 0.8)))
    top_p = min(1.0, max(0.0, float(data.get("turbo_top_p", 0.95))))
    top_k = max(0, int(data.get("turbo_top_k", 1000)))
    repetition_penalty = max(0.0, float(data.get("turbo_repetition_penalty", 1.2)))

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    global _CONDS_KEY
    model = _get_model(device, t3_model, model_kind)

    if model_kind == "turbo":
        # Turbo has no language_id parameter; it is English-only.
        kwargs = {
            "exaggeration": exaggeration,
            "cfg_weight": cfg_weight,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
        }
    else:
        kwargs = {
            "language_id": language_id,
            "exaggeration": exaggeration,
            "cfg_weight": cfg_weight,
        }

    # Only pass audio_prompt_path when the reference clip (or exaggeration) has
    # changed; otherwise reuse model.conds instead of re-loading, resampling,
    # and re-embedding the same WAV on every chunk.
    conds_key = _conditionals_key(device, model_kind, audio_prompt_path, exaggeration)
    recomputing_conds = bool(
        audio_prompt_path
        and (conds_key != _CONDS_KEY or getattr(model, "conds", None) is None)
    )
    if recomputing_conds:
        kwargs["audio_prompt_path"] = audio_prompt_path

    # Capture Turbo's emitted speech-token count by temporarily wrapping
    # t3.inference_turbo (restored in finally so --serve never stacks wrappers).
    # Run the entire generate() call inside torch.inference_mode(): upstream
    # ChatterboxTurboTTS.generate() omits it, causing prepare_conditionals() and
    # PerthNet watermarking to build autograd graphs and leak ~20+ MB/chunk.
    speech_token_count = None
    with torch.inference_mode():
        if model_kind == "turbo":
            original_inference = model.t3.inference_turbo

            def _wrapped_inference(t3_cond, text_tokens, **inf_kwargs):
                nonlocal speech_token_count
                tokens = original_inference(t3_cond, text_tokens, **inf_kwargs)
                # Filter same as model.generate does: keep tokens < 6561
                speech_token_count = int((tokens < 6561).sum().item())
                return tokens

            model.t3.inference_turbo = _wrapped_inference
            try:
                wav = model.generate(text, **kwargs)
            finally:
                model.t3.inference_turbo = original_inference
        else:
            wav = model.generate(text, **kwargs)
    if recomputing_conds and getattr(model, "conds", None) is not None:
        _CONDS_KEY = conds_key
    wav = _to_numpy(wav)

    sf.write(output_path, wav, model.sr)

    result = {
        "success": True,
        "sample_rate": int(model.sr),
        "output_path": output_path,
        "device": device,
        "model": model_kind,
        "exaggeration": exaggeration,
        "cfg_weight": cfg_weight,
        "turbo_temperature": temperature,
        "turbo_top_p": top_p,
        "turbo_top_k": top_k,
        "turbo_repetition_penalty": repetition_penalty,
    }
    if speech_token_count is not None:
        result["speech_token_count"] = speech_token_count
    return result


def _emit(result):
    _REAL_STDOUT.write(json.dumps(result) + "\n")
    _REAL_STDOUT.flush()


def run_once():
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            raise ValueError("Empty request payload")
        data = json.loads(raw)
        _emit(_generate_request(data))
    except Exception as exc:
        result = {
            "success": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        sys.stderr.write(json.dumps(result) + "\n")
        sys.stderr.flush()
        sys.exit(1)


def serve():
    """Persistent request/response loop: one JSON per line, model kept warm.

    A failed request is reported as {"success": false, ...} and the loop
    keeps going, so one bad chunk cannot take down a whole book synthesis.
    """
    completed = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            result = _generate_request(data)
        except Exception as exc:
            result = {
                "success": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        _emit(result)
        completed += 1
        if completed % _MEM_TRIM_INTERVAL == 0:
            _trim_memory()


if __name__ == "__main__":
    if "--serve" in sys.argv[1:]:
        serve()
    else:
        run_once()
