"""voxograph.core.settings - Settings persistence (single source of truth, fix #9)."""


import json
from pathlib import Path

from .constants import (
    AI_PROVIDERS, CONFIG_FILE, DEFAULT_AI_PROVIDER, DEFAULT_GEMINI_MODEL,
    DEEPSEEK_DEFAULT_MODEL, DEFAULT_VOICE_SAMPLES_DIR,
    CHATTERBOX_DEFAULT_EXAGGERATION, CHATTERBOX_DEFAULT_CFG_WEIGHT,
    CHATTERBOX_DEFAULT_MODEL, CHATTERBOX_MODELS,
    CHATTERBOX_TURBO_DEFAULT_TEMPERATURE, CHATTERBOX_TURBO_DEFAULT_TOP_P,
    CHATTERBOX_TURBO_DEFAULT_TOP_K, CHATTERBOX_TURBO_DEFAULT_REPETITION_PENALTY,
    CHATTERBOX_TURBO_TEMPERATURE_RANGE, CHATTERBOX_TURBO_TOP_P_RANGE,
    CHATTERBOX_TURBO_TOP_K_RANGE, CHATTERBOX_TURBO_REPETITION_PENALTY_RANGE,
)
from .utils import _clamp_float, _clamp_int, _clamp_unit_float


def is_chatterbox_model(value):
    """True when `value` names a supported Chatterbox model; else False."""
    return value in CHATTERBOX_MODELS
def _clamp_turbo_settings(settings):
    """Normalize the Turbo sampling knobs in-place to their legal ranges."""
    settings['chatterbox_turbo_temperature'] = _clamp_float(
        settings.get('chatterbox_turbo_temperature'),
        *CHATTERBOX_TURBO_TEMPERATURE_RANGE, CHATTERBOX_TURBO_DEFAULT_TEMPERATURE)
    settings['chatterbox_turbo_top_p'] = _clamp_float(
        settings.get('chatterbox_turbo_top_p'),
        *CHATTERBOX_TURBO_TOP_P_RANGE, CHATTERBOX_TURBO_DEFAULT_TOP_P)
    settings['chatterbox_turbo_top_k'] = _clamp_int(
        settings.get('chatterbox_turbo_top_k'),
        *CHATTERBOX_TURBO_TOP_K_RANGE, CHATTERBOX_TURBO_DEFAULT_TOP_K)
    settings['chatterbox_turbo_repetition_penalty'] = _clamp_float(
        settings.get('chatterbox_turbo_repetition_penalty'),
        *CHATTERBOX_TURBO_REPETITION_PENALTY_RANGE,
        CHATTERBOX_TURBO_DEFAULT_REPETITION_PENALTY)
    return settings
def load_settings():
    """Loads settings from the JSON configuration file."""
    try:
        with open(CONFIG_FILE, 'r') as f:
            settings = json.load(f)
            if settings.get('output_folder'):
                settings['output_folder'] = str(Path(settings['output_folder']))
            else:
                settings.pop('output_folder', None)
            settings.setdefault('gemini_api_key', '')
            # The GUI only exposes the single Gemini sentinel now; an older
            # config may still hold a concrete model name (e.g.
            # 'gemini-3.1-flash-lite'). Normalize it to the sentinel so the
            # dropdown selection and the saved value stay consistent — the
            # real model is still resolved from GEMINI_MODELS at request time.
            if settings.get('gemini_model') != DEFAULT_GEMINI_MODEL:
                settings['gemini_model'] = DEFAULT_GEMINI_MODEL
            settings.setdefault('gemini_model', DEFAULT_GEMINI_MODEL)
            settings.setdefault('gemini_enabled', False)
            settings.setdefault('ai_provider', DEFAULT_AI_PROVIDER)
            settings.setdefault('deepseek_api_key', '')
            settings.setdefault('deepseek_model', DEEPSEEK_DEFAULT_MODEL)
            if settings.get('ai_provider') not in AI_PROVIDERS:
                settings['ai_provider'] = DEFAULT_AI_PROVIDER
            settings.setdefault('last_open_dir', str(Path.home()))
            settings.setdefault('tts_engine', 'kokoro')
            settings.setdefault('chatterbox_ref_audio', '')
            settings.setdefault('chatterbox_device', 'cuda')
            settings.setdefault('chatterbox_voice_source', 'preset')
            settings.setdefault('chatterbox_model', CHATTERBOX_DEFAULT_MODEL)
            settings.setdefault('chatterbox_exaggeration', CHATTERBOX_DEFAULT_EXAGGERATION)
            settings.setdefault('chatterbox_cfg_weight', CHATTERBOX_DEFAULT_CFG_WEIGHT)
            settings.setdefault('chatterbox_turbo_temperature', CHATTERBOX_TURBO_DEFAULT_TEMPERATURE)
            settings.setdefault('chatterbox_turbo_top_p', CHATTERBOX_TURBO_DEFAULT_TOP_P)
            settings.setdefault('chatterbox_turbo_top_k', CHATTERBOX_TURBO_DEFAULT_TOP_K)
            settings.setdefault('chatterbox_turbo_repetition_penalty', CHATTERBOX_TURBO_DEFAULT_REPETITION_PENALTY)
            settings.setdefault('voice_samples_dir', str(DEFAULT_VOICE_SAMPLES_DIR))
            return _clamp_turbo_settings(settings)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_settings(output_folder, voice, speed=1.0, gemini_api_key='', gemini_model=DEFAULT_GEMINI_MODEL, gemini_enabled=False, last_open_dir='', tts_engine='kokoro', chatterbox_ref_audio='', chatterbox_device='cuda', chatterbox_voice_source='preset', voice_samples_dir='', chatterbox_exaggeration=CHATTERBOX_DEFAULT_EXAGGERATION, chatterbox_cfg_weight=CHATTERBOX_DEFAULT_CFG_WEIGHT, chatterbox_model=CHATTERBOX_DEFAULT_MODEL, chatterbox_turbo_temperature=CHATTERBOX_TURBO_DEFAULT_TEMPERATURE, chatterbox_turbo_top_p=CHATTERBOX_TURBO_DEFAULT_TOP_P, chatterbox_turbo_top_k=CHATTERBOX_TURBO_DEFAULT_TOP_K, chatterbox_turbo_repetition_penalty=CHATTERBOX_TURBO_DEFAULT_REPETITION_PENALTY, ai_provider=DEFAULT_AI_PROVIDER, deepseek_api_key='', deepseek_model=DEEPSEEK_DEFAULT_MODEL):
    """
    Saves settings to the JSON configuration file.
    Accepts an optional speed parameter so both core and UI write a
    consistent schema to the same file.
    """
    settings = {
        'output_folder': str(output_folder),
        'voice': voice,
        'speed': float(speed),
        'gemini_api_key': gemini_api_key,
        'gemini_model': gemini_model,
        'gemini_enabled': gemini_enabled,
        'ai_provider': (ai_provider if ai_provider in AI_PROVIDERS else DEFAULT_AI_PROVIDER),
        'deepseek_api_key': deepseek_api_key,
        'deepseek_model': deepseek_model or DEEPSEEK_DEFAULT_MODEL,
        'last_open_dir': last_open_dir,
        'tts_engine': tts_engine,
        'chatterbox_ref_audio': chatterbox_ref_audio,
        'chatterbox_device': chatterbox_device,
        'chatterbox_voice_source': chatterbox_voice_source,
        'chatterbox_model': (chatterbox_model if is_chatterbox_model(chatterbox_model)
                             else CHATTERBOX_DEFAULT_MODEL),
        'chatterbox_exaggeration': _clamp_unit_float(
            chatterbox_exaggeration, CHATTERBOX_DEFAULT_EXAGGERATION),
        'chatterbox_cfg_weight': _clamp_unit_float(
            chatterbox_cfg_weight, CHATTERBOX_DEFAULT_CFG_WEIGHT),
        'chatterbox_turbo_temperature': chatterbox_turbo_temperature,
        'chatterbox_turbo_top_p': chatterbox_turbo_top_p,
        'chatterbox_turbo_top_k': chatterbox_turbo_top_k,
        'chatterbox_turbo_repetition_penalty': chatterbox_turbo_repetition_penalty,
        'voice_samples_dir': voice_samples_dir or str(DEFAULT_VOICE_SAMPLES_DIR),
    }
    _clamp_turbo_settings(settings)
    try:
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = CONFIG_FILE.with_suffix('.json.tmp')
        with open(tmp_path, 'w') as f:
            json.dump(settings, f, indent=4)
        tmp_path.replace(CONFIG_FILE)
        print(f"Settings saved to {CONFIG_FILE}.")
    except OSError as e:
        print(f"Error saving settings to {CONFIG_FILE}: {e}")
