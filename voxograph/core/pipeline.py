"""voxograph.core.pipeline - Top-level audiobook synthesis pipeline (core.main)."""


import gc
import torch.cuda
import soundfile
import numpy as np
import time
import shutil
import threading
from types import SimpleNamespace
from pathlib import Path
from kokoro import KPipeline
from ebooklib import epub

from .constants import (
    sample_rate, _SPOKEN_CHARS_PER_SEC, _AAC_ENCODE_RT_FACTOR,
    _AI_MIN_AGGREGATE_TOKENS, _AI_REWRITE_MAX_TOKENS,
    AI_PROVIDER_DEEPSEEK, AI_PROVIDER_GEMINI, DEFAULT_AI_PROVIDER,
    DEFAULT_GEMINI_MODEL, DEEPSEEK_DEFAULT_MODEL,
    DEFAULT_VOICE, DEFAULT_VOICE_SAMPLES_DIR,
    CHATTERBOX_DEFAULT_EXAGGERATION, CHATTERBOX_DEFAULT_CFG_WEIGHT,
    CHATTERBOX_DEFAULT_MODEL, CHATTERBOX_MAX_RETRIES, CHATTERBOX_MODEL_TURBO,
    CHATTERBOX_TURBO_DEFAULT_TEMPERATURE, CHATTERBOX_TURBO_DEFAULT_TOP_P,
    CHATTERBOX_TURBO_DEFAULT_TOP_K, CHATTERBOX_TURBO_DEFAULT_REPETITION_PENALTY,
    CHATTERBOX_TURBO_TEMPERATURE_RANGE, CHATTERBOX_TURBO_TOP_P_RANGE,
    CHATTERBOX_TURBO_TOP_K_RANGE, CHATTERBOX_TURBO_REPETITION_PENALTY_RANGE,
    CHUNK_SILENCE_MS,
)
from .utils import _clamp_float, _clamp_int, _clamp_unit_float, strfdelta, _insert_silence_between, _trim_silence
from .settings import load_settings, save_settings, is_chatterbox_model
from .nlp import get_nlp, lang_code_from_voice, set_espeak_library
from .ai import (
    _api_key_problem, _iter_correct_phonetics_ai_pieces,
)
from .epub import (
    find_cover, find_document_chapters_and_extract_texts,
    find_good_chapters, pick_chapters, print_selected_chapters,
)
from .tts.kokoro import gen_audio_segments
from .tts.chatterbox import (
    ChatterboxBridge, ChatterboxError, ChatterboxCancelled, gen_audio_segments_chatterbox,
)
from .voice_samples import generate_voice_sample, resolve_chatterbox_ref_audio
from .audio import create_index_file, create_m4b, delete_wav_files


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


# _m4b_progress_reporter removed: progress is now driven by real-time parsing
# of ffmpeg's stderr inside create_m4b, using the actual speed=Nx value.


def _cache_tag_num(value):
    """Encode a numeric style/sampling knob into a filename tag ('.' -> 'p')."""
    return str(value).replace('.', 'p').replace('-', 'm')


def main(file_path, voice=None, pick_manually=False, speed=1, output_folder='.',
         max_chapters=None, max_sentences=None, selected_chapters=None, post_event=None,
         stop_event=None, tts_engine=None):
    if post_event:
        post_event('CORE_STARTED')

    # Ensure spaCy is ready before we do anything else
    get_nlp()

    settings = load_settings()

    output_folder = Path(output_folder) if output_folder != '.' else Path(settings.get('output_folder', '.'))
    voice = voice if voice else settings.get('voice', DEFAULT_VOICE)

    ai_enabled = bool(settings.get('gemini_enabled', False))
    ai_provider = settings.get('ai_provider', DEFAULT_AI_PROVIDER)
    if ai_provider == AI_PROVIDER_DEEPSEEK:
        ai_api_key = settings.get('deepseek_api_key', '') or ''
        ai_model = settings.get('deepseek_model', DEEPSEEK_DEFAULT_MODEL) or DEEPSEEK_DEFAULT_MODEL
    else:
        ai_provider = AI_PROVIDER_GEMINI
        ai_api_key = settings.get('gemini_api_key', '') or ''
        ai_model = settings.get('gemini_model', DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL
    if ai_enabled:
        key_problem = _api_key_problem(ai_api_key, ai_model)
        if key_problem:
            print('\033[93m' + f'AI Phonetic Check is enabled but the API key is unavailable ({key_problem}) '
                  'Falling back to original text for the whole book.' + '\033[0m')
            ai_enabled = False
        else:
            print(f'AI Phonetic Check enabled (provider={ai_provider}, model={ai_model}). '
                  f'Chapters will be rewritten in chunks of ~{_AI_REWRITE_MAX_TOKENS:,} tokens '
                  'before TTS.')

    output_folder.mkdir(parents=True, exist_ok=True)
    print(f"Output folder set to: {output_folder}")
    print(f"Voice selected: {voice}")

    filename = Path(file_path).name
    file_stem = Path(file_path).stem
    try:
        book = epub.read_epub(file_path)
    except Exception as e:
        print(f'\033[91mFailed to read EPUB file "{file_path}": {e}\033[0m')
        if post_event:
            post_event('CORE_ERROR', message=f'Failed to read EPUB file: {e}')
        raise

    meta_title = book.get_metadata('DC', 'title')
    title = meta_title[0][0] if meta_title else ''
    meta_creator = book.get_metadata('DC', 'creator')
    creator = meta_creator[0][0] if meta_creator else ''

    cover_maybe = find_cover(book)
    cover_image = cover_maybe.get_content() if cover_maybe else b""
    if cover_maybe:
        print(f'Found cover image {cover_maybe.file_name} in {cover_maybe.media_type} format')

    document_chapters = find_document_chapters_and_extract_texts(book, ai_enabled=ai_enabled)

    if not selected_chapters:
        if pick_manually is True:
            selected_chapters = pick_chapters(document_chapters)
        else:
            selected_chapters = find_good_chapters(document_chapters)
    print_selected_chapters(document_chapters, selected_chapters)
    texts = [c.extracted_text for c in selected_chapters]

    has_ffmpeg = shutil.which('ffmpeg') is not None
    if not has_ffmpeg:
        print('\033[91m' + 'ffmpeg not found. Please install ffmpeg to create mp3 and m4b audiobook files.' + '\033[0m')

    stats = SimpleNamespace(
        total_chars=sum(map(len, texts)),
        processed_chars=0,
        chars_per_sec=500 if torch.cuda.is_available() else 50)
    _est_audio_secs = stats.total_chars / _SPOKEN_CHARS_PER_SEC
    _est_encode_secs = _est_audio_secs / _AAC_ENCODE_RT_FACTOR
    _est_tts_secs = stats.total_chars / stats.chars_per_sec
    # Fix: guard against ZeroDivisionError when there's nothing to process
    # (e.g. no chapters selected, or every chapter extracted to empty text).
    _est_total_secs = _est_tts_secs + _est_encode_secs
    stats.tts_progress_share = (_est_tts_secs / _est_total_secs) if _est_total_secs > 0 else 1.0
    stats.estimated_encode_secs = _est_encode_secs
    print('Started at:', time.strftime('%H:%M:%S'))
    print(f'Total characters: {stats.total_chars:,}')
    print('Total words:', len(' '.join(texts).split()))
    eta = strfdelta((stats.total_chars - stats.processed_chars) / stats.chars_per_sec)
    print(f'Estimated time remaining (assuming {stats.chars_per_sec} chars/sec): {eta}')

    tts_engine = tts_engine or settings.get('tts_engine', 'kokoro')
    if tts_engine not in ('kokoro', 'chatterbox'):
        tts_engine = 'kokoro'
    print(f'TTS engine: {tts_engine}')

    pipeline = None
    bridge = None
    # Chatterbox replaces the Kokoro speed control with these two style knobs.
    chatterbox_exaggeration = _clamp_unit_float(
        settings.get('chatterbox_exaggeration', CHATTERBOX_DEFAULT_EXAGGERATION),
        CHATTERBOX_DEFAULT_EXAGGERATION)
    chatterbox_cfg_weight = _clamp_unit_float(
        settings.get('chatterbox_cfg_weight', CHATTERBOX_DEFAULT_CFG_WEIGHT),
        CHATTERBOX_DEFAULT_CFG_WEIGHT)
    # Turbo ignores those two, so it gets its own sampling knobs instead. Each
    # model keeps its own values in the config, so switching models back and
    # forth never loses a tuning choice.
    chatterbox_turbo_temperature = _clamp_float(
        settings.get('chatterbox_turbo_temperature', CHATTERBOX_TURBO_DEFAULT_TEMPERATURE),
        *CHATTERBOX_TURBO_TEMPERATURE_RANGE, CHATTERBOX_TURBO_DEFAULT_TEMPERATURE)
    chatterbox_turbo_top_p = _clamp_float(
        settings.get('chatterbox_turbo_top_p', CHATTERBOX_TURBO_DEFAULT_TOP_P),
        *CHATTERBOX_TURBO_TOP_P_RANGE, CHATTERBOX_TURBO_DEFAULT_TOP_P)
    chatterbox_turbo_top_k = _clamp_int(
        settings.get('chatterbox_turbo_top_k', CHATTERBOX_TURBO_DEFAULT_TOP_K),
        *CHATTERBOX_TURBO_TOP_K_RANGE, CHATTERBOX_TURBO_DEFAULT_TOP_K)
    chatterbox_turbo_repetition_penalty = _clamp_float(
        settings.get('chatterbox_turbo_repetition_penalty',
                     CHATTERBOX_TURBO_DEFAULT_REPETITION_PENALTY),
        *CHATTERBOX_TURBO_REPETITION_PENALTY_RANGE,
        CHATTERBOX_TURBO_DEFAULT_REPETITION_PENALTY)
    chatterbox_model = settings.get('chatterbox_model', CHATTERBOX_DEFAULT_MODEL)
    if not is_chatterbox_model(chatterbox_model):
        chatterbox_model = CHATTERBOX_DEFAULT_MODEL
    if tts_engine == 'chatterbox':
        source = settings.get('chatterbox_voice_source', 'preset')
        custom_ref = settings.get('chatterbox_ref_audio', '') or ''
        ref_audio = resolve_chatterbox_ref_audio(voice, source, custom_ref, settings)
        if not ref_audio and source == 'preset':
            print(f'Chatterbox voice preset for {voice} is not built yet — '
                  f'rendering it with Kokoro first...')
            set_espeak_library()
            built = generate_voice_sample(voice, settings=settings, stop_event=stop_event)
            if built:
                ref_audio = str(built)
        if not ref_audio:
            msg = ('Chatterbox needs a reference audio clip to clone for the selected '
                   'voice. Build the voice preset (or pick a custom WAV) and try again.')
            print('\033[91m' + msg + '\033[0m')
            if post_event:
                post_event('CORE_ERROR', message=msg)
            return
        print(f'Chatterbox clone source: {ref_audio}')
        print(f'Chatterbox model: {chatterbox_model}')
        if chatterbox_model == CHATTERBOX_MODEL_TURBO:
            print(f'Chatterbox sampling: temperature={chatterbox_turbo_temperature} '
                  f'top_p={chatterbox_turbo_top_p} top_k={chatterbox_turbo_top_k} '
                  f'repetition_penalty={chatterbox_turbo_repetition_penalty}')
        else:
            print(f'Chatterbox style: exaggeration={chatterbox_exaggeration} '
                  f'cfg_weight={chatterbox_cfg_weight}')
        try:
            bridge = ChatterboxBridge(
                device=settings.get('chatterbox_device', 'cuda'), ref_audio=ref_audio,
                exaggeration=chatterbox_exaggeration, cfg_weight=chatterbox_cfg_weight,
                model=chatterbox_model,
                turbo_temperature=chatterbox_turbo_temperature,
                turbo_top_p=chatterbox_turbo_top_p,
                turbo_top_k=chatterbox_turbo_top_k,
                turbo_repetition_penalty=chatterbox_turbo_repetition_penalty)
        except Exception as e:
            print(f'\033[91mFailed to start the Chatterbox bridge: {e}\033[0m')
            if post_event:
                post_event('CORE_ERROR', message=f'Failed to start Chatterbox bridge: {e}')
            raise
    else:
        set_espeak_library()
        try:
            pipeline = KPipeline(lang_code=lang_code_from_voice(voice))  # fix #5
        except Exception as e:
            print(f'\033[91mFailed to initialize the Kokoro TTS pipeline: {e}\033[0m')
            if post_event:
                post_event('CORE_ERROR', message=f'Failed to initialize TTS pipeline: {e}')
            raise

    # Cache-key tags are loop-invariant: they depend only on the engine/model
    # and speed. Compute them once, then reuse them for both the AI pre-pass
    # (which must know which chapter WAVs already exist) and the synth loop.
    #
    # Fix: include `speed` in the cache-key filename. Previously only `voice`
    # was encoded, so re-running with a different speed would silently reuse
    # WAVs generated at the old speed. Chatterbox WAVs are cached separately
    # from Kokoro WAVs, so switching engines never silently reuses the other
    # engine's output. Chatterbox has no speed control — exaggeration/CFG weight
    # shape its output, so those go in the tag and the Kokoro speed stays out of
    # it. Turbo ignores those knobs, so its tag names the model's sampling knobs
    # instead, keeping Turbo and Multilingual audio from being interchangeable.
    speed_tag = str(speed).replace('.', 'p')
    engine_tag = ''
    if tts_engine == 'chatterbox':
        if chatterbox_model == CHATTERBOX_MODEL_TURBO:
            engine_tag = ('_chatterbox_turbo'
                          f'_t{_cache_tag_num(chatterbox_turbo_temperature)}'
                          f'_p{_cache_tag_num(chatterbox_turbo_top_p)}'
                          f'_k{chatterbox_turbo_top_k}'
                          f'_rp{_cache_tag_num(chatterbox_turbo_repetition_penalty)}')
        else:
            engine_tag = ('_chatterbox'
                          f'_ex{_cache_tag_num(chatterbox_exaggeration)}'
                          f'_cfg{_cache_tag_num(chatterbox_cfg_weight)}')
        speed_tag = ''

    def _chapter_wav_path(i, chapter):
        xhtml_file_name = chapter.get_name().replace(' ', '_').replace('/', '_').replace('\\', '_')
        return Path(output_folder) / (
            f'{file_stem}_chapter_{i}_{voice}{engine_tag}_{speed_tag}_{xhtml_file_name}.wav')

    def _recreate_chatterbox_bridge():
        """Create a new ChatterboxBridge with the same settings."""
        nonlocal bridge
        if bridge is not None:
            bridge.close()
        bridge = ChatterboxBridge(
            device=settings.get('chatterbox_device', 'cuda'), ref_audio=ref_audio,
            exaggeration=chatterbox_exaggeration, cfg_weight=chatterbox_cfg_weight,
            model=chatterbox_model,
            turbo_temperature=chatterbox_turbo_temperature,
            turbo_top_p=chatterbox_turbo_top_p,
            turbo_top_k=chatterbox_turbo_top_k,
            turbo_repetition_penalty=chatterbox_turbo_repetition_penalty)
        print('Chatterbox bridge recreated.')

    # Collect the chapters that still need synthesis and must be rewritten by
    # AI first. Chapters with an existing WAV and <10-char chapters are skipped
    # here exactly as they are in the loop below, so resuming a run never
    # re-bills them. The AI rewrites are produced lazily, one packed request at
    # a time, and each request is followed by the TTS of the rewritten piece it
    # just produced before the next request is sent — so AI and TTS interleave
    # as AI -> TTS -> AI -> TTS. Pieces (not whole chapters) are yielded, so a
    # long chapter starts being spoken after its first fragment instead of
    # after every one of its ~dozen fragments has been rewritten.
    pending_ai = []
    if ai_enabled:
        for i, chapter in enumerate(selected_chapters, start=1):
            if max_chapters is not None and i > max_chapters:
                break
            text = chapter.extracted_text
            if len(text.strip()) < 10:
                continue
            if _chapter_wav_path(i, chapter).exists():
                continue
            pending_ai.append((chapter.chapter_index, text))
        if pending_ai:
            print(f'AI rewrite: {len(pending_ai)} chapter(s), packed into requests of '
                  f'~{_AI_REWRITE_MAX_TOKENS:,} tokens (chapters under '
                  f'{_AI_MIN_AGGREGATE_TOKENS:,} tokens merge with the next). Each '
                  f'request is sent only after the previous chapter\'s TTS finishes.')

    ai_pieces = (
        _iter_correct_phonetics_ai_pieces(
            pending_ai, ai_api_key, model=ai_model, stop_event=stop_event,
            post_event=post_event, tts_engine=tts_engine,
            chatterbox_model=chatterbox_model,
            chapter_total=len(selected_chapters))
        if pending_ai else iter(()))
    # First request goes out now; its piece is synthesized before the next
    # request is pulled from the generator (see the advance at the loop tail).
    next_ai = next(ai_pieces, None)

    def _synthesize(piece_text, on_halfway=None):
        """Synthesize one piece of text, returning (segments, sample_rate).

        For Chatterbox, a bridge crash is retried by recreating the bridge;
        returns (None, None) once every retry is exhausted (after posting
        CORE_ERROR) so the caller can stop the run.

        `on_halfway` is invoked (once) when the piece is ~50% spoken, so the
        caller can start the next AI rewrite in the background while the
        rest of this piece's TTS finishes — synthesis and the next AI request
        then overlap instead of being strictly serialized.
        """
        if tts_engine == 'chatterbox':
            retries = 0
            saved_processed_chars = stats.processed_chars
            while retries <= CHATTERBOX_MAX_RETRIES:
                try:
                    return gen_audio_segments_chatterbox(
                        bridge, piece_text, stats=stats, post_event=post_event,
                        max_chunks=max_sentences, stop_event=stop_event,
                        on_halfway=on_halfway)
                except ChatterboxCancelled:
                    raise
                except ChatterboxError as e:
                    retries += 1
                    stats.processed_chars = saved_processed_chars
                    if retries > CHATTERBOX_MAX_RETRIES:
                        print(f'\033[91mChatterbox generation failed after {CHATTERBOX_MAX_RETRIES} retries: {e}\033[0m')
                        if post_event:
                            post_event('CORE_ERROR', message=f'Chatterbox generation failed after {CHATTERBOX_MAX_RETRIES} retries: {e}')
                        return None, None
                    print(f'\033[93mChatterbox error (attempt {retries}/{CHATTERBOX_MAX_RETRIES}): {e}. Recreating bridge...\033[0m')
                    _recreate_chatterbox_bridge()
            return None, None
        segments = gen_audio_segments(
            pipeline, piece_text, voice, speed, stats,
            post_event=post_event, max_sentences=max_sentences, stop_event=stop_event,
            on_halfway=on_halfway)
        return segments, sample_rate

    intro_header = ' \u2013 '.join(p.strip() for p in (title, creator) if p and p.strip())
    chapter_wav_files = []
    synthesis_failed = False
    try:
        for i, chapter in enumerate(selected_chapters, start=1):
            if stop_event and stop_event.is_set():
                print('Synthesis stopped by user.')
                break
            if max_chapters is not None and i > max_chapters:
                break
            text = chapter.extracted_text
            chapter_wav_path = _chapter_wav_path(i, chapter)
            chapter_wav_files.append(chapter_wav_path)

            if Path(chapter_wav_path).exists():
                print(f'File for chapter {i} already exists. Skipping')
                stats.processed_chars += len(text)
                if post_event:
                    post_event('CORE_CHAPTER_FINISHED', chapter_index=chapter.chapter_index)
                continue
            if len(text.strip()) < 10:
                print(f'Skipping empty chapter {i}')
                chapter_wav_files.remove(chapter_wav_path)
                # Fix: still count these characters as processed so progress/ETA
                # tracking doesn't permanently under-count the total.
                stats.processed_chars += len(text)
                continue

            start_time = time.time()
            if post_event:
                post_event('CORE_CHAPTER_STARTED', chapter_index=chapter.chapter_index)

            audio_segments = []
            write_sample_rate = sample_rate
            if next_ai is not None and next_ai[0] == chapter.chapter_index:
                # AI chapter: synthesize fragment by fragment. The next AI
                # request is started in a background thread once the current
                # fragment is ~50% spoken (see _on_halfway below), so the rest
                # of this fragment's TTS and the next AI rewrite run in
                # PARALLEL — AI -> TTS -> AI -> TTS with the two overlapping —
                # instead of being strictly serialized (TTS fully finishes,
                # THEN the next request is sent).
                first_piece = True
                # Slot for the piece fetched in the background while the
                # current one is still being spoken. None == not started or
                # not ready yet; a tuple is a ready piece.
                fetch_state = {'piece': None, 'thread': None}

                def _start_fetch():
                    def _worker():
                        try:
                            fetch_state['piece'] = next(ai_pieces, None)
                        except StopIteration:
                            fetch_state['piece'] = None
                        except Exception as e:
                            print(f'\033[91mBackground AI fetch failed: {e}\033[0m')
                            fetch_state['piece'] = None
                    t = threading.Thread(target=_worker, daemon=True)
                    fetch_state['thread'] = t
                    t.start()

                def _on_halfway():
                    # Kick off the next AI request now, while the rest of
                    # this piece keeps being spoken. Guard against a fetch
                    # already in flight (short pieces may cross 50% more than
                    # once if the callback is invoked per-sentence).
                    if fetch_state['thread'] is None:
                        _start_fetch()

                while next_ai is not None and next_ai[0] == chapter.chapter_index:
                    if stop_event and stop_event.is_set():
                        print('Synthesis stopped by user during AI rewrite.')
                        audio_segments = None
                        break
                    piece_text = next_ai[1]
                    if i == 1 and first_piece and intro_header:
                        piece_text = f'{intro_header}.\n\n' + piece_text
                    segments, piece_sr = _synthesize(piece_text, on_halfway=_on_halfway)
                    if segments is None:
                        synthesis_failed = True
                        audio_segments = None
                        break
                    if piece_sr:
                        write_sample_rate = piece_sr
                    audio_segments.extend(segments)
                    first_piece = False
                    is_last = next_ai[2]
                    if stop_event and stop_event.is_set():
                        print('Synthesis stopped by user during AI rewrite.')
                        audio_segments = None
                        break
                    # The next piece may already be fetched in the background
                    # (started when this piece crossed 50%); otherwise pull it
                    # synchronously — this is what keeps the loop moving for
                    # pieces so short they finish before the halfway point.
                    if fetch_state['thread'] is not None:
                        fetch_state['thread'].join()
                        next_ai = fetch_state['piece']
                    else:
                        next_ai = next(ai_pieces, None)
                    fetch_state['piece'] = None
                    fetch_state['thread'] = None
                    if is_last:
                        break
                if audio_segments is None:
                    chapter_wav_files.remove(chapter_wav_path)
                    break
            else:
                synth_text = f'{intro_header}.\n\n' + text if (i == 1 and intro_header) else text
                segments, write_sample_rate = _synthesize(synth_text)
                if segments is None:
                    synthesis_failed = True
                    chapter_wav_files.remove(chapter_wav_path)
                    break
                if stop_event and stop_event.is_set():
                    print('Synthesis stopped by user.')
                    chapter_wav_files.remove(chapter_wav_path)
                    break
                audio_segments = segments

            if audio_segments:
                audio_segments = [_trim_silence(seg) for seg in audio_segments]
                audio_segments = _insert_silence_between(audio_segments, CHUNK_SILENCE_MS)
                final_audio = np.concatenate(audio_segments)
                peak = np.abs(final_audio).max()
                if peak > 0:
                    final_audio = final_audio * (0.708 / peak)
                # Fix: write to a temp file and rename atomically, so a run that
                # is killed mid-write never leaves behind a partial WAV that a
                # later "already exists" resume check would mistake for done.
                tmp_wav_path = chapter_wav_path.with_suffix('.wav.tmp')
                try:
                    soundfile.write(tmp_wav_path, final_audio, write_sample_rate,
                                    format='WAV', subtype='PCM_16')
                    tmp_wav_path.replace(chapter_wav_path)
                except Exception:
                    tmp_wav_path.unlink(missing_ok=True)
                    raise
                end_time = time.time()
                delta_seconds = max(end_time - start_time, 1e-6)
                chars_per_sec = len(text) / delta_seconds
                print('Chapter written to', chapter_wav_path)
                if post_event:
                    post_event('CORE_CHAPTER_FINISHED', chapter_index=chapter.chapter_index)
                print(f'Chapter {i} read in {delta_seconds:.2f} seconds ({chars_per_sec:.0f} characters per second)')
                del final_audio
            else:
                print(f'Warning: No audio generated for chapter {i}')
                chapter_wav_files.remove(chapter_wav_path)
            audio_segments = None
            gc.collect()
    finally:
        if bridge is not None:
            bridge.close()

    if stop_event and stop_event.is_set():
        if post_event:
            post_event('CORE_CANCELLED')
    elif not synthesis_failed:
        if not has_ffmpeg:
            if post_event:
                post_event('CORE_ERROR', message='ffmpeg not found. Chapter WAV files were created, but the M4B could not be encoded.')
        elif not chapter_wav_files:
            # Fix: guard against an empty chapter_wav_files list (e.g. every
            # chapter got skipped/empty) instead of feeding ffmpeg an empty
            # concat list and failing with a confusing error.
            print('\033[93mNo audio was generated for any chapter — skipping M4B creation.\033[0m')
            if post_event:
                post_event('CORE_ERROR', message='No audio was generated for any chapter.')
        else:
            total_audio_secs, chapters_txt_path = create_index_file(title, creator, chapter_wav_files, output_folder)
            m4b_created = create_m4b(chapter_wav_files, filename, cover_image, output_folder,
                                     chapters_txt_path=chapters_txt_path,
                                     total_audio_secs=total_audio_secs, stats=stats,
                                     post_event=post_event, stop_event=stop_event)
            if stop_event and stop_event.is_set():
                if post_event:
                    post_event('CORE_CANCELLED')
            elif m4b_created:
                delete_wav_files(chapter_wav_files)
                if post_event:
                    stats.progress = 100
                    stats.eta = strfdelta(0)
                    post_event('CORE_PROGRESS', stats=stats)
                    post_event('CORE_FINISHED')
            else:
                print('\033[93mM4B creation failed — keeping the chapter WAV files so the '
                      'encode can be retried.\033[0m')
                if post_event:
                    post_event('CORE_ERROR', message='M4B creation failed. Chapter WAV files were kept.')

    settings = load_settings()
    save_settings(
        output_folder, voice, speed,
        gemini_api_key=settings.get('gemini_api_key', ''),
        gemini_model=settings.get('gemini_model', DEFAULT_GEMINI_MODEL),
        gemini_enabled=settings.get('gemini_enabled', False),
        ai_provider=settings.get('ai_provider', DEFAULT_AI_PROVIDER),
        deepseek_api_key=settings.get('deepseek_api_key', ''),
        deepseek_model=settings.get('deepseek_model', DEEPSEEK_DEFAULT_MODEL),
        last_open_dir=settings.get('last_open_dir', ''),
        tts_engine=tts_engine,
        chatterbox_ref_audio=settings.get('chatterbox_ref_audio', ''),
        chatterbox_device=settings.get('chatterbox_device', 'cuda'),
        chatterbox_voice_source=settings.get('chatterbox_voice_source', 'preset'),
        voice_samples_dir=settings.get('voice_samples_dir', str(DEFAULT_VOICE_SAMPLES_DIR)),
        chatterbox_exaggeration=chatterbox_exaggeration,
        chatterbox_cfg_weight=chatterbox_cfg_weight,
        chatterbox_model=chatterbox_model,
        chatterbox_turbo_temperature=chatterbox_turbo_temperature,
        chatterbox_turbo_top_p=chatterbox_turbo_top_p,
        chatterbox_turbo_top_k=chatterbox_turbo_top_k,
        chatterbox_turbo_repetition_penalty=chatterbox_turbo_repetition_penalty,
    )
