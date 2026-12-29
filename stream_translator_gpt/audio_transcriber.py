import dataclasses
import os
import io
import queue
import re
import threading
import time
from abc import abstractmethod
from collections import deque
from scipy.io.wavfile import write as write_audio

import numpy as np

from . import filters
from .common import (TranslationTask, SAMPLE_RATE, LoopWorkerBase, sec2str, ClientPool, INFO, WARNING, debug_log,
                     is_debug_enabled)
from .simul_streaming.simul_whisper.whisper.utils import compression_ratio

# Application-level bound for one history result; prompt builders reserve space for keywords as needed.
MAX_HISTORY_CONTEXT_LENGTH = 500


@dataclasses.dataclass
class _PendingTranscription:
    task: TranslationTask
    start_time: float
    done: threading.Event = dataclasses.field(default_factory=threading.Event)
    text: str | None = None
    tokens: list | None = None
    error: Exception | None = None


class AudioTranscriber(LoopWorkerBase):

    def __init__(self,
                 language: str,
                 transcription_filters: str,
                 language_based_filter: bool,
                 print_result: bool,
                 output_timestamps: bool,
                 use_history_context: bool,
                 transcription_keywords: str | None,
                 timeout: int = 15,
                 max_parallel: int = 2):
        self.language = language
        self.transcription_filters = transcription_filters
        self.language_based_filter = language_based_filter
        self.print_result = print_result
        self.output_timestamps = output_timestamps
        self.use_history_context = use_history_context
        self.timeout = timeout
        self.max_parallel = max_parallel
        self.transcription_keywords = (re.sub(r'(?:\s*,\s*)+', ', ', transcription_keywords.strip()).strip()
                                       if transcription_keywords else '')
        if self.transcription_keywords and not self.transcription_keywords.endswith(','):
            self.transcription_keywords += ','

        self.filter_chain = self._build_filter_chain()

    @abstractmethod
    def transcribe(self, audio: np.ndarray, history_context: str | None = None) -> tuple[str, list | None]:
        """Returns (text, tokens). tokens can be None if not available."""
        pass

    def limit_history_context(self,
                              history_context: str | None,
                              max_length: int = MAX_HISTORY_CONTEXT_LENGTH) -> str | None:
        if not history_context:
            return None
        if len(history_context) <= max_length:
            return history_context
        return history_context[-max_length:] if max_length > 0 else None

    def build_transcription_prompt(self, history_context: str | None) -> str | None:
        """Combine keywords and history for backends whose API has one prompt field."""
        history_length = MAX_HISTORY_CONTEXT_LENGTH - len(
            self.transcription_keywords) - (1 if self.transcription_keywords else 0)
        history_context = self.limit_history_context(history_context, history_length)
        prompt = f'{self.transcription_keywords} {history_context or ""}'.strip()
        return prompt or None

    def reset_context(self):
        """Override in subclass to reset model context when repetition is detected."""
        pass

    def _build_filter_chain(self) -> list:
        chain = []
        if self.transcription_filters:
            for filter_name in self.transcription_filters.split(','):
                filter_name = filter_name.strip()
                if not filter_name:
                    continue
                filter_func = getattr(filters, filter_name, None)
                if not filter_func:
                    print(f'{WARNING}Unknown filter "{filter_name}", skipping.')
                    continue
                if filter_func not in chain:
                    chain.append(filter_func)

        if self.language_based_filter:
            for lf in filters.get_language_filters(self.language):
                if lf not in chain:
                    chain.append(lf)

        debug_log('asr', f'active filters: {", ".join(f.__name__ for f in chain) or "none"}')
        return chain

    def filter_text(self, text: str) -> str:
        if not text:
            return ''
        for f in self.filter_chain:
            before = text
            text = f(text)
            if text and text != before:
                debug_log('filter', f'{f.__name__}: {before!r} -> {text!r}')
        return text

    @property
    def supports_parallel(self) -> bool:
        return False

    def _finalize_task(self,
                       task: TranslationTask,
                       text: str,
                       tokens: list | None,
                       output_queue: queue.SimpleQueue[TranslationTask],
                       elapsed: float | None = None) -> str | None:
        raw_text = text
        is_keyword_echo = bool(self.transcription_keywords and
                               text.strip().rstrip(',') == self.transcription_keywords.strip().rstrip(','))
        if is_keyword_echo:
            text = ""

        # Repetition detection: reset context if compression ratio too high OR token diversity too low
        is_repetitive = False
        zlib_ratio = None
        unique_ratio = None
        if text:
            zlib_ratio = compression_ratio(text)
            unique_ratio = len(set(tokens)) / len(tokens) if tokens else 1.0

            if zlib_ratio > 1.5 or unique_ratio < 0.6:
                self.reset_context()
                is_repetitive = True

        if is_debug_enabled('asr'):
            time_range = f'{sec2str(task.time_range[0])} --> {sec2str(task.time_range[1])}'
            meta = [f'{elapsed:.2f}s' if elapsed is not None else '?']
            if tokens:
                meta.append(f'tokens={len(tokens)}')
            if zlib_ratio is not None:
                meta.append(f'zlib={zlib_ratio:.2f}')
            if tokens and unique_ratio is not None:
                meta.append(f'unique={unique_ratio:.2f}')
            debug_log('asr', f'{time_range} ({", ".join(meta)}) raw: {raw_text!r}')
            if is_repetitive:
                debug_log('asr',
                          f'repetition detected (zlib={zlib_ratio:.2f}, unique={unique_ratio:.2f}), resetting context')

        if is_keyword_echo:
            debug_log('filter', f'keyword_echo_filter: {raw_text!r} -> ""')

        task.transcript = self.filter_text(text).strip()
        if not task.transcript:
            return None
        if self.print_result:
            if self.output_timestamps:
                timestamp_text = f'{sec2str(task.time_range[0])} --> {sec2str(task.time_range[1])}'
                print(timestamp_text + ' ' + task.transcript)
            else:
                print(task.transcript)
        output_queue.put(task)
        return "" if is_repetitive else task.transcript

    def _submit_task(self, task: TranslationTask, inflight: int) -> _PendingTranscription:
        debug_log(
            'asr', f'submit {sec2str(task.time_range[0])} --> {sec2str(task.time_range[1])} '
            f'(inflight={inflight}/{self.max_parallel})')
        pending = _PendingTranscription(task=task, start_time=time.monotonic())

        def worker():
            try:
                pending.text, pending.tokens = self.transcribe(task.audio, history_context=None)
            except Exception as e:
                pending.error = e
            finally:
                pending.done.set()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        return pending

    def _is_task_timeout(self, pending: _PendingTranscription) -> bool:
        if self.timeout == 0:
            return False
        return time.monotonic() - pending.start_time >= self.timeout

    def _drain_ready(self, processing_queue: deque[_PendingTranscription],
                     output_queue: queue.SimpleQueue[TranslationTask]):
        while processing_queue:
            head = processing_queue[0]
            if head.done.is_set():
                processing_queue.popleft()
                if head.error is not None:
                    print(f'{WARNING}Transcription failed: {head.error}')
                elif head.text is not None:
                    self._finalize_task(head.task,
                                        head.text,
                                        head.tokens,
                                        output_queue,
                                        elapsed=time.monotonic() - head.start_time)
            elif self._is_task_timeout(head):
                processing_queue.popleft()
                print(f'{WARNING}Transcription timeout ({self.timeout}s), skipping segment '
                      f'{sec2str(head.task.time_range[0])} --> {sec2str(head.task.time_range[1])}.')
            else:
                break

    def _serial_loop(self, input_queue: queue.SimpleQueue[TranslationTask],
                     output_queue: queue.SimpleQueue[TranslationTask]):
        previous_text = ""

        while True:
            task = input_queue.get()
            if task is None:
                output_queue.put(None)
                break

            history_context = (filters.symbol_filter(previous_text) or None) if self.use_history_context else None
            start_time = time.monotonic()
            text, tokens = self.transcribe(task.audio, history_context=history_context)
            next_previous_text = self._finalize_task(task,
                                                     text,
                                                     tokens,
                                                     output_queue,
                                                     elapsed=time.monotonic() - start_time)
            if next_previous_text is not None:
                previous_text = next_previous_text

    def _parallel_loop(self, input_queue: queue.SimpleQueue[TranslationTask],
                       output_queue: queue.SimpleQueue[TranslationTask]):
        processing_queue: deque[_PendingTranscription] = deque()
        eof = False

        while True:
            self._drain_ready(processing_queue, output_queue)

            if not processing_queue:
                if eof:
                    output_queue.put(None)
                    break
                task = input_queue.get()
                if task is None:
                    eof = True
                    continue
                processing_queue.append(self._submit_task(task, inflight=1))

            while not eof and len(processing_queue) < self.max_parallel:
                try:
                    task = input_queue.get_nowait()
                except queue.Empty:
                    break
                if task is None:
                    eof = True
                    break
                processing_queue.append(self._submit_task(task, inflight=len(processing_queue) + 1))

            head = processing_queue[0]
            if self.timeout > 0:
                remaining = max(0.0, self.timeout - (time.monotonic() - head.start_time))
            else:
                remaining = None
            if not eof and len(processing_queue) < self.max_parallel:
                wait_time = 0.05 if remaining is None else min(0.05, remaining)
            else:
                wait_time = remaining
            head.done.wait(timeout=wait_time)

    def loop(self, input_queue: queue.SimpleQueue[TranslationTask], output_queue: queue.SimpleQueue[TranslationTask]):
        if self.supports_parallel:
            self._parallel_loop(input_queue, output_queue)
        else:
            self._serial_loop(input_queue, output_queue)


class OpenaiWhisper(AudioTranscriber):

    def __init__(self, model: str, language: str, **kwargs) -> None:
        super().__init__(language=language, **kwargs)
        import whisper

        print(f'{INFO}Loading Whisper model: {model}')
        self.model = whisper.load_model(model)

    def transcribe(self, audio: np.ndarray, history_context: str | None = None) -> tuple[str, list | None]:
        initial_prompt = self.build_transcription_prompt(history_context)
        if initial_prompt:
            debug_log('asr', f'initial_prompt: {initial_prompt!r}')
        result = self.model.transcribe(audio,
                                       without_timestamps=True,
                                       language=self.language,
                                       initial_prompt=initial_prompt)
        text = result.get('text', '')
        tokens = []
        for segment in result.get('segments', []):
            tokens.extend(segment.get('tokens', []))
        return text, tokens if tokens else None


def _configure_hf_http(proxy: str | None):
    if not proxy and ClientPool.verify_ssl:
        return
    try:
        import huggingface_hub
        from huggingface_hub.utils import _http

        client_cls = getattr(getattr(huggingface_hub.utils, 'httpx', None), 'Client', None)
        if client_cls is None:
            default_client = _http.default_client_factory()
            client_cls = type(default_client)
            default_client.close()

        client_kwargs = {
            'follow_redirects': True,
            'timeout': None,
            'verify': ClientPool.verify_ssl,
        }
        if hasattr(_http, 'hf_request_event_hook'):
            client_kwargs['event_hooks'] = {'request': [_http.hf_request_event_hook]}
        if proxy:
            client_kwargs['proxy'] = proxy

        huggingface_hub.set_client_factory(lambda: client_cls(**client_kwargs))
    except Exception as e:
        print(f'{WARNING}Failed to configure HuggingFace HTTP client: {e}')


class FasterWhisper(AudioTranscriber):

    def __init__(self, model: str, language: str, proxy: str, **kwargs) -> None:
        super().__init__(language=language, **kwargs)
        from faster_whisper import WhisperModel

        _configure_hf_http(proxy)
        print(f'{INFO}Loading Faster-Whisper model: {model}')
        self.model = WhisperModel(model, device='auto', compute_type='auto')

    def transcribe(self, audio: np.ndarray, history_context: str | None = None) -> tuple[str, list | None]:
        initial_prompt = self.build_transcription_prompt(history_context)
        if initial_prompt:
            debug_log('asr', f'initial_prompt: {initial_prompt!r}')
        segments, info = self.model.transcribe(audio, language=self.language, initial_prompt=initial_prompt)
        text = ''
        tokens = []
        for segment in segments:
            text += segment.text
            tokens.extend(getattr(segment, 'tokens', None) or [])
        if info is not None:
            debug_log('asr', f'detected language={info.language} (prob={info.language_probability:.2f})')
        return text, tokens if tokens else None


class SimulStreaming(AudioTranscriber):

    def __init__(self, model: str, language: str, use_faster_whisper: bool, proxy: str, **kwargs) -> None:
        super().__init__(language=language, **kwargs)
        from .simul_streaming.simulstreaming_whisper import SimulWhisperASR, SimulWhisperOnline

        fw_encoder = None
        if use_faster_whisper:
            print(f'{INFO}Loading Faster-Whisper as encoder for SimulStreaming: {model}')
            from faster_whisper import WhisperModel
            _configure_hf_http(proxy)
            fw_encoder = WhisperModel(model, device='auto', compute_type='auto')

        print(f'{INFO}Loading SimulStreaming model: {model}')
        init_prompt = self.build_transcription_prompt(None)
        if init_prompt:
            debug_log('asr', f'init_prompt: {init_prompt!r}')
        simulstreaming_params = {
            "language": language,
            "model": model,
            "cif_ckpt_path": None,
            "frame_threshold": 25,
            "audio_max_len": 10.0,
            "audio_min_len": 0.0,
            "segment_length": 0.5,
            "task": "transcribe",
            "beams": 1,
            "decoder_type": "greedy",
            "never_fire": False,
            "init_prompt": init_prompt,
            "static_init_prompt": None,
            "max_context_tokens": 50,
            "logdir": None,
            "fw_encoder": fw_encoder,
        }
        asr = SimulWhisperASR(**simulstreaming_params)
        self.asr_online = SimulWhisperOnline(asr)
        self.asr_online.init()

    def transcribe(self, audio: np.ndarray, history_context: str | None = None) -> tuple[str, list | None]:
        # SimulStreaming maintains its own streaming context and does not accept text history.
        self.asr_online.insert_audio_chunk(audio)
        result = self.asr_online.process_iter(is_last=True)
        return result.get('text', ''), result.get('tokens', None)

    def reset_context(self):
        self.asr_online.model.refresh_segment(complete=True)
        self.asr_online.unicode_buffer = []


class RemoteOpenaiTranscriber(AudioTranscriber):
    # https://developers.openai.com/api/docs/guides/speech-to-text

    def __init__(self, model: str, language: str, proxy: str, **kwargs) -> None:
        super().__init__(language=language, **kwargs)
        print(f'{INFO}Using {model} API as transcription engine.')
        self.model = model

    @property
    def supports_parallel(self) -> bool:
        return not self.use_history_context

    def transcribe(self, audio: np.ndarray, history_context: str | None = None) -> tuple[str, list | None]:
        # Create an in-memory buffer
        audio_buffer = io.BytesIO()
        audio_buffer.name = 'audio.wav'
        write_audio(audio_buffer, SAMPLE_RATE, audio)
        audio_buffer.seek(0)

        call_args = {
            'model': self.model,
            'file': audio_buffer,
        }
        if self.model == 'gpt-transcribe':
            keywords = [
                keyword.strip() for keyword in re.split(r'\s*,\s*', self.transcription_keywords) if keyword.strip()
            ]
            extra_body = {}
            if keywords:
                extra_body['keywords'] = keywords
            if self.language:
                extra_body['languages'] = [self.language]
            if extra_body:
                call_args['extra_body'] = extra_body
            history_context = self.limit_history_context(history_context)
            if history_context:
                call_args['prompt'] = history_context
        else:
            if self.language:
                call_args['language'] = self.language
            prompt = self.build_transcription_prompt(history_context)
            if prompt:
                call_args['prompt'] = prompt

        if self.supports_parallel and self.timeout > 0:
            call_args['timeout'] = self.timeout

        if is_debug_enabled('asr'):
            params = {k: v for k, v in call_args.items() if k != 'file'}
            debug_log('asr', f'request params: {params}')

        client = ClientPool.get_openai_transcription_client()
        result = client.audio.transcriptions.create(**call_args).text
        return result, None


class RemoteGeminiTranscriber(AudioTranscriber):
    # https://ai.google.dev/gemini-api/docs/speech-to-text

    def __init__(self, model: str, language: str, proxy: str, **kwargs) -> None:
        super().__init__(language=language, **kwargs)
        print(f'{INFO}Using {model} API as transcription engine.')
        self.model = model

    @property
    def supports_parallel(self) -> bool:
        return True

    def transcribe(self, audio: np.ndarray, history_context: str | None = None) -> tuple[str, list | None]:
        # Gemini Transcribe does not support text history context.
        from google.genai import types

        # Convert float32 audio to 16-bit PCM WAV to halve upload size and ensure compatibility.
        pcm_audio = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        audio_buffer = io.BytesIO()
        write_audio(audio_buffer, SAMPLE_RATE, pcm_audio)

        transcription_kwargs = {}
        if self.language:
            transcription_kwargs['language_codes'] = [self.language]
        keywords = [keyword.strip() for keyword in re.split(r'\s*,\s*', self.transcription_keywords) if keyword.strip()]
        if keywords:
            transcription_kwargs['custom_vocabulary'] = keywords

        config_kwargs = {
            'safety_settings': [
                types.SafetySetting(category='HARM_CATEGORY_HARASSMENT', threshold='BLOCK_NONE'),
                types.SafetySetting(category='HARM_CATEGORY_HATE_SPEECH', threshold='BLOCK_NONE'),
                types.SafetySetting(category='HARM_CATEGORY_SEXUALLY_EXPLICIT', threshold='BLOCK_NONE'),
                types.SafetySetting(category='HARM_CATEGORY_DANGEROUS_CONTENT', threshold='BLOCK_NONE'),
            ],
            'automatic_function_calling': types.AutomaticFunctionCallingConfig(disable=True),
        }
        if self.timeout > 0:
            config_kwargs['http_options'] = types.HttpOptions(timeout=self.timeout * 1000)
        if transcription_kwargs:
            config_kwargs['audio_transcription_config'] = types.AudioTranscriptionConfig(**transcription_kwargs)
            debug_log('asr', f'request config: {transcription_kwargs}')

        client = ClientPool.get_gemini_transcription_client()
        response = client.models.generate_content(
            model=self.model,
            contents=[types.Part.from_bytes(data=audio_buffer.getvalue(), mime_type='audio/wav')],
            config=types.GenerateContentConfig(**config_kwargs),
        )
        if is_debug_enabled('asr') and getattr(response, 'usage_metadata', None):
            usage_metadata = response.usage_metadata
            parts = [f'in={getattr(usage_metadata, "prompt_token_count", None)}']
            cached = getattr(usage_metadata, 'cached_content_token_count', None)
            if cached is not None:
                parts.append(f'(cached={cached})')
            parts.append(f'out={getattr(usage_metadata, "candidates_token_count", None)}')
            thoughts = getattr(usage_metadata, 'thoughts_token_count', None)
            if thoughts:
                parts.append(f'think={thoughts}')
            debug_log('asr', f'usage {self.model} | {" ".join(parts)}')

        # Read transcription parts directly to avoid google-genai's non-text-part warning on response.text.
        text_parts = []
        for candidate in getattr(response, 'candidates', None) or []:
            content = getattr(candidate, 'content', None)
            for part in getattr(content, 'parts', None) or []:
                transcription = getattr(part, 'audio_transcription', None)
                if transcription and transcription.text is not None:
                    text_parts.append(transcription.text)
                elif isinstance(getattr(part, 'text', None), str):
                    text_parts.append(part.text)
            break
        return ''.join(text_parts), None


class HFTranscriber(AudioTranscriber):

    def __init__(self, model: str, language: str, proxy: str, **kwargs) -> None:
        super().__init__(language=language, **kwargs)
        from transformers import pipeline

        _configure_hf_http(proxy)

        if not os.path.exists(model):
            try:
                from huggingface_hub import model_info
                info = model_info(model)
                tag = info.pipeline_tag
                if tag and tag != 'automatic-speech-recognition':
                    raise ValueError(
                        f'Model "{model}" has pipeline_tag="{tag}", not "automatic-speech-recognition". '
                        f'It is not compatible with --use_hf_asr. '
                        f'Please choose a model with pipeline_tag="automatic-speech-recognition" on HuggingFace Hub.')
            except ImportError:
                pass

        print(f'{INFO}Loading HuggingFace ASR model: {model}')
        self.pipe = pipeline('automatic-speech-recognition', model=model, device_map='auto')

    def transcribe(self, audio: np.ndarray, history_context: str | None = None) -> tuple[str, list | None]:
        # HuggingFace ASR pipeline usage here does not support text history or keyword prompting.
        generate_kwargs = {}
        # Legacy Whisper configs reject the language argument.
        if self.language and hasattr(getattr(self.pipe, 'generation_config', None), 'lang_to_id'):
            generate_kwargs['language'] = self.language
        if generate_kwargs:
            debug_log('asr', f'generate_kwargs: {generate_kwargs}')
        result = self.pipe(
            {
                'array': audio,
                'sampling_rate': SAMPLE_RATE
            },
            generate_kwargs=generate_kwargs,
        )
        return result['text'], None
