# This file is written by Gemini
import argparse
import atexit
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import threading

import gradio as gr
import platformdirs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stream_translator_gpt import __version__
from stream_translator_gpt.common import DEBUG_MODULES


class I18n:

    def __init__(self, lang_code):
        self.lang_code = lang_code
        self.locale_data = {}
        self.fallback_data = {}
        self.load_locale()

    def load_locale(self):
        locales_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locales")

        # Load fallback (English) first
        en_path = os.path.join(locales_dir, "en.json")
        if os.path.exists(en_path):
            try:
                with open(en_path, "r", encoding="utf-8") as f:
                    self.fallback_data = json.load(f)
            except Exception as e:
                print(f"Error loading fallback locale en: {e}")

        # Load target language if not English
        if self.lang_code != "en":
            locale_path = os.path.join(locales_dir, f"{self.lang_code}.json")
            if os.path.exists(locale_path):
                try:
                    with open(locale_path, "r", encoding="utf-8") as f:
                        self.locale_data = json.load(f)
                except Exception as e:
                    print(f"Error loading locale {self.lang_code}: {e}")
            else:
                print(f"Locale file not found: {locale_path}")
        else:
            self.locale_data = self.fallback_data

    def get(self, key):
        # Try current language first
        if key in self.locale_data:
            return self.locale_data[key]
        # Fallback to English
        if key in self.fallback_data:
            return self.fallback_data[key]
        # Not found in any locale
        print(f"Missing i18n key: {key}")
        return ""


UI_LANGUAGE_CHOICES = ("en", "zh", "ja")


def get_ui_language_override():
    """Read the startup language without consuming unrelated command-line arguments."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ui-language", choices=UI_LANGUAGE_CHOICES)
    args, _ = parser.parse_known_args()
    return args.ui_language


UI_LANGUAGE_OVERRIDE = get_ui_language_override()

# Global state for process management
process = None
is_running = False

# Bundled default.json location (read-only, shipped with package)
BUNDLED_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLED_DEFAULT_PATH = os.path.join(BUNDLED_DIR, "default.json")

# User configuration directory
USER_CONFIG_DIR = platformdirs.user_config_dir("stream-translator-gpt", appauthor=False)
USER_PRESETS_DIR = os.path.join(USER_CONFIG_DIR, "presets")
SETTINGS_FILE = os.path.join(USER_CONFIG_DIR, "settings.json")
os.makedirs(USER_PRESETS_DIR, exist_ok=True)

INPUT_KEYS = [
    "input_type", "input_url", "device_rec_interval", "audio_source", "input_file", "input_format", "input_cookies",
    "input_proxy", "whisper_backend", "openai_transcription_api_key", "openai_transcription_base_url",
    "gemini_transcription_api_key", "gemini_transcription_base_url", "model_size", "language",
    "openai_transcription_model", "gemini_transcription_model", "hf_model_name", "vad_threshold", "min_audio_len",
    "max_audio_len", "target_audio_len", "silence_threshold", "dynamic_vad_threshold", "dynamic_no_speech_threshold",
    "prefix_retention_len", "filter_emoji", "filter_repetition", "filter_language_based", "transcription_context",
    "transcription_keywords", "transcription_timeout", "transcription_max_parallel", "translation_prompt",
    "translation_provider", "openai_key", "openai_base_url", "gpt_model", "google_key", "google_base_url",
    "gemini_model", "history_size", "translation_timeout", "translation_max_parallel", "processing_proxy",
    "use_json_result", "retry_if_translation_fails", "show_timestamps", "hide_transcription", "output_file",
    "output_proxy", "cqhttp_url", "cqhttp_token", "discord_hook", "telegram_token", "telegram_chat_id", "overall_proxy",
    "debug_mode", "extra_cli_args"
]


def get_preset_list():
    """Get list of all presets: bundled 'default' + user presets."""
    presets = ["default"]  # Always include bundled default
    if os.path.exists(USER_PRESETS_DIR):
        user_presets = [os.path.splitext(f)[0] for f in os.listdir(USER_PRESETS_DIR) if f.endswith(".json")]
        presets.extend(sorted(user_presets))
    return presets


def load_preset_data(preset_name):
    """Load preset data. 'default' loads from bundled file, others from user directory."""
    if not preset_name:
        return None
    try:
        if preset_name == "default":
            print(f"Loading bundled preset from: {BUNDLED_DEFAULT_PATH}")
            with open(BUNDLED_DEFAULT_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        else:
            filename = preset_name if preset_name.endswith(".json") else preset_name + ".json"
            path = os.path.join(USER_PRESETS_DIR, filename)
            print(f"Loading user preset from: {path}")
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        print(f"Error loading preset: {e}")
        return None


# Load default values from bundled default.json
DEFAULT_VALUES = load_preset_data("default") or {}


def load_settings():
    """Load global settings from settings.json."""
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading settings: {e}")
    return {}


def save_settings(data):
    """Save global settings to settings.json."""
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving settings: {e}")


SYSTEM_SETTINGS = load_settings()


def get_default(key, fallback=None):
    val = DEFAULT_VALUES.get(key, fallback)
    # Override with system setting for global keys
    if key == "ui_language":
        if UI_LANGUAGE_OVERRIDE is not None:
            val = UI_LANGUAGE_OVERRIDE
        elif "ui_language" in SYSTEM_SETTINGS:
            val = SYSTEM_SETTINGS["ui_language"]
    return val


def is_default_value(key, value):
    """Check if a value equals the bundled default, so presets / localStorage only persist real changes and
    untouched fields can pick up new defaults after an upgrade."""
    default_val = get_default(key)
    if isinstance(default_val, list):
        if isinstance(value, list):
            return value == default_val
        default_val = ",".join(default_val)
    if value == default_val:
        return True
    try:
        return float(value) == float(default_val)
    except (TypeError, ValueError):
        return False


i18n = I18n(get_default("ui_language", "en"))


def save_preset_data(preset_name, data):
    """Save preset to user presets directory. Cannot overwrite bundled 'default'."""
    if not preset_name:
        return False
    if preset_name == "default" or preset_name == "default.json":
        return False  # Cannot overwrite bundled default
    filename = preset_name if preset_name.endswith(".json") else preset_name + ".json"
    path = os.path.join(USER_PRESETS_DIR, filename)
    try:
        print(f"Saving preset to: {path}")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        return True
    except Exception:
        return False


def delete_preset_data(preset_name):
    """Delete a user preset file. Returns True if successful, False otherwise."""
    if not preset_name:
        return False
    if preset_name == "default" or preset_name == "default.json":
        return False  # Cannot delete bundled default
    filename = preset_name if preset_name.endswith(".json") else preset_name + ".json"
    try:
        path = os.path.join(USER_PRESETS_DIR, filename)
        if os.path.exists(path):
            print(f"Deleting preset: {path}")
            os.remove(path)
            return True
        return False
    except Exception:
        return False


def cleanup():
    global process, is_running
    if process and process.poll() is None:
        print("Terminating subprocess...")
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
    is_running = False


atexit.register(cleanup)


def signal_handler(sig, frame):
    cleanup()
    sys.exit(0)


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


def build_translator_command(
        *,  # Enforce keyword-only arguments
        input_type,
        url,
        device_rec_interval,
        audio_source,
        file_path,
        input_format,
        input_cookies,
        input_proxy,
        whisper_backend,
        openai_transcription_api_key,
        openai_transcription_base_url,
        gemini_transcription_api_key,
        gemini_transcription_base_url,
        model_size,
        language,
        openai_transcription_model,
        gemini_transcription_model,
        hf_model_name,
        vad_threshold,
        min_audio_len,
        max_audio_len,
        target_audio_len,
        silence_threshold,
        dynamic_vad_threshold,
        dynamic_no_speech_threshold,
        prefix_retention_len,
        filter_emoji,
        filter_repetition,
        filter_language_based,
        transcription_context,
        transcription_keywords,
        transcription_timeout,
        transcription_max_parallel,
        translation_prompt,
        translation_provider,
        openai_key,
        openai_base_url,
        gpt_model,
        google_key,
        google_base_url,
        gemini_model,
        history_size,
        translation_timeout,
        translation_max_parallel,
        processing_proxy,
        use_json_result,
        retry_if_translation_fails,
        show_timestamps,
        hide_transcription,
        output_file,
        output_proxy,
        cqhttp_url,
        cqhttp_token,
        discord_hook,
        telegram_token,
        telegram_chat_id,
        overall_proxy,
        debug_mode=None,
        extra_cli_args=None):
    cmd = [sys.executable, "-u", "-m", "stream_translator_gpt"]

    def add_arg(flag, value, default_key=None):
        """Helper to append arg if value differs from default (loaded from default.json)."""
        if value is None:
            return

        str_val = str(value)
        if default_key:
            default_val = get_default(default_key)
            # Handle special case for language 'auto' which CLI treats same as omitted
            if default_key == "language" and str_val == "auto":
                return

            # Handle list to string conversion for defaults (e.g. whisper_filters)
            if isinstance(default_val, list):
                default_str = ",".join(default_val)
                if str_val == default_str:
                    return

            if str(default_val) == str_val:
                return

            # Handle numeric mismatch (e.g. "30" vs "30.0")
            try:
                if float(str(default_val)) == float(str_val):
                    return
            except (ValueError, TypeError):
                pass

        cmd.extend([flag, str_val])

    # --- Input ---
    target_url = ""
    if input_type == "URL":
        if not url:
            return None, "Error: URL is required.\n"
        target_url = url
    elif input_type == "Device":
        target_url = "device"
        add_arg("--device-recording-interval", device_rec_interval, "device_rec_interval")
        if audio_source == "Input Audio":
            cmd.append("--mic")
    elif input_type == "File":
        if not file_path:
            return None, "Error: File path is required.\n"
        target_url = file_path

    cmd.append(target_url)

    if input_type == "URL":
        if input_format:
            add_arg("--format", input_format, "input_format")
        if input_cookies:
            cmd.extend(["--cookies", input_cookies])
        if input_proxy:
            cmd.extend(["--input-proxy", input_proxy])

    # --- Audio Slicing ---
    add_arg("--vad-threshold", vad_threshold, "vad_threshold")
    if not dynamic_vad_threshold:
        cmd.append("--no-dynamic-vad-threshold")

    add_arg("--min-audio-length", min_audio_len, "min_audio_len")
    add_arg("--max-audio-length", max_audio_len, "max_audio_len")
    add_arg("--target-audio-length", target_audio_len, "target_audio_len")
    add_arg("--continuous-no-speech-threshold", silence_threshold, "silence_threshold")
    add_arg("--prefix-retention-length", prefix_retention_len, "prefix_retention_len")
    if not dynamic_no_speech_threshold:
        cmd.append("--no-dynamic-no-speech-threshold")

    # --- Transcription ---
    if whisper_backend == "OpenAI Transcription API":
        if openai_key:
            cmd.extend(["--openai-api-key", openai_key])
        if openai_base_url:
            cmd.extend(["--openai-base-url", openai_base_url])
        if openai_transcription_api_key:
            cmd.extend(["--openai-transcription-api-key", openai_transcription_api_key])
        if openai_transcription_base_url:
            cmd.extend(["--openai-transcription-base-url", openai_transcription_base_url])
    elif whisper_backend == "Gemini Transcription API":
        if google_key and translation_provider != "GPT":
            cmd.extend(["--google-api-key", google_key])
        if google_base_url and translation_provider != "GPT":
            cmd.extend(["--google-base-url", google_base_url])
        if gemini_transcription_api_key:
            cmd.extend(["--gemini-transcription-api-key", gemini_transcription_api_key])
        if gemini_transcription_base_url:
            cmd.extend(["--gemini-transcription-base-url", gemini_transcription_base_url])

    if whisper_backend == "Faster-Whisper":
        cmd.append("--use-faster-whisper")
    elif whisper_backend == "Simul-Streaming":
        cmd.append("--use-simul-streaming")
    elif whisper_backend == "Faster-Whisper & Simul-Streaming":
        cmd.append("--use-faster-whisper")
        cmd.append("--use-simul-streaming")
    elif whisper_backend == "HuggingFace ASR":
        cmd.append("--use-hf-asr")
    elif whisper_backend == "OpenAI Transcription API":
        cmd.append("--use-openai-transcription-api")
        add_arg("--openai-transcription-model", openai_transcription_model, "openai_transcription_model")
    elif whisper_backend == "Gemini Transcription API":
        cmd.append("--use-gemini-transcription-api")
        add_arg("--gemini-transcription-model", gemini_transcription_model, "gemini_transcription_model")

    if whisper_backend == "HuggingFace ASR":
        add_arg("--model", hf_model_name)
    else:
        add_arg("--model", model_size, "model_size")
    add_arg("--language", language, "language")
    if transcription_context:
        cmd.append("--transcription-context")

    transcription_filters = []
    if filter_emoji:
        transcription_filters.append("emoji_filter")
    if filter_repetition:
        transcription_filters.append("repetition_filter")

    if transcription_filters:
        add_arg("--transcription-filters", ",".join(transcription_filters), "transcription_filters")

    if not filter_language_based:
        cmd.append("--no-language-based-filter")

    add_arg("--transcription-keywords", transcription_keywords, "transcription_keywords")

    if whisper_backend in ("OpenAI Transcription API", "Gemini Transcription API"):
        add_arg("--transcription-timeout", int(transcription_timeout), "transcription_timeout")
        add_arg("--transcription-max-parallel", int(transcription_max_parallel), "transcription_max_parallel")

    # --- Translation ---
    if translation_provider != "None":
        cmd.extend(["--translation-prompt", translation_prompt])

        if translation_provider == "GPT":
            if openai_key and whisper_backend != "OpenAI Transcription API":
                cmd.extend(["--openai-api-key", openai_key])
            if openai_base_url and whisper_backend != "OpenAI Transcription API":
                cmd.extend(["--openai-base-url", openai_base_url])
            add_arg("--gpt-model", gpt_model, "gpt_model")
        elif translation_provider == "Gemini":
            if google_key and whisper_backend != "Gemini Transcription API":
                cmd.extend(["--google-api-key", google_key])
            if google_base_url and whisper_backend != "Gemini Transcription API":
                cmd.extend(["--google-base-url", google_base_url])
            add_arg("--gemini-model", gemini_model, "gemini_model")

        add_arg("--translation-history-size", int(history_size), "history_size")
        add_arg("--translation-timeout", int(translation_timeout), "translation_timeout")
        add_arg("--translation-max-parallel", int(translation_max_parallel), "translation_max_parallel")

        if use_json_result:
            cmd.append("--use-json-result")
        if retry_if_translation_fails:
            cmd.append("--retry-if-translation-fails")

    if processing_proxy:
        cmd.extend(["--processing-proxy", processing_proxy])

    # --- Output ---
    if show_timestamps:
        cmd.append("--output-timestamps")
    if hide_transcription:
        cmd.append("--no-show-transcribe-result")
    if output_file:
        cmd.extend(["--output-file-path", output_file])
    if output_proxy:
        cmd.extend(["--output-proxy", output_proxy])
    if discord_hook:
        cmd.extend(["--discord-webhook-url", discord_hook])
    if telegram_token and telegram_chat_id:
        cmd.extend(["--telegram-token", telegram_token])
        cmd.extend(["--telegram-chat-id", str(telegram_chat_id)])
    if cqhttp_url:
        cmd.extend(["--cqhttp-url", cqhttp_url])
        if cqhttp_token:
            cmd.extend(["--cqhttp-token", cqhttp_token])

    # --- Overall ---
    if overall_proxy:
        cmd.extend(["--proxy", overall_proxy])

    if debug_mode:
        selected = set(debug_mode)
        ordered = [m for m in DEBUG_MODULES if m in selected]
        if len(ordered) == len(DEBUG_MODULES):
            cmd.extend(["--debug-mode", "all"])
        elif ordered:
            cmd.extend(["--debug-mode", ",".join(ordered)])

    # --- Extra CLI Args ---
    if extra_cli_args and extra_cli_args.strip():
        try:
            extra_args = shlex.split(extra_cli_args.strip())
            cmd.extend(extra_args)
        except ValueError as e:
            return None, f"Error parsing extra CLI arguments: {e}\n"

    return cmd, None


def get_subprocess_env():
    """
    Prepare environment with project root in PYTHONPATH to ensure the child process
    can attempt to find the 'stream_translator_gpt' package even if not installed.
    """
    env = os.environ.copy()
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)

    # Check if we are likely in the source tree (parent has the package)
    if os.path.isdir(os.path.join(project_root, "stream_translator_gpt")):
        # Append project_root to PYTHONPATH
        env["PYTHONPATH"] = project_root + os.pathsep + env.get("PYTHONPATH", "")
    return env


def run_translator(
        # Input
        input_type,
        url,
        device_rec_interval,
        audio_source,
        file_path,
        input_format,
        input_cookies,
        input_proxy,
        # Transcription
        whisper_backend,
        openai_transcription_api_key,
        openai_transcription_base_url,
        gemini_transcription_api_key,
        gemini_transcription_base_url,
        model_size,
        language,
        openai_transcription_model,
        gemini_transcription_model,
        hf_model_name,
        vad_threshold,
        min_audio_len,
        max_audio_len,
        target_audio_len,
        silence_threshold,
        dynamic_vad_threshold,
        dynamic_no_speech_threshold,
        prefix_retention_len,
        filter_emoji,
        filter_repetition,
        filter_language_based,
        transcription_context,
        transcription_keywords,
        transcription_timeout,
        transcription_max_parallel,
        # Translation
        translation_prompt,
        translation_provider,
        openai_key,
        openai_base_url,
        gpt_model,
        google_key,
        google_base_url,
        gemini_model,
        history_size,
        translation_timeout,
        translation_max_parallel,
        processing_proxy,
        use_json_result,
        retry_if_translation_fails,
        # Output
        show_timestamps,
        hide_transcription,
        output_file,
        output_proxy,
        cqhttp_url,
        cqhttp_token,
        discord_hook,
        telegram_token,
        telegram_chat_id,
        # Overall
        overall_proxy,
        debug_mode,
        extra_cli_args):
    global process, is_running

    if is_running:
        yield "Process is already running. Please stop it first.\n"
        return

    # --- Validation ---
    if translation_provider == "GPT" and not openai_key:
        yield "Error: OpenAI API Key is required for GPT Translation.\nPlease enter your key in the Translation tab.\n"
        return
    if translation_provider == "Gemini" and not google_key:
        yield "Error: Google API Key is required for Gemini Translation.\nPlease enter your key in the Translation tab.\n"
        return
    if whisper_backend == "OpenAI Transcription API" and not (openai_key or openai_transcription_api_key):
        yield "Error: OpenAI API Key is required for OpenAI Transcription.\nPlease enter it in the Transcription or " \
              "Translation tab.\n"
        return
    if whisper_backend == "Gemini Transcription API":
        if translation_provider == "GPT" and not gemini_transcription_api_key:
            yield ("Error: Gemini Transcription API Key is required when using Gemini Transcription with GPT "
                   "Translation.\nPlease enter it in the Transcription tab.\n")
            return
        if not (google_key or gemini_transcription_api_key):
            yield ("Error: Google API Key is required for Gemini Transcription.\nPlease enter it in the Transcription "
                   "or Translation tab.\n")
            return

    # --- Logic Enforcements ---
    # CLI prioritizes Gemini if google_key is present. If user explicitly selected GPT,
    # we must ensure google_key is NOT passed to avoid accidental switch.
    if translation_provider == "GPT":
        google_key = None
        google_base_url = None

    # Construct command
    cmd, error = build_translator_command(input_type=input_type,
                                          url=url,
                                          device_rec_interval=device_rec_interval,
                                          audio_source=audio_source,
                                          file_path=file_path,
                                          input_format=input_format,
                                          input_cookies=input_cookies,
                                          input_proxy=input_proxy,
                                          whisper_backend=whisper_backend,
                                          openai_transcription_api_key=openai_transcription_api_key,
                                          openai_transcription_base_url=openai_transcription_base_url,
                                          gemini_transcription_api_key=gemini_transcription_api_key,
                                          gemini_transcription_base_url=gemini_transcription_base_url,
                                          model_size=model_size,
                                          language=language,
                                          openai_transcription_model=openai_transcription_model,
                                          gemini_transcription_model=gemini_transcription_model,
                                          hf_model_name=hf_model_name,
                                          vad_threshold=vad_threshold,
                                          min_audio_len=min_audio_len,
                                          max_audio_len=max_audio_len,
                                          target_audio_len=target_audio_len,
                                          silence_threshold=silence_threshold,
                                          dynamic_vad_threshold=dynamic_vad_threshold,
                                          dynamic_no_speech_threshold=dynamic_no_speech_threshold,
                                          prefix_retention_len=prefix_retention_len,
                                          filter_emoji=filter_emoji,
                                          filter_repetition=filter_repetition,
                                          filter_language_based=filter_language_based,
                                          transcription_context=transcription_context,
                                          transcription_keywords=transcription_keywords,
                                          transcription_timeout=transcription_timeout,
                                          transcription_max_parallel=transcription_max_parallel,
                                          translation_prompt=translation_prompt,
                                          translation_provider=translation_provider,
                                          openai_key=openai_key,
                                          openai_base_url=openai_base_url,
                                          gpt_model=gpt_model,
                                          google_key=google_key,
                                          google_base_url=google_base_url,
                                          gemini_model=gemini_model,
                                          history_size=history_size,
                                          translation_timeout=translation_timeout,
                                          translation_max_parallel=translation_max_parallel,
                                          processing_proxy=processing_proxy,
                                          use_json_result=use_json_result,
                                          retry_if_translation_fails=retry_if_translation_fails,
                                          show_timestamps=show_timestamps,
                                          hide_transcription=hide_transcription,
                                          output_file=output_file,
                                          output_proxy=output_proxy,
                                          cqhttp_url=cqhttp_url,
                                          cqhttp_token=cqhttp_token,
                                          discord_hook=discord_hook,
                                          telegram_token=telegram_token,
                                          telegram_chat_id=telegram_chat_id,
                                          overall_proxy=overall_proxy,
                                          debug_mode=debug_mode,
                                          extra_cli_args=extra_cli_args)

    if error:
        yield error
        return
    # Start Process
    is_running = True
    start_msg = f"Running command: {subprocess.list2cmdline(cmd)}\n\n"
    log_history = [start_msg]
    yield start_msg

    try:
        process = subprocess.Popen(cmd,
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT,
                                   text=True,
                                   bufsize=1,
                                   env=get_subprocess_env(),
                                   creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)

        # Read output in a non-blocking way for the generator
        while True:
            line = process.stdout.readline()
            if not line and process.poll() is not None:
                break
            if line:
                # Strip ANSI escape codes
                line = re.sub(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])', '', line)
                log_history.append(line)
                yield "".join(log_history)

        rc = process.poll()
        log_history.append(f"\nProcess exited with return code {rc}\n")
        yield "".join(log_history)

    except Exception as e:
        yield f"\nException occurred: {str(e)}\n"
    finally:
        is_running = False
        process = None


def stop_translator():
    global process, is_running
    if process and is_running:
        process.terminate()
        # On Windows terminate might not look nice for console apps, but this is a python script
        return "Sending termination signal..."
    return "No running process to stop."


def run_list_formats(url, cookies, input_proxy):
    if not url:
        return "Error: URL is required to list formats."

    cmd = [sys.executable, "-m", "stream_translator_gpt", url, "--list-format"]
    if cookies:
        cmd.extend(["--cookies", cookies])
    if input_proxy:
        cmd.extend(["--input-proxy", input_proxy])

    try:
        # This might take a while, so UI might freeze slightly, but it's okay for a button click
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, env=get_subprocess_env())
        return result.stdout
    except subprocess.CalledProcessError as e:
        return f"Error listing formats:\n{e.stderr}"
    except Exception as e:
        return f"Error: {str(e)}"


# --- UI Setup ---

with gr.Blocks() as demo:
    gr.Markdown(
        f"<h1>Stream Translator GPT WebUI <small style='font-weight: normal; color: gray;'>{__version__}</small></h1>")

    with gr.Tabs():
        with gr.Tab(i18n.get("input")):
            input_type = gr.Radio(choices=[(i18n.get("url_option"), "URL"), (i18n.get("device_option"), "Device"),
                                           (i18n.get("file_option"), "File")],
                                  label=i18n.get("input_source"),
                                  value=get_default("input_type"))

            with gr.Group(visible=True) as url_group:
                input_url = gr.Textbox(label=i18n.get("stream_url"), placeholder=i18n.get("stream_url_ph"))
                with gr.Row():
                    input_format = gr.Textbox(label=i18n.get("stream_format"),
                                              value=get_default("input_format"),
                                              placeholder=i18n.get("stream_format_ph"),
                                              scale=3)
                    list_format_btn = gr.Button(i18n.get("list_available_formats"), scale=1)
                input_cookies = gr.File(label=i18n.get("cookies_file"), type="filepath", file_count="single")
                input_proxy = gr.Textbox(label=i18n.get("input_proxy"), placeholder=i18n.get("input_proxy_ph"))

            with gr.Group(visible=False) as device_group:
                with gr.Row():
                    audio_source = gr.Radio(choices=[(i18n.get("audio_input_option"), "Input Audio"),
                                                     (i18n.get("audio_output_option"), "Output Audio")],
                                            value=get_default("audio_source", "Output Audio"),
                                            label=i18n.get("audio_source"),
                                            interactive=True,
                                            scale=1)
                    device_rec_interval = gr.Slider(0.1,
                                                    5.0,
                                                    value=get_default("device_rec_interval"),
                                                    label=i18n.get("recording_interval"),
                                                    info=i18n.get("recording_interval_info"),
                                                    scale=1)

            with gr.Group(visible=False) as file_group:
                input_file = gr.File(label=i18n.get("local_file_path"), type="filepath", file_count="single")

        with gr.Tab(i18n.get("audio_slicing")):
            with gr.Group():
                vad_threshold = gr.Slider(0.0, 1.0, value=get_default("vad_threshold"), label=i18n.get("vad_threshold"))
                dynamic_vad_threshold = gr.Checkbox(label=i18n.get("dynamic_vad_threshold"),
                                                    value=get_default("dynamic_vad_threshold"))

            with gr.Group():
                with gr.Row():
                    target_audio_len = gr.Slider(1.0,
                                                 30.0,
                                                 value=get_default("target_audio_len"),
                                                 label=i18n.get("target_audio_length"))
                    min_audio_len = gr.Slider(0.1,
                                              10.0,
                                              value=get_default("min_audio_len"),
                                              label=i18n.get("min_audio_length"))
                    max_audio_len = gr.Slider(5.0,
                                              60.0,
                                              value=get_default("max_audio_len"),
                                              label=i18n.get("max_audio_length"))

                with gr.Row():
                    silence_threshold = gr.Slider(0.0,
                                                  3.0,
                                                  value=get_default("silence_threshold"),
                                                  label=i18n.get("continuous_silence_threshold"))
                    prefix_retention_len = gr.Slider(0.0,
                                                     3.0,
                                                     value=get_default("prefix_retention_len"),
                                                     label=i18n.get("prefix_retention_length"))
                dynamic_no_speech_threshold = gr.Checkbox(label=i18n.get("dynamic_no_speech_threshold"),
                                                          value=get_default("dynamic_no_speech_threshold"))

        with gr.Tab(i18n.get("transcription")):
            whisper_backend = gr.Radio(choices=[
                ("Whisper", "Whisper"), ("Faster-Whisper", "Faster-Whisper"), ("Simul-Streaming", "Simul-Streaming"),
                ("Faster-Whisper & Simul-Streaming", "Faster-Whisper & Simul-Streaming"),
                ("HuggingFace ASR", "HuggingFace ASR"),
                (i18n.get("openai_transcription_api_option"), "OpenAI Transcription API"),
                (i18n.get("gemini_transcription_api_option"), "Gemini Transcription API")
            ],
                                       label=i18n.get("transcription_type"),
                                       value=get_default("whisper_backend"))

            with gr.Group(visible=False) as openai_transcription_group:
                with gr.Row():
                    openai_transcription_api_key = gr.Textbox(label=i18n.get("openai_transcription_api_key"),
                                                              placeholder=i18n.get("openai_transcription_api_key_ph"),
                                                              value=get_default("openai_transcription_api_key"),
                                                              elem_id="openai-key-transcription")
                    openai_transcription_base_url = gr.Textbox(label=i18n.get("openai_transcription_base_url"),
                                                               placeholder=i18n.get("openai_transcription_base_url_ph"),
                                                               value=get_default("openai_transcription_base_url"),
                                                               elem_id="openai-base-url-transcription")
            with gr.Group(visible=False) as gemini_transcription_group:
                with gr.Row():
                    gemini_transcription_api_key = gr.Textbox(label=i18n.get("gemini_transcription_api_key"),
                                                              placeholder=i18n.get("gemini_transcription_api_key_ph"),
                                                              value=get_default("gemini_transcription_api_key"),
                                                              elem_id="gemini-key-transcription")
                    gemini_transcription_base_url = gr.Textbox(label=i18n.get("gemini_transcription_base_url"),
                                                               placeholder=i18n.get("gemini_transcription_base_url_ph"),
                                                               value=get_default("gemini_transcription_base_url"),
                                                               elem_id="gemini-base-url-transcription")
            with gr.Row():
                # Start hidden so Gradio 6's deferred tab rendering does not force it visible on tab switches.
                model_size = gr.Dropdown([
                    "tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "medium.en", "large",
                    "large-v1", "large-v2", "large-v3", "turbo"
                ],
                                         label=i18n.get("model_size"),
                                         value=get_default("model_size"),
                                         visible=False,
                                         allow_custom_value=True)
                openai_transcription_model = gr.Dropdown(
                    ["gpt-transcribe", "gpt-4o-mini-transcribe", "gpt-4o-transcribe", "whisper-1"],
                    label=i18n.get("openai_transcription_model"),
                    value=get_default("openai_transcription_model"),
                    visible=False,
                    allow_custom_value=True)
                gemini_transcription_model = gr.Dropdown(["gemini-transcribe-1", "gemini-3.5-transcribe"],
                                                         label=i18n.get("gemini_transcription_model"),
                                                         value=get_default("gemini_transcription_model"),
                                                         visible=False,
                                                         allow_custom_value=True)
                hf_model_name = gr.Textbox(label=i18n.get("hf_model_name"),
                                           placeholder=i18n.get("hf_model_name_ph"),
                                           visible=False,
                                           value=get_default("hf_model_name"))
                language = gr.Dropdown(
                    [
                        "auto", "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs",
                        "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "ha", "haw",
                        "he", "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn", "ko",
                        "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne",
                        "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk", "sl", "sn",
                        "so", "sq", "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur",
                        "uz", "vi", "yi", "yo", "zh"
                    ],
                    label=i18n.get("language"),
                    value=get_default("language"),
                    allow_custom_value=True,
                    info="[Available Languages](https://github.com/openai/whisper#available-models-and-languages)")
            transcription_keywords = gr.Textbox(label=i18n.get("transcription_keywords"),
                                                value=get_default("transcription_keywords"),
                                                placeholder=i18n.get("transcription_keywords_ph"))
            transcription_context = gr.Checkbox(label=i18n.get("transcription_context"),
                                                value=get_default("transcription_context"))

            with gr.Group(visible=False) as remote_transcription_options_group:
                with gr.Row():
                    transcription_timeout = gr.Number(value=get_default("transcription_timeout"),
                                                      minimum=0,
                                                      precision=0,
                                                      label=i18n.get("timeout"))
                    transcription_max_parallel = gr.Number(value=get_default("transcription_max_parallel"),
                                                           minimum=1,
                                                           precision=0,
                                                           label=i18n.get("max_parallel"))

            with gr.Accordion(i18n.get("filters"), open=False):
                filter_emoji = gr.Checkbox(label="Emoji Filter", value=get_default("filter_emoji"))
                filter_repetition = gr.Checkbox(label="Repetition Filter", value=get_default("filter_repetition"))
                filter_language_based = gr.Checkbox(label=i18n.get("language_based_filter"),
                                                    value=get_default("filter_language_based"))

            processing_proxy_trans = gr.Textbox(label=i18n.get("processing_proxy"),
                                                placeholder=i18n.get("processing_proxy_ph"))

        with gr.Tab(i18n.get("translation")):
            translation_provider = gr.Radio(choices=[(i18n.get("none_option"), "None"), ("GPT", "GPT"),
                                                     ("Gemini", "Gemini")],
                                            label=i18n.get("llm_provider"),
                                            value=get_default("translation_provider"))

            with gr.Group(visible=False) as common_translation_group:
                with gr.Group(visible=False) as gpt_group:
                    with gr.Row():
                        openai_key = gr.Textbox(label=i18n.get("openai_api_key"),
                                                placeholder=i18n.get("openai_api_key_ph"),
                                                elem_id="openai-key-translation")
                        openai_base_url = gr.Textbox(label=i18n.get("gpt_base_url"),
                                                     placeholder=i18n.get("gpt_base_url_ph"),
                                                     elem_id="openai-base-url-translation")

                    gpt_model = gr.Dropdown(["gpt-6-luna", "gpt-6.1-terra"],
                                            label=i18n.get("gpt_model"),
                                            value=get_default("gpt_model"),
                                            allow_custom_value=True)

                with gr.Group(visible=False) as gemini_group:
                    with gr.Row():
                        google_key = gr.Textbox(label=i18n.get("google_api_key"),
                                                placeholder=i18n.get("google_api_key_ph"),
                                                elem_id="google-key-translation")
                        google_base_url = gr.Textbox(label=i18n.get("gemini_base_url"),
                                                     placeholder=i18n.get("gemini_base_url_ph"),
                                                     elem_id="google-base-url-translation")

                    gemini_model = gr.Dropdown(["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-helium"],
                                               label=i18n.get("gemini_model"),
                                               value=get_default("gemini_model"),
                                               allow_custom_value=True)

                translation_prompt = gr.Textbox(label=i18n.get("translation_prompt"),
                                                value=get_default("translation_prompt"),
                                                lines=2,
                                                placeholder=i18n.get("translation_prompt_ph"))

                with gr.Row():
                    history_size = gr.Slider(0,
                                             10,
                                             value=get_default("history_size"),
                                             step=1,
                                             label=i18n.get("history_size"))
                    translation_timeout = gr.Number(value=get_default("translation_timeout"),
                                                    minimum=0,
                                                    precision=0,
                                                    label=i18n.get("timeout"))
                    translation_max_parallel = gr.Number(value=get_default("translation_max_parallel"),
                                                         minimum=1,
                                                         precision=0,
                                                         label=i18n.get("max_parallel"))

                use_json_result = gr.Checkbox(label=i18n.get("use_json_result"), value=get_default("use_json_result"))
                retry_if_translation_fails = gr.Checkbox(label=i18n.get("retry_on_failure"),
                                                         value=get_default("retry_if_translation_fails"))

                with gr.Group():
                    processing_proxy = gr.Textbox(label=i18n.get("processing_proxy"),
                                                  placeholder=i18n.get("processing_proxy_ph"),
                                                  elem_id="processing-proxy-translation")

        with gr.Tab(i18n.get("output")):
            with gr.Row():
                show_timestamps = gr.Checkbox(label=i18n.get("output_timestamps"), value=get_default("show_timestamps"))
                hide_transcription = gr.Checkbox(label=i18n.get("hide_transcription_result"),
                                                 value=get_default("hide_transcription"))

            with gr.Group():
                output_file = gr.Textbox(label=i18n.get("save_to_file_path"),
                                         placeholder=i18n.get("save_to_file_path_ph"))

            with gr.Group():
                discord_hook = gr.Textbox(label=i18n.get("discord_webhook_url"),
                                          placeholder=i18n.get("discord_webhook_url_ph"))

            with gr.Group():
                telegram_token = gr.Textbox(label=i18n.get("telegram_token"), placeholder=i18n.get("telegram_token_ph"))
                telegram_chat_id = gr.Textbox(label=i18n.get("telegram_chat_id"),
                                              placeholder=i18n.get("telegram_chat_id_ph"))

            with gr.Group():
                cqhttp_url = gr.Textbox(label=i18n.get("cqhttp_url"), placeholder=i18n.get("cqhttp_url_ph"))
                cqhttp_token = gr.Textbox(label=i18n.get("cqhttp_token"), placeholder=i18n.get("cqhttp_token_ph"))

            with gr.Group():
                output_proxy = gr.Textbox(label=i18n.get("output_proxy"), placeholder=i18n.get("output_proxy_ph"))

        with gr.Tab(i18n.get("overall")):

            overall_proxy = gr.Textbox(label=i18n.get("overall_proxy"), placeholder=i18n.get("overall_proxy_ph"))

            debug_mode = gr.CheckboxGroup(
                choices=[
                    (i18n.get("debug_filter"), "filter"),
                    (i18n.get("debug_usage"), "usage"),
                    (i18n.get("debug_llm"), "llm"),
                    (i18n.get("debug_asr"), "asr"),
                    (i18n.get("debug_slicer"), "slicer"),
                ],
                value=get_default("debug_mode", []),
                label=i18n.get("debug_mode"),
                info=i18n.get("debug_mode_info"),
            )

            extra_cli_args = gr.Textbox(label=i18n.get("extra_cli_args"),
                                        placeholder=i18n.get("extra_cli_args_ph"),
                                        lines=2)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("<br>")

            start_btn = gr.Button(i18n.get("run"), variant="primary")
            stop_btn = gr.Button(i18n.get("stop"), variant="stop")

            gr.Markdown("<br>")
            gr.Markdown("<br>")

            with gr.Group():
                preset_select = gr.Dropdown(choices=get_preset_list(), label=i18n.get("preset"))
                with gr.Row():
                    load_preset_btn = gr.Button(i18n.get("load"))
                    delete_preset_btn = gr.Button(i18n.get("delete"), variant="stop")

                preset_name_input = gr.Textbox(placeholder=i18n.get("name"), show_label=False)
                save_preset_btn = gr.Button(i18n.get("save"))

            gr.Markdown("<br>")
            gr.Markdown("<br>")

            ui_language = gr.Dropdown(choices=["en", "zh", "ja"],
                                      label=i18n.get("ui_language"),
                                      value=get_default("ui_language", "en"),
                                      info=i18n.get("restart_hint"),
                                      interactive=True)

        with gr.Column(scale=4):
            output_box = gr.Textbox(label=i18n.get("output_log"),
                                    lines=40,
                                    autoscroll=False,
                                    interactive=False,
                                    elem_id="output_log")

    # --- Logic connection ---

    # Input Type Visibility
    def update_input_visibility(choice):
        return {
            url_group: gr.update(visible=(choice == "URL")),
            device_group: gr.update(visible=(choice == "Device")),
            file_group: gr.update(visible=(choice == "File")),
        }

    input_type.change(update_input_visibility, input_type, [url_group, device_group, file_group])

    # Whisper Backend Visibility
    def update_backend_visibility(choice):
        openai_visible = (choice == "OpenAI Transcription API")
        gemini_visible = (choice == "Gemini Transcription API")
        hf_visible = (choice == "HuggingFace ASR")
        return {
            openai_transcription_model: gr.update(visible=openai_visible),
            gemini_transcription_model: gr.update(visible=gemini_visible),
            model_size: gr.update(visible=not openai_visible and not gemini_visible and not hf_visible),
            openai_transcription_group: gr.update(visible=openai_visible),
            gemini_transcription_group: gr.update(visible=gemini_visible),
            remote_transcription_options_group: gr.update(visible=openai_visible or gemini_visible),
            hf_model_name: gr.update(visible=hf_visible),
        }

    backend_visibility_outputs = [
        openai_transcription_model, gemini_transcription_model, model_size, openai_transcription_group,
        gemini_transcription_group, remote_transcription_options_group, hf_model_name
    ]
    whisper_backend.change(update_backend_visibility, whisper_backend, backend_visibility_outputs)

    # Translation Visibility
    def update_translation_visibility(choice):
        return {
            common_translation_group: gr.update(visible=(choice != "None")),
            gpt_group: gr.update(visible=(choice == "GPT")),
            gemini_group: gr.update(visible=(choice == "Gemini"))
        }

    translation_provider.change(update_translation_visibility, translation_provider,
                                [common_translation_group, gpt_group, gemini_group])

    # UI Language Change
    current_ui_lang = get_default("ui_language", "en")
    confirm_msg = i18n.get("restart_confirmation")
    exit_msg = i18n.get("program_exited")

    js_lang_change = f"""
    (new_val) => {{
        const current = "{current_ui_lang}";
        if (new_val === current) return new_val;
        
        let ok = confirm("{confirm_msg}");
        if (ok) {{
            setTimeout(() => {{
                window.close();
                document.body.innerHTML = "<div style='color:white; background:black; height:100vh; display:flex; flex-direction:column; justify-content:center; align-items:center; font-family:sans-serif;'><h1>" + "{exit_msg}" + "</h1></div>";
            }}, 200);
            return new_val;
        }} else {{
            return current;
        }}
    }}
    """

    def on_language_change(lang):
        if lang == current_ui_lang:
            return gr.update(value=current_ui_lang)
        SYSTEM_SETTINGS["ui_language"] = lang
        save_settings(SYSTEM_SETTINGS)
        print(f"Language changed to {lang}. Exiting...")

        def kill():
            time.sleep(0.5)
            os._exit(0)

        threading.Thread(target=kill).start()
        return gr.update(value=lang)

    ui_language.change(on_language_change, inputs=[ui_language], outputs=[ui_language], js=js_lang_change)

    # Start Action
    # Read text inputs from the DOM immediately before submitting. This avoids a
    # blur/change event racing the first click after a value was entered.
    dom_sync_fields = [
        [INPUT_KEYS.index("openai_transcription_api_key"), "openai-key-transcription"],
        [INPUT_KEYS.index("openai_transcription_base_url"), "openai-base-url-transcription"],
        [INPUT_KEYS.index("gemini_transcription_api_key"), "gemini-key-transcription"],
        [INPUT_KEYS.index("gemini_transcription_base_url"), "gemini-base-url-transcription"],
        [INPUT_KEYS.index("openai_key"), "openai-key-translation"],
        [INPUT_KEYS.index("openai_base_url"), "openai-base-url-translation"],
        [INPUT_KEYS.index("google_key"), "google-key-translation"],
        [INPUT_KEYS.index("google_base_url"), "google-base-url-translation"],
        [INPUT_KEYS.index("processing_proxy"), "processing-proxy-translation"],
    ]
    js_start = f"""
    (...args) => {{
        const currentValues = {json.dumps(dom_sync_fields)};
        for (const [index, id] of currentValues) {{
            const input = document.querySelector(`#${{id}} input, #${{id}} textarea`);
            if (input) args[index] = input.value;
        }}
        return args;
    }}
    """

    start_btn.click(
        run_translator,
        inputs=[
            input_type, input_url, device_rec_interval, audio_source, input_file, input_format, input_cookies,
            input_proxy, whisper_backend, openai_transcription_api_key, openai_transcription_base_url,
            gemini_transcription_api_key, gemini_transcription_base_url, model_size, language,
            openai_transcription_model, gemini_transcription_model, hf_model_name, vad_threshold, min_audio_len,
            max_audio_len, target_audio_len, silence_threshold, dynamic_vad_threshold, dynamic_no_speech_threshold,
            prefix_retention_len, filter_emoji, filter_repetition, filter_language_based, transcription_context,
            transcription_keywords, transcription_timeout, transcription_max_parallel, translation_prompt,
            translation_provider, openai_key, openai_base_url, gpt_model, google_key, google_base_url, gemini_model,
            history_size, translation_timeout, translation_max_parallel, processing_proxy, use_json_result,
            retry_if_translation_fails, show_timestamps, hide_transcription, output_file, output_proxy, cqhttp_url,
            cqhttp_token, discord_hook, telegram_token, telegram_chat_id, overall_proxy, debug_mode, extra_cli_args
        ],
        outputs=output_box,
        concurrency_limit=1,
        scroll_to_output=False,
        js=js_start)

    # Stop Action
    stop_btn.click(stop_translator, outputs=output_box, scroll_to_output=False)

    # List Actions

    list_format_btn.click(run_list_formats,
                          inputs=[input_url, input_cookies, input_proxy],
                          outputs=output_box,
                          scroll_to_output=False)

    # Preset Logic
    all_inputs = [globals()[key] for key in INPUT_KEYS]

    def on_save_preset(name, *args):
        if not name:
            return gr.update()

        # Only persist values that differ from the bundled defaults, so that untouched fields
        # automatically follow new defaults when the app is upgraded.
        data = {}
        for i, key in enumerate(INPUT_KEYS):
            if not is_default_value(key, args[i]):
                data[key] = args[i]

        save_preset_data(name, data)
        return gr.update(choices=get_preset_list())

    save_preset_btn.click(on_save_preset, inputs=[preset_name_input] + all_inputs, outputs=[preset_select])

    def on_load_preset(name):
        data = load_preset_data(name)
        if not data:
            return [gr.update()] * (len(all_inputs) + 1)

        updates = []
        for key in INPUT_KEYS:
            updates.append(data.get(key, get_default(key)))

        preset_name_value = "" if name == "default" else name
        updates.append(preset_name_value)

        return updates

    load_preset_btn.click(on_load_preset, inputs=[preset_select], outputs=all_inputs + [preset_name_input])

    def on_delete_preset(name):
        if not name:
            return gr.update(choices=get_preset_list()), gr.update()
        success = delete_preset_data(name)
        if not success:
            return gr.update(choices=get_preset_list()), gr.update()
        return gr.update(choices=get_preset_list()), gr.update(value=None)

    delete_confirm_msg = i18n.get("delete_confirmation")
    js_delete_confirm = f"""
    (name) => {{
        if (!name || name === 'default') return null;
        let ok = confirm("{delete_confirm_msg}");
        return ok ? name : null;
    }}
    """

    delete_preset_btn.click(on_delete_preset,
                            inputs=[preset_select],
                            outputs=[preset_select, preset_select],
                            js=js_delete_confirm)

    # Smart Scroll
    js_smart_scroll = """
    function() {
        const el = document.getElementById("output_log").querySelector("textarea");
        if (!el) return;
        
        // Use a smaller threshold (100px approx 4-5 lines)
        const threshold = 100;
        const distanceToBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
        
        // console.log("Scroll check:", {scrollHeight: el.scrollHeight, scrollTop: el.scrollTop, clientHeight: el.clientHeight, distance: distanceToBottom});

        if (distanceToBottom < threshold) {
            // console.log("Auto-scrolling to bottom");
            setTimeout(() => {
                el.scrollTop = el.scrollHeight;
            }, 50);
        }
    }
    """

    output_box.change(None, None, None, js=js_smart_scroll, scroll_to_output=False)

    # API Key Visibility Toggle
    # Removed as keys are now scattered and use password type

    # Sync Processing Proxy
    processing_proxy_trans.change(fn=None, inputs=processing_proxy_trans, outputs=processing_proxy, js="(x) => x")
    processing_proxy.change(fn=None, inputs=processing_proxy, outputs=processing_proxy_trans, js="(x) => x")

    # LocalStorage Persistence
    # A value equal to the bundled default is removed instead of stored, so that untouched fields
    # automatically follow new defaults when the app is upgraded.
    for i, component in enumerate(all_inputs):
        key = INPUT_KEYS[i]
        default_json = json.dumps(get_default(key), ensure_ascii=False)

        js_save = (f"(x) => {{ if (JSON.stringify(x) === JSON.stringify({default_json})) "
                   f"{{ localStorage.removeItem('{key}'); }} else "
                   f"{{ localStorage.setItem('{key}', JSON.stringify(x)); }} return x; }}")
        component.change(fn=None, inputs=[component], outputs=[], js=js_save)

    js_load = f"""
    (...args) => {{
        const keys = {json.dumps(INPUT_KEYS)};
        
        return args.map((defaultVal, index) => {{
            const key = keys[index];

            const stored = localStorage.getItem(key);
            if (stored === null) return defaultVal;
            try {{
                const val = JSON.parse(stored);
                if (val === null) return defaultVal;
                return val;
            }} catch (e) {{
                return defaultVal;
            }}
        }});
    }}
    """

    demo.load(
        fn=None,
        inputs=all_inputs,  # Pass default values as inputs
        outputs=all_inputs,
        js=js_load).then(update_backend_visibility, inputs=[whisper_backend], outputs=backend_visibility_outputs)


def main():
    parser = argparse.ArgumentParser(description="Stream Translator GPT WebUI")
    parser.add_argument("--share", action="store_true", help="Create a public link to your interface (for Colab etc.)")
    parser.add_argument("--ui-language",
                        choices=UI_LANGUAGE_CHOICES,
                        help="Set the WebUI interface language for this startup (en, zh, ja)")
    args = parser.parse_args()

    demo.queue().launch(inbrowser=True, share=args.share)


if __name__ == "__main__":
    main()
