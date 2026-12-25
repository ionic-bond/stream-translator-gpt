# stream-translator-gpt

[![PyPI version](https://badge.fury.io/py/stream-translator-gpt.svg)](https://badge.fury.io/py/stream-translator-gpt) [![Python Versions](https://img.shields.io/pypi/pyversions/stream-translator-gpt.svg)](https://pypi.org/project/stream-translator-gpt/) [![Downloads](https://static.pepy.tech/badge/stream-translator-gpt)](https://pepy.tech/project/stream-translator-gpt) [![License](https://img.shields.io/github/license/ionic-bond/stream-translator-gpt.svg)](https://github.com/ionic-bond/stream-translator-gpt/blob/main/LICENSE) [![Gradio](https://img.shields.io/badge/WebUI-Gradio-orange)](https://gradio.app)

**English** | [**中文**](./README_CN.md) | [**日本語**](./README_JP.md)

Real-time transcription and translation for live streams, local media files, and device audio. Available as a command-line tool and a Gradio WebUI.

## Quick Start on Colab (Recommended)

The easiest way to use this tool, no local environment to set up, and Colab's performance is more than enough for stable everyday use. All you need is your own API key, depending on which services you use:

- [Create a **Google API key**](https://aistudio.google.com/app/apikey) for **Gemini Transcription API** transcription or **Gemini API** translation (recommended, since Gemini offers free-tier quotas for both transcription and Flash-Lite translation)
- [Create an **OpenAI API key**](https://platform.openai.com/api-keys) for **OpenAI Transcription API** transcription or **GPT API** translation. Enter it in the corresponding transcription or translation field.

|                                                                                        Command Line                                                                                        |                                                                                        WebUI                                                                                        |
| :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ionic-bond/stream-translator-gpt/blob/main/colab/command_line.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ionic-bond/stream-translator-gpt/blob/main/colab/webui.ipynb) |

> [!NOTE]
> Due to frequent scraping and theft of API keys, we are unable to provide a trial API key. You need to fill in your own API key.

## How It Works

```mermaid
flowchart LR
    subgraph ga["`**Input**`"]
        direction LR
        aa("`**FFmpeg**`")
        ab("`**Device audio**`")
        ac("`**yt-dlp**`")
        ad("`**Local media file**`")
        ae("`**Live streaming**`")
        ac --> aa
        ad --> aa
        ae --> ac
    end
    subgraph gb["`**Audio Slicing**`"]
        direction LR
        ba("`**Silero VAD**`")
    end
    subgraph gc["`**Transcription**`"]
        direction LR
        ca("`**Whisper**`")
        cb("`**Faster-Whisper**`")
        cc("`**SimulStreaming**`")
        cd("`**OpenAI Transcription API**`")
        cf("`**Gemini Transcription API**`")
        ce("`**HuggingFace ASR**`")
    end
    subgraph gd["`**Translation**`"]
        direction LR
        da("`**GPT API**`")
        db("`**Gemini API**`")
    end
    subgraph ge["`**Output**`"]
        direction LR
        ea("`**Print to terminal**`")
        ee("`**Save to file**`")
        ec("`**Discord**`")
        ed("`**Telegram**`")
        eb("`**Cqhttp**`")
    end
    aa --> gb
    ab --> gb
    gb ==> gc
    gc ==> gd
    gd ==> ge
```

- **Input**: [**yt-dlp**](https://github.com/yt-dlp/yt-dlp) extracts audio from live streams; local media files and PC device audio are also supported.
- **Audio slicing**: dynamic-threshold slicing based on [**Silero-VAD**](https://github.com/snakers4/silero-vad).
- **Transcription**: locally with [**Whisper**](https://github.com/openai/whisper) / [**Faster-Whisper**](https://github.com/SYSTRAN/faster-whisper) / [**SimulStreaming**](https://github.com/ufal/SimulStreaming) / [**HuggingFace ASR**](https://huggingface.co/models?pipeline_tag=automatic-speech-recognition), or remotely with the [**OpenAI Transcription API**](https://platform.openai.com/docs/guides/speech-to-text) / [**Gemini Transcription API**](https://ai.google.dev/gemini-api/docs/speech-to-text).
- **Translation** (optional): OpenAI's [**GPT API**](https://platform.openai.com/docs/overview) or Google's [**Gemini API**](https://ai.google.dev/gemini-api/docs).
- **Output**: print to **terminal**, save to a **file** (e.g. **.srt** subtitles), or send to **Discord** / **Telegram** / **Cqhttp**.

## Local Installation (Advanced)

Running locally requires some experience with Python environments (especially on Windows) — you are essentially rebuilding an environment similar to Colab's. If in doubt, use Colab instead.

1. **Python** >= 3.11
2. **FFmpeg** (skip if already installed):
   - Windows: `winget install ffmpeg`
   - Linux (Debian/Ubuntu): `sudo apt install ffmpeg`
3. For **local transcription** (Whisper / Faster-Whisper / SimulStreaming / HuggingFace ASR) — not needed if you only use the OpenAI / Gemini Transcription API:
   - [Install **CUDA** on your system](https://developer.nvidia.com/cuda-downloads)
   - [Install **PyTorch** (with CUDA) to your Python](https://pytorch.org/get-started/locally/)
   - [Install **cuDNN** to your CUDA dir](https://developer.nvidia.com/cudnn-downloads) if you want to use **Faster-Whisper**

Then install the package:

```
pip install stream-translator-gpt -U
```

Or with the WebUI included:

```
pip install stream-translator-gpt[webui] -U
```

## Usage

### WebUI

```
stream-translator-gpt-webui
```

To select the WebUI interface language at startup, use `--ui-language` with `en`, `zh`, or `ja`.

Then open the printed local URL in your browser. All CLI features are available through the interface, and your settings can be saved as presets.

### Command line

```
stream-translator-gpt URL [OPTIONS]
```

**Transcription backends** (default is local **Whisper**):

- ```stream-translator-gpt {URL} --language {input_language}```
- **Faster-Whisper**: ```stream-translator-gpt {URL} --language {input_language} --use-faster-whisper```
- **SimulStreaming**: ```stream-translator-gpt {URL} --language {input_language} --use-simul-streaming```
- **SimulStreaming** with **Faster-Whisper** as the encoder: ```stream-translator-gpt {URL} --language {input_language} --use-simul-streaming --use-faster-whisper```
- **OpenAI Transcription API**: ```stream-translator-gpt {URL} --language {input_language} --use-openai-transcription-api --openai-transcription-api-key {your_openai_transcription_key}```
- **Gemini Transcription API**: ```stream-translator-gpt {URL} --language {input_language} --use-gemini-transcription-api --gemini-transcription-api-key {your_google_key}```
- **HuggingFace ASR** model (requires `pip install stream-translator-gpt[hf_asr]`; only models with `pipeline_tag: automatic-speech-recognition` on Hugging Face Hub are supported): ```stream-translator-gpt {URL} --model {hf_model_name} --use-hf-asr```

**Translation** (enabled by setting `--translation-prompt`; the provider is chosen by which API key you fill in):

- By **Gemini**: ```stream-translator-gpt {URL} --language {input_language} --translation-prompt "Translate from {input_language} to {output_language}" --google-api-key {your_google_key}```
- By **GPT**: ```stream-translator-gpt {URL} --language {input_language} --translation-prompt "Translate from {input_language} to {output_language}" --openai-api-key {your_openai_key}```
> [!TIP]
> The translation prompt is passed to the LLM as-is, so it can carry more than just the language pair. If your API quota allows, give the model some context — who the streamer is, what the stream is about, preferred terminology — and it will translate more accurately and fix ASR errors more reliably.

**Input sources** (besides stream URLs):

- **Local video/audio file**: ```stream-translator-gpt /path/to/file --language {input_language}```
- **System audio** (loopback): ```stream-translator-gpt device --language {input_language}```
- **Microphone**: ```stream-translator-gpt device --mic --language {input_language}```

**Output destinations** (besides the terminal):

- **Discord**: ```stream-translator-gpt {URL} --language {input_language} --discord-webhook-url {your_discord_webhook_url}```
- **Telegram**: ```stream-translator-gpt {URL} --language {input_language} --telegram-token {your_telegram_token} --telegram-chat-id {your_telegram_chat_id}```
- **Cqhttp**: ```stream-translator-gpt {URL} --language {input_language} --cqhttp-url {your_cqhttp_url} --cqhttp-token {your_cqhttp_token}```
- **.srt subtitle file** (offline generation): ```stream-translator-gpt {URL} --language {input_language} --translation-prompt "Translate from {input_language} to {output_language}" --google-api-key {your_google_key} --no-show-transcribe-result --retry-if-translation-fails --output-timestamps --output-file-path ./result.srt```

## All Options

> [!NOTE]
> All options accept both hyphens and underscores: `--openai-api-key` and `--openai_api_key` are equivalent.
> Every boolean option has an inverse `--no-*` form that turns it off (e.g. `--no-dynamic-vad-threshold` disables `--dynamic-vad-threshold`, which is on by default).

| Option                             | Default Value                  | Description                                                                                                                                                                                                                                                           |
| :--------------------------------- | :----------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `URL`                              |                                | The URL of the stream. If a local file path is filled in, it will be used as input. If fill in "device", the input will be obtained from your PC device.                                                                                                              |
| **Overall Options**                |
| `--no-verify-ssl`                  |                                | Disable TLS certificate verification for OpenAI / Google API and HuggingFace downloads. Use this when your API endpoint or proxy has a self-signed or invalid certificate. If the base URL host is a bare IP, verification is disabled automatically.                 |
| `--proxy`                          |                                | Used to set the proxy for all --*-proxy options if they are not specifically set. Also sets http_proxy environment variables.                                                                                                                                         |
| **Input Options**                  |
| `--format`                         | ba/wa*                         | Stream format code, this parameter will be passed directly to yt-dlp. You can get the list of available format codes by `yt-dlp {url} -F`                                                                                                                             |
| `--list-format`, `--list-formats`  |                                | Print all available formats then exit.                                                                                                                                                                                                                                |
| `--cookies`                        |                                | Used to open member-only stream, this parameter will be passed directly to yt-dlp.                                                                                                                                                                                    |
| `--input-proxy`                    |                                | Use the specified HTTP/HTTPS/SOCKS proxy for yt-dlp, e.g. http://127.0.0.1:7890.                                                                                                                                                                                      |
| `--manifest-proxy-interval`        | 2.0                            | Minimum interval in seconds between FFmpeg HLS manifest requests. Set to 0 to disable the relay.                                                                                                                                                                      |
| `--device-index`                   |                                | The index of the device that needs to be recorded. If not set, the system default recording device will be used.                                                                                                                                                      |
| `--list-devices`                   |                                | Print all audio devices info then exit.                                                                                                                                                                                                                               |
| `--device-recording-interval`      | 0.5                            | The shorter the recording interval, the lower the latency, but it will increase CPU usage. It is recommended to set it between 0.1 and 1.0.                                                                                                                           |
| `--mic`                            |                                | Use microphone instead of system audio (loopback).                                                                                                                                                                                                                    |
| **Audio Slicing Options**          |
| `--min-audio-length`               | 0.5                            | Minimum slice audio length in seconds.                                                                                                                                                                                                                                |
| `--max-audio-length`               | 30.0                           | Maximum slice audio length in seconds.                                                                                                                                                                                                                                |
| `--target-audio-length`            | 5.0                            | When dynamic no speech threshold is enabled (enabled by default), the program will slice the audio as close to this length as possible.                                                                                                                               |
| `--continuous-no-speech-threshold` | 1.0                            | Slice if there is no speech during this number of seconds. If the dynamic no speech threshold is enabled (enabled by default), the actual threshold will be dynamically adjusted based on this value.                                                                 |
| `--no-dynamic-no-speech-threshold` |                                | Disable dynamic no speech threshold (enabled by default).                                                                                                                                                                                                             |
| `--prefix-retention-length`        | 0.5                            | The length of the retention prefix audio during slicing.                                                                                                                                                                                                              |
| `--vad-threshold`                  | 0.35                           | Range 0~1. The higher this value, the stricter the speech judgment. If dynamic VAD threshold is enabled (enabled by default), this threshold will be adjusted dynamically based on this value.                                                                        |
| `--no-dynamic-vad-threshold`       |                                | Disable dynamic VAD threshold (enabled by default).                                                                                                                                                                                                                   |
| **Transcription Options**          |
| `--model`                          | turbo                          | Select Whisper/Faster-Whisper/SimulStreaming model size. See [here](https://github.com/openai/whisper#available-models-and-languages) for available models.                                                                                                           |
| `--language`                       | auto                           | Language spoken in the stream. Default option is to auto detect the spoken language. See [here](https://github.com/openai/whisper#available-models-and-languages) for available languages.                                                                            |
| `--use-faster-whisper`             |                                | Use Faster-Whisper instead of Whisper. If used with --use-simul-streaming, SimulStreaming with Faster-Whisper as the encoder will be used.                                                                                                                            |
| `--use-simul-streaming`            |                                | Use SimulStreaming instead of Whisper. If used with --use-faster-whisper, SimulStreaming with Faster-Whisper as the encoder will be used.                                                                                                                             |
| `--use-openai-transcription-api`   |                                | Use OpenAI Transcription API instead of the original local Whisper.                                                                                                                                                                                                   |
| `--openai-transcription-api-key`   |                                | OpenAI API key for OpenAI Transcription API. If omitted, `--openai-api-key` is used. If you have multiple keys, you can separate them with "," and each key will be used in turn.                                                                                  |
| `--openai-transcription-base-url`  |                                | Customize the API endpoint of OpenAI Transcription API.                                                                                                                                                                                                               |
| `--openai-transcription-model`     | gpt-transcribe                 | OpenAI transcription model. `gpt-transcribe` is recommended for ordinary transcription; `whisper-1`, `gpt-4o-mini-transcribe`, and `gpt-4o-transcribe` are also supported.                                                                                            |
| `--use-gemini-transcription-api`   |                                | Use Gemini Transcription API instead of the original local Whisper.                                                                                                                                                                                                   |
| `--gemini-transcription-api-key`   |                                | Google API key for Gemini Transcription API. If omitted, `--google-api-key` is used. If you have multiple keys, you can separate them with "," and each key will be used in turn.                                                                                     |
| `--gemini-transcription-base-url`  |                                | Customize the API endpoint of Gemini Transcription API.                                                                                                                                                                                                               |
| `--gemini-transcription-model`     | gemini-transcribe-1            | Google's Gemini transcription model, `gemini-transcribe-1` / `gemini-3.5-transcribe`.                                                                                                                                                                                 |
| `--use-hf-asr`                     |                                | Use a HuggingFace ASR model. Use `--model` to specify the model ID. Requires `pip install stream-translator-gpt[hf_asr]`.                                                                                                                                             |
| `--transcription-filters`          | emoji_filter,repetition_filter | Filters apply to transcription results, separated by ",". We provide emoji_filter and repetition_filter.                                                                                                                                                              |
| `--no-language-based-filter`       |                                | Disable the currently provided English, Chinese, and Japanese language filters based on ASR language (enabled by default).                                                                                                                                            |
| `--transcription-keywords`         |                                | Comma-separated transcription keywords. `gpt-transcribe` sends them as `keywords`; Gemini Transcribe sends them as custom vocabulary; other Whisper backends use them as an initial prompt. The deprecated `--transcription-initial-prompt` alias is still accepted.     |
| `--transcription-context`          |                                | Pass the previous transcription result as context; only one result is retained. SimulStreaming, Gemini Transcription API, and HuggingFace ASR do not support text context (disabled by default).                                                                       |
| `--transcription-timeout`          | 15                             | Timeout in seconds for parallel OpenAI / Gemini Transcription API requests (set to 0 to disable). Applies to Gemini Transcription API and to OpenAI Transcription API when `--transcription-context` is disabled.                                                      |
| `--transcription-max-parallel`     | 2                              | Maximum number of concurrent requests for parallel OpenAI / Gemini Transcription API. Applies to Gemini Transcription API and to OpenAI Transcription API when `--transcription-context` is disabled.                                                                  |
| **Translation Options**            |
| `--translation-prompt`             |                                | If set, will translate the result text to target language via GPT / Gemini API (According to which API key is filled in). Example: "Translate from Japanese to Chinese". Adding context (who the streamer is, what the stream is about) improves translation quality. |
| `--openai-api-key`                 |                                | OpenAI API key for GPT translation. If you have multiple keys, you can separate them with "," and each key will be used in turn.                                                                                                                                     |
| `--openai-base-url`                |                                | Customize the API endpoint of OpenAI for GPT translation.                                                                                                                                                                                                              |
| `--gpt-model`                      | gpt-6-luna                     | OpenAI's GPT model name, gpt-6-luna / gpt-6.1-terra                                                                                                                                                                        |
| `--google-api-key`                 |                                | Google API key for Gemini translation. If you have multiple keys, you can separate them with "," and each key will be used in turn.                                                                                                                                  |
| `--google-base-url`                |                                | Customize the API endpoint of Google for Gemini translation.                                                                                                                                                                                                          |
| `--gemini-model`                   | gemini-3.5-flash-lite          | Google's Gemini model name, gemini-3.5-flash-lite / gemini-3.8-flash                                                                                                                                                                                                  |
| `--translation-history-size`       | 3                              | The number of previous transcripts sent as context when calling the LLM API. It is recommended to disable context (set to 0) for weaker models.                                                                                                                       |
| `--translation-timeout`            | 10                             | If the GPT / Gemini translation exceeds this number of seconds, the translation will be discarded (set to 0 to disable).                                                                                                                                               |
| `--translation-max-parallel`       | 10                             | Maximum number of concurrent requests for GPT / Gemini LLM translation.                                                                                                                                                                                                |
| `--use-json-result`                |                                | Using JSON result in LLM translation for some locally deployed models.                                                                                                                                                                                                |
| `--retry-if-translation-fails`     |                                | Retry when translation times out/fails. Used to generate subtitles offline.                                                                                                                                                                                           |
| `--temperature`                    |                                | GPT/Gemini parameter. Controls output randomness, higher values produce more diverse results.                                                                                                                                                                         |
| `--top-p`                          |                                | GPT/Gemini parameter. Nucleus sampling threshold, only tokens with cumulative probability above this value are considered.                                                                                                                                            |
| `--top-k`                          |                                | Gemini parameter. Limits token selection to the top K most probable candidates.                                                                                                                                                                                       |
| `--prompt-cache-key`               |                                | GPT parameter. If set, enables prompt caching optimization on the API side.                                                                                                                                                                                           |
| `--reasoning-effort`               | auto (lowest supported)        | GPT parameter. Controls reasoning depth for reasoning models. Options: none / minimal / low / medium / high / xhigh / max.                                                                                                                                            |
| `--verbosity`                      |                                | GPT parameter. Controls the verbosity of the response. Options: low / medium / high.                                                                                                                                                                                  |
| `--service-tier`                   |                                | GPT parameter. Specifies processing priority tier. Options: auto / default / flex / priority.                                                                                                                                                                         |
| `--extra-body`                     |                                | A string containing a JSON object with additional top-level fields for the GPT-compatible API request body, e.g. `--extra-body "{\"enable_thinking\": false}"`.                                                                                                                  |
| `--debug-mode`                     |                                | Enable debug mode. Print messages sent to LLM and usage info after each translation call.                                                                                                                                                                             |
| `--processing-proxy`               |                                | Use the specified HTTP/HTTPS/SOCKS proxy for Whisper/GPT/Gemini API, e.g. http://127.0.0.1:7890.                                                                                                                                                                      |
| **Output Options**                 |
| `--output-timestamps`              |                                | Output the timestamp of the text when outputting the text.                                                                                                                                                                                                            |
| `--no-show-transcribe-result`      |                                | Hide the transcription result (shown by default).                                                                                                                                                                                                                     |
| `--output-file-path`               |                                | If set, will save the result text to this path.                                                                                                                                                                                                                       |
| `--cqhttp-url`                     |                                | If set, will send the result text to this Cqhttp server.                                                                                                                                                                                                              |
| `--cqhttp-token`                   |                                | Token of Cqhttp, if it is not set on the server side, it does not need to fill in.                                                                                                                                                                                    |
| `--discord-webhook-url`            |                                | If set, will send the result text to this Discord channel.                                                                                                                                                                                                            |
| `--telegram-token`                 |                                | Token of Telegram bot.                                                                                                                                                                                                                                                |
| `--telegram-chat-id`               |                                | If set, will send the result text to this Telegram chat. Needs to be used with --telegram-token.                                                                                                                                                                      |
| `--output-proxy`                   |                                | Use the specified HTTP/HTTPS/SOCKS proxy for Cqhttp/Discord/Telegram, e.g. http://127.0.0.1:7890.                                                                                                                                                                     |

## Contact Me

Telegram: [@ionic_bond](https://t.me/ionic_bond)

## Donate

[PayPal Donate](https://www.paypal.com/donate/?hosted_button_id=D5DRBK9BL6DUA) or [PayPal](https://paypal.me/ionicbond3)
