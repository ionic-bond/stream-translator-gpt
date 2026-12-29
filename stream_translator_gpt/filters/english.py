import re

from ..common import debug_log

# Common Whisper silence/noise hallucinations, mostly derived from video outro
# subtitles present in the training data.
HALLUCINATION_KEYWORDS = [
    'amara.org',
    'subtitles by the',
    'subtitles made by the',
    'subtitles created by the',
    'subtitles by',
    'please subscribe',
    'subscribe to my channel',
    'like and subscribe',
]

HALLUCINATION_SENTENCES = {
    'thanks for watching',
    'thanks for watching the video',
    'thank you for watching',
    'thank you for watching the video',
    'thank you for watching my video',
    'thank you for watching until the end',
    'thank you very much for watching',
    'see you next time',
    'see you in the next video',
    'see you in the next one',
    'the end',
}


def english_filter(text: str):
    raw_text = text
    text = re.sub(r'\[.+?\]', '', text)
    clean_text = text.strip(" .,!?!~\t\n\r").lower()

    matched_keyword = next((keyword for keyword in HALLUCINATION_KEYWORDS if keyword in clean_text), None)
    if matched_keyword:
        debug_log('filter', f'english_filter (keyword: {matched_keyword}): {raw_text!r} -> ""')
        return ''

    if clean_text in HALLUCINATION_SENTENCES:
        debug_log('filter', f'english_filter (sentence): {raw_text!r} -> ""')
        return ''

    if len(clean_text) < 3:
        debug_log('filter', f'english_filter (too_short): {raw_text!r} -> ""')
        return ''

    return text
