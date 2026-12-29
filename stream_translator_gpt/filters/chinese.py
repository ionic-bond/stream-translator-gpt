import re

from ..common import debug_log

# Common Whisper silence/noise hallucinations, mostly derived from video outro
# subtitles present in the training data.
HALLUCINATION_KEYWORDS = [
    '字幕由',
    '字幕制作',
    '字幕提供',
    '本字幕',
    'amara.org',
    '感谢观看',
    '谢谢观看',
    '感谢收看',
    '谢谢收看',
    '欢迎订阅',
    '请订阅',
    '订阅我的频道',
    '订阅频道',
]

HALLUCINATION_SENTENCES = {
    '感谢大家观看',
    '谢谢大家观看',
    '感谢您的观看',
    '谢谢您的观看',
    '下期再见',
    '下集再见',
    '下次再见',
    '我们下期再见',
    '我们下集再见',
    '再见',
    '拜拜',
    '结束',
}


def chinese_filter(text: str):
    raw_text = text
    text = re.sub(r'【.+?】', '', text)
    clean_text = text.strip(" 。、！？.!?!~\t\n\r\u3000")

    matched_keyword = next((keyword for keyword in HALLUCINATION_KEYWORDS if keyword in clean_text), None)
    if matched_keyword:
        debug_log('filter', f'chinese_filter (keyword: {matched_keyword}): {raw_text!r} -> ""')
        return ''

    if clean_text in HALLUCINATION_SENTENCES:
        debug_log('filter', f'chinese_filter (sentence): {raw_text!r} -> ""')
        return ''

    if len(clean_text) < 3:
        debug_log('filter', f'chinese_filter (too_short): {raw_text!r} -> ""')
        return ''

    return text
