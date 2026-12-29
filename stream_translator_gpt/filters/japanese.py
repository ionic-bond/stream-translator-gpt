import re

from ..common import debug_log

HALLUCINATION_KEYWORDS = [
    '字幕作成',
    'この動画の字幕',
    'チャンネル登録',
]

# Subtitle credit hallucinations like "字幕 by ○○". Standalone word only, so that
# romaji words containing "by" (e.g. "Baby") are not filtered.
HALLUCINATION_PATTERNS = [
    re.compile(r'(?<![A-Za-z])by(?![A-Za-z])'),
    re.compile(r'作詞\s*(?:[・･/／、,，]\s*)?作曲\s*(?:[・･/／、,，]\s*)?編曲'),
]

HALLUCINATION_SENTENCES = {
    'ご視聴ありがとうございました',
    'ご視聴いただきありがとうございます',
    'ご視聴頂きありがとうございました',
    '字幕視聴ありがとうございました',
    '動画をご覧頂きましてありがとうございました',
    'ご覧いただきありがとうございます',
    '最後までご視聴頂きありがとうございました',
    '最後までご視聴頂き有難うございました',
    '最後までご視聴頂き有難う御座いました',
    '最後まで見ていただきありがとうございます',
    '次の動画でお会いしましょう',
    'また次回の動画でお会いしましょう',
    '次の動画もお楽しみに',
    '次回もお楽しみに',
    'エンディング',
    '次回予告',
    'またね',
    'ありがとうございました',
    'それではまた',
    'また会いましょう',
    'おわり',
    'お疲れ様でした',
    'おやすみなさい',
    'おつかれさまです',
}


def japanese_filter(text: str):
    raw_text = text
    text = re.sub(r'【.+?】', '', text)
    clean_text = text.strip(" 。、！？.!?!~\t\n\r\u3000")

    for kw in HALLUCINATION_KEYWORDS:
        if kw in text:
            debug_log('filter', f'japanese_filter (keyword: {kw}): {raw_text!r} -> ""')
            return ''

    for pattern in HALLUCINATION_PATTERNS:
        if pattern.search(text):
            debug_log('filter', f'japanese_filter (pattern: {pattern.pattern}): {raw_text!r} -> ""')
            return ''

    if clean_text in HALLUCINATION_SENTENCES:
        debug_log('filter', f'japanese_filter (sentence): {raw_text!r} -> ""')
        return ''

    if len(clean_text) < 2:
        debug_log('filter', f'japanese_filter (too_short): {raw_text!r} -> ""')
        return ''

    return text
