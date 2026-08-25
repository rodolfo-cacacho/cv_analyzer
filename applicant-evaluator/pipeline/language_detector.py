"""
Detect the language of a text string using langdetect.

Entry points:
  detect_language(text) -> tuple[iso_code, human_label]
  is_accepted(iso_code, accepted_list) -> bool
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# ISO-639-1 code → human-readable label for common CV languages
_LANGUAGE_LABELS: dict[str, str] = {
    "af": "Afrikaans",
    "ar": "Arabic",
    "bg": "Bulgarian",
    "bn": "Bengali",
    "ca": "Catalan",
    "cs": "Czech",
    "cy": "Welsh",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "gu": "Gujarati",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "mk": "Macedonian",
    "ml": "Malayalam",
    "mr": "Marathi",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sq": "Albanian",
    "sr": "Serbian",
    "sv": "Swedish",
    "sw": "Swahili",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tl": "Filipino",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "zh-cn": "Chinese (Simplified)",
    "zh-tw": "Chinese (Traditional)",
}

_MIN_TEXT_LENGTH = 20  # langdetect needs some content to work reliably


def detect_language(text: str) -> tuple[str, str]:
    """
    Detect the language of text.

    Returns:
        (iso_code, human_label) — e.g. ("de", "German")
        Returns ("unknown", "Unknown") on failure or insufficient text.
    """
    if not text or len(text.strip()) < _MIN_TEXT_LENGTH:
        return "unknown", "Unknown"

    try:
        from langdetect import detect, LangDetectException

        code = detect(text)
        label = _LANGUAGE_LABELS.get(code, code.upper())
        return code, label
    except Exception as exc:
        logger.warning("Language detection failed: %s", exc)
        return "unknown", "Unknown"


def is_accepted(iso_code: str, accepted_list: list[str]) -> bool:
    """Return True if iso_code is in the accepted_list (case-insensitive)."""
    if iso_code == "unknown":
        return False
    lower_accepted = [c.lower() for c in accepted_list]
    return iso_code.lower() in lower_accepted
