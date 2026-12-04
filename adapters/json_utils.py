"""JSON extraction helpers for stripping Markdown fences and surrounding prose."""

from __future__ import annotations

import json
import re

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json_text(raw: str) -> str:
    """Extract a clean JSON string from raw LLM/manual output with optional Markdown fences/prose."""
    text = raw.strip()
    if not text:
        return "{}"

    # First check direct JSON validity.
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    # Try fenced code blocks first.
    for match in _FENCE_RE.finditer(text):
        candidate = match.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            decoded = _scan_first_json(candidate)
            if decoded is not None:
                return decoded

    # Fall back to scanning for the first valid JSON object/array in surrounding prose.
    decoded = _scan_first_json(text)
    if decoded is not None:
        return decoded
    return text


def _scan_first_json(text: str) -> str | None:
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            _, end_offset = decoder.raw_decode(text[idx:])
            return text[idx : idx + end_offset].strip()
        except json.JSONDecodeError:
            continue
    return None
