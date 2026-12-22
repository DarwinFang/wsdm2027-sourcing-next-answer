"""Parse model outputs into answers and drop empty outputs and refusals."""
import json
import re

REFUSAL = re.compile(
    r"\A\s*(?:[\"'“「]\s*)?(?:i (?:cannot|can't|am unable to) (?:(?:assist|provide|generate|create|comply)\b|"
    r"help(?: you)? (?:with|to|create|generate|write|produce)\b)|i(?:'|’)m sorry.{0,120}(?:cannot|can't|unable to)|"
    r"申し訳.{0,50}(?:できません|できない))", re.I | re.S)

_decoder = json.JSONDecoder()


def is_valid(text):
    return bool(text.strip()) and not REFUSAL.search(text)


def _strings_from(text, pos):
    """Complete JSON string literals of one array starting after position `pos` (commas optional)."""
    out = []
    while pos < len(text):
        while pos < len(text) and text[pos] in ' \t\r\n,':
            pos += 1
        if pos >= len(text) or text[pos] == ']':
            break
        try:
            value, pos = _decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            break
        if isinstance(value, str):        # other JSON values inside the array are skipped
            out.append(value)
    return out


def parse_list(text, n=16):
    """Answers of a list output.

    Models usually return one JSON array, but some put each answer in its own one-element array,
    one per line, or leave out the commas between strings. Only complete strings are kept; truncated
    or unterminated items are never repaired.
    """
    start = text.find('[')
    if start < 0:
        return []
    try:
        value, _ = _decoder.raw_decode(text[start:])
        if isinstance(value, list):
            items = [v for v in value if isinstance(v, str)]
            if len(items) > 1 or text[start:].count('[') == 1:
                return items[:n]
    except json.JSONDecodeError:
        pass
    per_line = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('['):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, list):
                per_line += [v for v in value if isinstance(v, str)]
    if len(per_line) > 1:
        return per_line[:n]
    return _strings_from(text, start + 1)[:n]


def answers(text, mode):
    """Valid answers in one output."""
    items = [text] if mode == 'independent' else parse_list(text)
    return [t for t in items if is_valid(t)]
