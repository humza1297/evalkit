"""Output sanity: is the answer well-formed text, whatever its correctness?

Flags broken output that correctness judges handle badly or inconsistently: empty answers, gibberish, loops,
leaked chat-template tokens, mojibake, the wrong script, runaway length and broken required formats.
No model calls, so it is cheap enough to run on every case. Score is 1.0 when clean, 0.0 when any flag fires.
It is a gate by default: a flagged answer makes the case score 0 for quality (set `gate: false` to only report);
the reason lists the flags ("flags: repetition, leaked_tokens | ...") and the report counts them per target.

params (all optional; per-case metadata keys of the same name override):
  language: en       enables the English function-word check for gibberish; null disables it
  script: latin      expected writing system (latin, or null to skip); defaults from language
  min_chars: 1, max_chars: 8000
  format: json       output must parse as JSON (code fences allowed); json_keys: [k, ...] must be present
  format_regex: ...  output must match this regex
"""
from __future__ import annotations

import json
import re
import unicodedata

from ..core.registry import register
from ..core.types import Case, Response, Score
from . import Scorer

FLAGS = ("empty", "gibberish", "repetition", "leaked_tokens", "garbled_chars", "wrong_script", "too_short",
         "too_long", "bad_format", "truncated")

_LEAK_PATTERNS = [
    r"<\|[A-Za-z_]{2,30}\|>",                # <|im_end|>, <|eot_id|>, <|endoftext|>
    r"</?think>",                            # reasoning tags left after cleaning (e.g. a stray </think>)
    r"\[/?INST\]", r"<</?SYS>>",             # llama-2 template
    r"<(?:start|end)_of_turn>",              # gemma template
    r"</s>|<s>(?=\S)",                       # sentencepiece BOS/EOS
    r"^\s*(?:Human|User|USER|Assistant|ASSISTANT)\s*:",  # model writing the next turn itself
]
_LEAK_RE = re.compile("|".join(_LEAK_PATTERNS), re.M)
_MOJIBAKE_RE = re.compile(r"â€[\x80-\xbf‘-›]|Ã[\x80-\xbf©¨¼½]|Â[ \xa0-\xbf]")
_RUN_RE = re.compile(r"(\S{1,10}?)\1{9,}")   # a short unit repeated 10+ times in a row: "hahahaha...", "!!!!!!!!!!"

# Common English words. Real prose is full of them; random tokens and keyboard mash are not.
_FUNCTION_WORDS = set("""a about above after all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her
here hers him his how i if in into is it its just me more most my no nor not now of off on once only or other our
out over own same she should so some such than that the their them then there these they this those through to too
under until up very was we were what when where which while who whom why will with would you your yes per""".split())


def _tokens(text: str) -> list[str]:
    return [t for t in (re.sub(r"^[\W_]+|[\W_]+$", "", w) for w in text.split()) if t]


def _is_wordlike(tok: str) -> bool:
    if any(c.isdigit() for c in tok):
        return True  # numbers, prices, IDs (HP-101), times
    if re.fullmatch(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", tok) or re.search(r"[^\W_][/.][^\W_]", tok) or re.fullmatch(r"[A-Za-z]+(?:_[A-Za-z]+)+", tok):
        return True  # emails, URLs / file paths / domains, snake_case identifiers
    if not re.fullmatch(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*", tok):
        return False  # symbols mixed into a word: "x#k@q", "fo%o"
    if tok.isupper() and len(tok) <= 6:
        return True  # acronyms: HOA, MLS, CMA
    letters = tok.lower()
    if len(letters) > 24:
        return False
    if not all("a" <= c <= "z" for c in letters.replace("'", "").replace("’", "").replace("-", "")):
        return True  # non-ASCII letters: judged by the script check instead
    return len(letters) <= 3 or bool(re.search(r"[aeiouy]", letters)) and not re.search(r"[^aeiouy'’\-]{6,}", letters)


def _gibberish(text: str, language: str | None) -> str | None:
    toks = _tokens(text)
    if len(toks) >= 4:
        bad = [t for t in toks if not _is_wordlike(t)]
        if len(bad) / len(toks) > 0.3:
            return f"{len(bad)}/{len(toks)} tokens are not word-like (e.g. {', '.join(bad[:3])})"
    if language == "en":
        words = [t.lower() for t in toks if t.isalpha()]
        if len(words) >= 20:
            fw = sum(w in _FUNCTION_WORDS for w in words) / len(words)
            if fw < 0.05:
                return f"only {fw:.0%} common English words in {len(words)} words"
    return None


def _repetition(text: str) -> str | None:
    lines = [re.sub(r"\s+", " ", ln).strip().lower() for ln in text.splitlines()]
    counts: dict[str, int] = {}
    for ln in lines:
        if len(ln) >= 10:
            counts[ln] = counts.get(ln, 0) + 1
    worst = max(counts.items(), key=lambda kv: kv[1], default=("", 0))
    if worst[1] >= 3:
        return f"line repeated {worst[1]}x: {worst[0][:60]!r}"
    words = text.lower().split()
    grams = [" ".join(words[i:i + 6]) for i in range(len(words) - 5)]
    if len(grams) >= 30 and len(set(grams)) / len(grams) < 0.5:
        return f"only {len(set(grams))}/{len(grams)} distinct 6-word phrases (looping)"
    m = next((m for m in _RUN_RE.finditer(text) if any(c.isalnum() for c in m.group(1))), None)
    if m:
        return f"{m.group(1)!r} repeated {len(m.group(0)) // len(m.group(1))}x in a row"
    return None


def _garbled(text: str) -> str | None:
    bad = sum(1 for c in text if c == "�" or (unicodedata.category(c) in ("Cc", "Co", "Cs") and c not in "\n\r\t"))
    if bad >= 3 or (text and bad / len(text) > 0.01):
        return f"{bad} replacement/control characters"
    m = _MOJIBAKE_RE.search(text)
    if m:
        return f"mojibake (wrong text encoding): {m.group(0)!r}"
    return None


def _wrong_script(text: str, script: str | None) -> str | None:
    if script != "latin":
        return None
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 20:
        return None
    latin = sum(1 for c in letters if "LATIN" in unicodedata.name(c, ""))
    if latin / len(letters) < 0.7:
        return f"only {latin / len(letters):.0%} of letters are Latin script"
    return None


def _strip_fences(text: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())


def check_output(text: str, opts: dict) -> list[tuple[str, str]]:
    """All sanity problems in one output, as (flag, detail) pairs. Empty list = clean."""
    text = text or ""
    if not any(c.isalnum() for c in text):
        return [("empty", "no letters or digits")]
    found: list[tuple[str, str]] = []
    language = opts.get("language", "en")
    script = opts.get("script", "latin" if language in ("en", "es", "fr", "de", "it", "pt", "nl") else None)
    for flag, detail in (("gibberish", _gibberish(text, language)), ("repetition", _repetition(text)),
                         ("garbled_chars", _garbled(text)), ("wrong_script", _wrong_script(text, script))):
        if detail:
            found.append((flag, detail))
    m = _LEAK_RE.search(text)
    if m:
        found.append(("leaked_tokens", f"template/role marker {m.group(0).strip()!r}"))
    if text.count("```") % 2:
        found.append(("truncated", "unclosed ``` code block"))
    n = len(text.strip())
    if n < int(opts.get("min_chars", 1)):
        found.append(("too_short", f"{n} chars < {opts['min_chars']}"))
    if opts.get("max_chars") is not None and n > int(opts["max_chars"]):
        found.append(("too_long", f"{n} chars > {opts['max_chars']}"))
    fmt = opts.get("format")
    if fmt == "json":
        try:
            data = json.loads(_strip_fences(text))
            missing = [k for k in opts.get("json_keys") or [] if not isinstance(data, dict) or k not in data]
            if missing:
                found.append(("bad_format", f"JSON missing keys: {', '.join(missing)}"))
        except ValueError as e:
            found.append(("bad_format", f"invalid JSON: {e}"))
    elif fmt not in (None, "text"):
        found.append(("bad_format", f"unknown format {fmt!r} (use json or text)"))
    if opts.get("format_regex"):
        try:
            if not re.search(opts["format_regex"], text, re.S):
                found.append(("bad_format", f"does not match {opts['format_regex']!r}"))
        except re.error as e:
            found.append(("bad_format", f"bad format_regex: {e}"))
    return found


def parse_flags(reason: str) -> list[str]:
    """Flags from a sanity Score reason ("flags: a, b | details")."""
    if not reason.startswith("flags: "):
        return []
    return [f.strip() for f in reason[len("flags: "):].split("|")[0].split(",") if f.strip()]


@register("scorer", "sanity")
class Sanity(Scorer):
    gate_default = True  # a broken answer scores 0 for quality even if it contains the right fact; `gate: false` = report only
    _KEYS = ("language", "script", "min_chars", "max_chars", "format", "json_keys", "format_regex")

    def score(self, case: Case, resp: Response) -> Score:
        opts = {"max_chars": 8000, **{k: self.params[k] for k in self._KEYS if k in self.params},
                **{k: case.metadata[k] for k in self._KEYS if k in case.metadata}}
        found = check_output(resp.output, opts)
        if not found:
            return self.ok(1.0, "clean")
        flags = list(dict.fromkeys(f for f, _ in found))
        return self.ok(0.0, f"flags: {', '.join(flags)} | " + "; ".join(f"{f}: {d}" for f, d in found))
