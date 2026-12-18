"""Pure text-processing helpers — no UI, no engine, no I/O."""

import functools
import re

# ── Whisper artefact cleanup ───────────────────────────────────────────────────

def clean(text: str) -> str:
    """Remove filler artefacts Whisper inserts at pauses."""
    text = text.replace("…", " ").replace("...", " ")
    return re.sub(r"  +", " ", text).strip()


# ── Voice command → markdown substitutions ────────────────────────────────────
# Commands are matched case-insensitively.  "heading" / "Überschrift" fire only
# at the start of a segment to avoid accidental matches in natural speech.

_CMDS: list[tuple] = [
    # ── Structural ────────────────────────────────────────────────────────────
    (re.compile(r"[ \t]*\bnewline[.,]?\s*",          re.I),       "\n"),
    (re.compile(r"[ \t]*\bneue\s+zeile[.,]?\s*",     re.I),       "\n"),
    (re.compile(r"[ \t]*\bneuzeile[.,]?\s*",         re.I),       "\n"),   # small-model merges the two words
    (re.compile(r"[ \t]*\bnew\s+paragraph[.,]?\s*",  re.I),       "\n\n"),
    (re.compile(r"[ \t]*\bneuer?\s+absatz[.,]?\s*",  re.I),       "\n\n"),
    (re.compile(r"(?:^|\s+)heading[.,]?\s+",      re.I | re.M), "\n\n# "),
    (re.compile(r"(?:^|\s+)überschrift[.,]?\s+",  re.I | re.M), "\n\n# "),

    # ── Ordinal list markers (DE + EN) ────────────────────────────────────────
    # Run before punctuation so "erstens komma" -> "\n1. , " (the marker must not
    # swallow punctuation that follows it).
    (re.compile(r"(?:^|\s+)\berstens\b[,.]?[ \t]*",      re.I), "\n1. "),
    (re.compile(r"(?:^|\s+)\bzweitens\b[,.]?[ \t]*",     re.I), "\n2. "),
    (re.compile(r"(?:^|\s+)\bdrittens\b[,.]?[ \t]*",     re.I), "\n3. "),
    (re.compile(r"(?:^|\s+)\bviertens\b[,.]?[ \t]*",     re.I), "\n4. "),
    (re.compile(r"(?:^|\s+)\bfünftens\b[,.]?[ \t]*",     re.I), "\n5. "),
    (re.compile(r"(?:^|\s+)\bsechstens\b[,.]?[ \t]*",    re.I), "\n6. "),
    (re.compile(r"(?:^|\s+)\bsiebe?n?t?e?ns?\b[,.]?[ \t]*",   re.I), "\n7. "),
    (re.compile(r"(?:^|\s+)\bachtens\b[,.]?[ \t]*",      re.I), "\n8. "),
    (re.compile(r"(?:^|\s+)\bneuntens\b[,.]?[ \t]*",     re.I), "\n9. "),
    (re.compile(r"(?:^|\s+)\bzehntens\b[,.]?[ \t]*",     re.I), "\n10. "),
    (re.compile(r"(?:^|\s+)\bfirst(?:ly)?\b[,.]?[ \t]*", re.I), "\n1. "),
    (re.compile(r"(?:^|\s+)\bsecond(?:ly)?\b[,.]?[ \t]*",re.I), "\n2. "),
    (re.compile(r"(?:^|\s+)\bthird(?:ly)?\b[,.]?[ \t]*", re.I), "\n3. "),
    (re.compile(r"(?:^|\s+)\bfourth(?:ly)?\b[,.]?[ \t]*",re.I), "\n4. "),
    (re.compile(r"(?:^|\s+)\bfifth(?:ly)?\b[,.]?[ \t]*", re.I), "\n5. "),
    (re.compile(r"(?:^|\s+)\bsixth(?:ly)?\b[,.]?[ \t]*", re.I), "\n6. "),
    (re.compile(r"(?:^|\s+)\bseventh(?:ly)?\b[,.]?[ \t]*",re.I),"\n7. "),
    (re.compile(r"(?:^|\s+)\beighth(?:ly)?\b[,.]?[ \t]*",re.I), "\n8. "),
    (re.compile(r"(?:^|\s+)\bninth(?:ly)?\b[,.]?[ \t]*", re.I), "\n9. "),
    (re.compile(r"(?:^|\s+)\btenth(?:ly)?\b[,.]?[ \t]*",re.I), "\n10. "),

    # ── Punctuation (DE + EN) ─────────────────────────────────────────────────
    # Surrounding horizontal whitespace is consumed so "wichtig komma" -> "wichtig,";
    # newlines are deliberately not matched so paragraph breaks survive.
    (re.compile(r"[ \t]*\bpunkt\b[.,]?[ \t]*",           re.I), ". "),
    (re.compile(r"[ \t]*\bperiod\b[.,]?[ \t]*",          re.I), ". "),
    (re.compile(r"[ \t]*\bkomma\b[.,]?[ \t]*",           re.I), ", "),
    (re.compile(r"[ \t]*\bcomma\b[.,]?[ \t]*",           re.I), ", "),
    (re.compile(r"[ \t]*\bfragezeichen\b[.,]?[ \t]*",    re.I), "? "),
    (re.compile(r"[ \t]*\bquestion\s+mark\b[.,]?[ \t]*", re.I), "? "),
    (re.compile(r"[ \t]*\bbindestrich\b[.,]?[ \t]*",     re.I), "-"),
    (re.compile(r"[ \t]*\bhyphen\b[.,]?[ \t]*",          re.I), "-"),
    (re.compile(r"[ \t]*\bdash\b[.,]?[ \t]*",            re.I), "-"),
    (re.compile(r"[ \t]*\bausrufezeichen\b[.,]?[ \t]*",  re.I), "! "),
    (re.compile(r"[ \t]*\bexclamation\s+mark\b[.,]?[ \t]*", re.I), "! "),
    (re.compile(r"[ \t]*\bdoppelpunkt\b[.,]?[ \t]*",     re.I), ": "),
    (re.compile(r"[ \t]*\bcolon\b[.,]?[ \t]*",           re.I), ": "),
    (re.compile(r"[ \t]*\bsemikolon\b[.,]?[ \t]*",       re.I), "; "),
    (re.compile(r"[ \t]*\bsemicolon\b[.,]?[ \t]*",       re.I), "; "),

]


def apply_commands_full(text: str) -> str | None:
    """Apply all voice-command substitutions across the entire text at once.

    Used for post-processing after recording ends.  Every occurrence
    throughout the text is replaced — no windowing or length limit.
    Returns the modified string, or None if nothing changed.
    """
    new_text = text
    for pattern, replacement in _CMDS:
        new_text = pattern.sub(replacement, new_text)
    new_text = re.sub(r"\n{3,}", "\n\n", new_text)
    if new_text == text:
        return None
    return new_text


# ── Prompt-leak removal ────────────────────────────────────────────────────────

@functools.lru_cache(maxsize=8)
def _prompt_pattern(prompt: str) -> re.Pattern[str]:
    return re.compile(re.escape(prompt), re.IGNORECASE)


def strip_prompt_leak(text: str, prompt: str) -> str:
    """Remove the Whisper static_init_prompt if Whisper hallucinates it back."""
    if not prompt or not text:
        return text
    text = _prompt_pattern(prompt).sub(" ", text)
    return re.sub(r"  +", " ", text).strip()
