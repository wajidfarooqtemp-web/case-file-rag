"""Answer checks that run as plain code (no LLM), so they cannot hallucinate.
Each check only adds a warning to the answer. None of them rewrites the answer."""
import re
import unicodedata

THEIRS = "Their replies and documents"   # the only part that holds the other side's own words
# A company word followed (on the same line) by a verb of saying or doing: "the company terminated", "HR replied".
# "the employee -> HR" in a table, where HR is only the recipient, does not match.
COMPANY_WORDS = re.compile(
    r"\b(?:the company|company(?:'s|\u2019s)?|hr|human resources|the employer|management)\b[^.\n|]{0,40}?"
    r"\b(?:said|says|stated|states|replied|replies|wrote|gave|gives|claims?|claimed|explained|terminated|"
    r"dismissed|issued|sent|told|confirmed|repeated|denied|reason)\b", re.I)
OPINION_WORDS = re.compile(
    r"\b(?:inconsisten\w*|contradict\w*|unfair\w*|unlawful\w*|illegal\w*|wrongful\w*|"
    r"retaliat\w*|discriminat\w*|breach\w*|violat\w*)", re.I)
HEDGES = ("position is", "'s position", "can argue", "could argue", "argues", "argue that", "according to",
          "the lawyer version", "no document in the file", "no document shows", "rests only",
          "still needs", "[said]", "[oral]", "[check]", "[confirm]", "unconfirmed")
QUOTE = re.compile(r"[\u201c\"]([^\u201d\"]{12,}?)[\u201d\"]")
MIN_QUOTE_WORDS = 3


def _words(text):
    """Lowercase letters and digits only, so curly quotes, dashes and spacing cannot cause a mismatch."""
    t = unicodedata.normalize("NFKC", text)
    return " ".join(re.findall(r"[a-z0-9]+", t.lower()))


def _sentences(text):
    # split on sentence ends AND on line breaks, so each table row or bullet is checked on its own
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", unicodedata.normalize("NFKC", text)) if s.strip()]


def _hedged(sentences, i):
    window = (sentences[i] + " " + (sentences[i + 1] if i + 1 < len(sentences) else "")).lower().replace("\u2019", "'")
    return any(h in window for h in HEDGES)


def check_quotes(text, chunks):
    """Words inside quotation marks must appear, word for word, in at least one source."""
    pool = " " + _words(" ".join(c["text"] for c in chunks)) + " "
    bad = []
    for m in QUOTE.finditer(text):
        for piece in re.split(r"\u2026|\.\.\.", m.group(1)):     # 'a ... b' is two quotes
            w = _words(piece)
            if len(w.split()) >= MIN_QUOTE_WORDS and " " + w + " " not in pool:
                bad.append(piece.strip()[:60])
    return (["quoted words not found word for word in the sources: " + " || ".join(bad[:2])] if bad else [])


def check_company_sources(text, chunks):
    """A sentence about what the company or HR said must cite at least one source of their own."""
    sents = _sentences(text)
    flagged = []
    for i, s in enumerate(sents):
        if not COMPANY_WORDS.search(s) or _hedged(sents, i):
            continue
        nums = [int(n) for n in re.findall(r"\[S(\d+)\]", s)]
        real = [n for n in nums if 1 <= n <= len(chunks)]
        if real and not any(chunks[n - 1].get("part") == THEIRS for n in real):
            flagged.append(s.strip()[:80])
    return (["a statement about the company cites only the employee's side, not their own documents: " + " || ".join(flagged[:2])]
            if flagged else [])


def check_opinions(text):
    """Words like 'inconsistent' or 'unlawful' stated as fact, with no 'can argue' or 'position' wording."""
    unquoted = QUOTE.sub(" ", unicodedata.normalize("NFKC", text))     # a word inside a quote is the source's, not ours
    sents = _sentences(unquoted)
    flagged = [s.strip()[:80] for i, s in enumerate(sents) if OPINION_WORDS.search(s) and not _hedged(sents, i)]
    return (["a conclusion is stated as fact, not as the employee's argument: " + " || ".join(flagged[:2])] if flagged else [])


def check(text, chunks):
    """Run every check. Never raises: a broken check becomes a warning instead of a crash."""
    out = []
    for name, fn in (("quotes", lambda: check_quotes(text, chunks)),
                     ("company sources", lambda: check_company_sources(text, chunks)),
                     ("opinions", lambda: check_opinions(text))):
        try:
            out += fn()
        except Exception as exc:                 # keep the answer even if one check fails
            out.append(f"guard '{name}' failed: {str(exc)[:80]}")
    return out
