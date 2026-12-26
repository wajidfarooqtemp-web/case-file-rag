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
NONRESPONSE = re.compile(
    r"\b(?:has|have|had|did|does)\s+not\s+(?:ever\s+|yet\s+)?(?:respond|responded|reply|replied|answer|answered)\b"
    r"|\bnever\s+(?:responded|replied|answered)\b|\bno\s+(?:reply|response)\b|\bunanswered\b"
    r"|\bwithout\s+(?:a\s+)?(?:reply|response)\b", re.I)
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


def repair_quotes(text, chunks):
    """Remove the quotation marks around words that are not word for word in the sources.
    The words stay, but they no longer pretend to be a quotation. Returns (new_text, how_many)."""
    pool = " " + _words(" ".join(c["text"] for c in chunks)) + " "
    count = [0]

    def fix(m):
        for piece in re.split(r"\u2026|\.\.\.", m.group(1)):
            w = _words(piece)
            if len(w.split()) >= MIN_QUOTE_WORDS and " " + w + " " not in pool:
                count[0] += 1
                return m.group(1)                  # same words, no quotation marks
        return m.group(0)
    return QUOTE.sub(fix, text), count[0]


ORG_WORDS = {"limited", "private", "technologies", "company", "india", "ltd", "inc", "office", "commissioner",
             "department", "authority", "bank", "services", "team"}


def check_roles(text, chunks):
    """'Name (Role)' in the answer: the role words must appear near that name somewhere in the sources.
    Only person-sized names (2 or 3 capitalised words, none an organisation word) are judged."""
    pool = _words(" ".join(c["text"] for c in chunks)).split()
    bad = []
    for name, role in re.findall(r"((?:[A-Z][a-z]+ ){1,4}[A-Z][a-z]+) \(([^)]{2,40})\)", unicodedata.normalize("NFKC", text)):
        n, r = _words(name).split(), set(_words(role).split())
        if len(n) > 3 or ORG_WORDS & set(n):
            continue
        spots = [i for i in range(len(pool) - len(n) + 1) if pool[i:i + len(n)] == n]
        if spots and not any(r <= set(pool[max(0, i - 25):i + len(n) + 25]) for i in spots):
            bad.append(f"{name} ({role})")
    return (["a role in the answer is not next to that name in the sources: " + ", ".join(bad[:3])] if bad else [])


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


def check_nonresponse(text):
    """'Has not responded' is often wrong or incomplete: a late reply is still a reply."""
    sents = _sentences(text)
    flagged = [s.strip()[:80] for i, s in enumerate(sents) if NONRESPONSE.search(s) and not _hedged(sents, i)]
    return (["says there was no reply or response; check who, when and until when, because a late reply is still a reply: "
             + " || ".join(flagged[:2])] if flagged else [])


SHORT_MONTHS = {"jan": "january", "feb": "february", "mar": "march", "apr": "april", "jun": "june", "jul": "july",
                "aug": "august", "sep": "september", "sept": "september", "oct": "october", "nov": "november",
                "dec": "december"}
DATE = re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{4})\b")
MISSING = re.compile(r"not (?:provided|detailed|reproduced|included|shown|stated|available)|no content|"
                     r"not in the sources|not among the sources|no document in the file shows what|exact wording", re.I)


def _dates(text):
    out = set()
    for d, mon, y in DATE.findall(unicodedata.normalize("NFKC", text)):
        m = mon.lower()
        out.add((int(d), SHORT_MONTHS.get(m, m), int(y)))
    return out


def check_gaps(text, chunks, all_chunks):
    """If a line says 'content not provided' for a date, but the file has a section for that date that was
    never sent to the model, say so. This catches 'not in the sources' that is really 'not retrieved'."""
    sent = {c["text"] for c in chunks}
    found = []
    for line in re.split(r"\n+", text):
        if not MISSING.search(line):
            continue
        for d in _dates(line):
            for c in all_chunks:
                if c["text"] in sent:
                    continue
                title = (c.get("section") or "") + " " + c["text"].split("\n", 1)[0]
                if d in _dates(title):
                    label = (c.get("section") or c["text"].split("\n", 1)[0])[:70]
                    found.append(f"{label} (page {c.get('page_start', '?')})")
    found = sorted(set(found))
    return (["a line says the content is missing, but the file has a section for that date that was NOT sent to the model: "
             + "; ".join(found[:4]) + ". Ask about it directly."] if found else [])


def check(text, chunks, all_chunks=()):
    """Run every check. Never raises: a broken check becomes a warning instead of a crash."""
    out = []
    for name, fn in (("quotes", lambda: check_quotes(text, chunks)),
                     ("company sources", lambda: check_company_sources(text, chunks)),
                     ("roles", lambda: check_roles(text, chunks)),
                     ("opinions", lambda: check_opinions(text)),
                     ("non-response", lambda: check_nonresponse(text)),
                     ("gaps", lambda: check_gaps(text, chunks, all_chunks))):
        try:
            out += fn()
        except Exception as exc:                 # keep the answer even if one check fails
            out.append(f"guard '{name}' failed: {str(exc)[:80]}")
    return out
