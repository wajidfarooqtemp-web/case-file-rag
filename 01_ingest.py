import hashlib, json, re
from pathlib import Path

MAX_WORDS = 220          # split entries longer than this
OVERLAP_SENTENCES = 1    # sentences repeated between split pieces

PARTS = [
    (1, 6, "Case summary and chronology"),
    (7, 17, "Letters we sent"),
    (18, 22, "Their replies and documents"),
    (23, 33, "Lawyer version"),
]

MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
DATE = (r"\d{1,2}(?:\s+" + MONTH + r")?(?:\s+and\s+\d{1,2})?(?:\s+" + MONTH + r")?\s+20\d\d")
STARTERS = (r"(?:First two weeks|After 21 Mar|Late March|Late Oct|Late Nov|"
            r"April to August|Early March|From then until)")

HEADING = re.compile(r"^\d{1,2}\.\s+[A-Z][^.:\"?]{2,68}$")                 # "7. Arguments, in order of strength"
DOC     = re.compile(r"^\d{1,2}\.\s+(?:" + DATE + "|" + STARTERS + ")")     # "1. 13 April 2026: first email to HR"
ENTRY   = re.compile(r"^(?:" + DATE + "|" + STARTERS + ")")                 # "10 Apr 2026. Termination"
ITEM    = re.compile(r"^\d{1,2}\.\s+[A-Z]")                                 # "6. Consistency. He accepted..."
UNNUMBERED = {"The case in short", "The three papers that matter most", "Who is who",
              "Chronology", "What the papers prove, and what they do not",
              "What is still missing", "What to do next",
              "Drafted in this chat, send status not confirmed"}

def part_of(page):
    for a, b, name in PARTS:
        if a <= page <= b:
            return name
    return "Unknown"

def load_pages(path="case.txt"):
    raw = Path(path).read_text(encoding="utf-8")
    pieces = re.split(r"^=== PAGE (\d+) ===\s*$", raw, flags=re.M)
    return [(int(n), t.strip()) for n, t in zip(pieces[1::2], pieces[2::2])]

def classify(s):
    """Decide what a line is. Returns 'heading', 'doc', 'entry' or None (continuation)."""
    n = len(s.split())
    if s in UNNUMBERED or HEADING.match(s):
        return "heading"
    if n >= 4 and DOC.match(s):
        return "doc"
    if n >= 5 and (ENTRY.match(s) or ITEM.match(s)):   # 5+ words: ignores wrapped fragments like "10 April 2026."
        return "entry"
    return None

def read_entries():
    entries, cur, section, last_part = [], None, "", None
    for page, text in load_pages():
        part = part_of(page)
        if part != last_part:                      # new part: reset
            if cur:
                entries.append(cur)
            cur, section, last_part = None, "", part
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            kind = classify(s)
            if kind == "heading":
                section = s
            elif kind == "doc":
                section = s[:90]
            if kind or cur is None:                # start a new entry
                if cur:
                    entries.append(cur)
                cur = {"part": part, "section": section, "start": page, "end": page,
                       "title": " ".join(s.split()[:8]), "lines": []}
            cur["lines"].append(s)
            cur["end"] = page
    if cur:
        entries.append(cur)
    for e in entries:
        joined = " ".join(e.pop("lines"))
        e["text"] = re.sub(r"(?<=\w)-\s+(?=[a-z])", "-", joined)   # fix "one-to- one"
    return entries

def sentences(text):
    return re.split(r'(?<=[.!?])\s+(?=[A-Z\["“])', text)

def split_long(text):
    chunks, cur, n = [], [], 0
    for s in sentences(text):
        w = len(s.split())
        if cur and n + w > MAX_WORDS:
            chunks.append(" ".join(cur))
            cur = cur[-OVERLAP_SENTENCES:]
            n = sum(len(x.split()) for x in cur)
        cur.append(s)
        n += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks

def build_chunks():
    records = []
    for e in read_entries():
        bodies = split_long(e["text"]) if len(e["text"].split()) > MAX_WORDS else [e["text"]]
        for n, body in enumerate(bodies):
            pages = str(e["start"]) if e["start"] == e["end"] else f"{e['start']}-{e['end']}"
            label = " | ".join(x for x in [e["part"], e["section"], f"page {pages}"] if x)
            if n > 0:
                label += f" | continued from: {e['title']}"
            flags = ",".join(t for t in ["PAPER", "SAID", "ORAL", "CHECK", "CONFIRM", "HAVE"]
                             if f"[{t}" in body)
            records.append({
                "id": hashlib.md5(f"{label}{n}{body[:60]}".encode()).hexdigest(),
                "part": e["part"], "section": e["section"],
                "page_start": e["start"], "page_end": e["end"],
                "flags": flags,
                "text": f"[{label}]\n{body}",
            })
    return records

if __name__ == "__main__":
    recs = build_chunks()
    Path("chunks.jsonl").write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    lens = [len(r["text"].split()) for r in recs]
    print(f"{len(recs)} chunks | avg {sum(lens)//len(lens)} words | min {min(lens)} | max {max(lens)}")
    for part in dict.fromkeys(r["part"] for r in recs):
        print(f"  {part}: {sum(1 for r in recs if r['part'] == part)} chunks")
    mid = sum(1 for r in recs if r["text"].split("\n", 1)[1][:1].islower())
    print(f"Chunks starting mid-sentence: {mid}")
    shown = 0
    for r in recs:
        if "written feedback on Microsoft Teams" in r["text"] and shown < 3:
            print(f"\n--- chunk about the 8 April feedback ---\n{r['text'][:350]}")
            shown += 1
    for i in (len(recs) // 3, 2 * len(recs) // 3):
        print(f"\n--- sample chunk #{i} ---\n{recs[i]['text'][:450]}")