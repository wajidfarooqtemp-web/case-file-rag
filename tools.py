"""Tools for the agent phase.

Each tool takes plain inputs and returns a plain dict. Bad input never crashes a
tool: it returns {"error": "..."} so an agent can read the message and try again.
"""
from rag import RAG, FILTERS

SEARCH_K = 5               # chunks returned by search_case
MAX_QUERY_CHARS = 300
MAX_PAGES_PER_CALL = 5     # widest range read_pages accepts
MAX_CHUNKS_PER_CALL = 12   # read_pages stops here and says "truncated"

_rag = None


def set_rag(rag):
    """Reuse a RAG object that already exists (for example the one app.py created)."""
    global _rag
    _rag = rag


def get_rag():
    """Return the shared RAG object, creating it the first time (loads the models)."""
    global _rag
    if _rag is None:
        _rag = RAG()
    return _rag


def _resolve_part(part, rag):
    """Turn a short name like 'company' into the real part name. Returns (name, error)."""
    if part is None:
        return None, None
    text = str(part).strip()
    if not text or text.lower() in ("none", "all", "any"):
        return None, None
    key = text.lower().rstrip(":")
    for prefix, name in FILTERS.items():
        if key == prefix.rstrip(":") or key == name.lower():
            return name, None
    valid = sorted({c["part"] for c in rag.chunks})
    short = ", ".join(p.rstrip(":") for p in FILTERS)
    return None, f"Unknown part '{text}'. Use one of: {', '.join(valid)} (short names: {short})."


def _pack(chunk, rank=None):
    start, end = chunk["page_start"], chunk["page_end"]
    out = {
        "id": chunk["id"],
        "part": chunk["part"],
        "section": chunk.get("section", ""),
        "pages": str(start) if start == end else f"{start}-{end}",
        "page_start": start,
        "page_end": end,
        "flags": chunk.get("flags", ""),
        "text": chunk["text"],
    }
    if rank is not None:
        out = {"rank": rank, **out}
    return out


def search_case(query, part=None):
    """Top 5 reranked chunks for a query, optionally limited to one part of the file."""
    rag = get_rag()
    q = str(query or "").strip()
    if not q:
        return {"error": "query is empty. Give a short question or keywords."}
    note = None
    if len(q) > MAX_QUERY_CHARS:
        q, note = q[:MAX_QUERY_CHARS], f"query was shortened to {MAX_QUERY_CHARS} characters"
    name, err = _resolve_part(part, rag)
    if err:
        return {"error": err}
    ids = rag.ranked(q, name)[:SEARCH_K]
    out = {"tool": "search_case", "query": q, "part": name or "all parts",
           "results": [_pack(rag.chunks[i], rank) for rank, i in enumerate(ids, start=1)]}
    if note:
        out["note"] = note
    return out


def read_pages(start, end=None):
    """Every chunk that overlaps the page range start..end, in reading order."""
    rag = get_rag()
    try:
        s = int(start)
        e = s if end is None else int(end)
    except (TypeError, ValueError):
        return {"error": "start and end must be whole page numbers, for example read_pages(26, 27)."}
    last = max(c["page_end"] for c in rag.chunks)
    if s < 1 or e < 1 or s > last or e > last:
        return {"error": f"Pages must be between 1 and {last}."}
    if e < s:
        return {"error": "end must be the same as or after start."}
    if e - s + 1 > MAX_PAGES_PER_CALL:
        return {"error": f"Ask for at most {MAX_PAGES_PER_CALL} pages at a time."}
    hits = sorted((c["page_start"], i) for i, c in enumerate(rag.chunks)
                  if c["page_start"] <= e and c["page_end"] >= s)
    chosen = [rag.chunks[i] for _, i in hits[:MAX_CHUNKS_PER_CALL]]
    return {"tool": "read_pages", "pages": str(s) if s == e else f"{s}-{e}",
            "count": len(chosen), "truncated": len(hits) > MAX_CHUNKS_PER_CALL,
            "results": [_pack(c) for c in chosen]}


TOOLS = {"search_case": search_case, "read_pages": read_pages}

TOOL_HELP = """search_case(query, part): returns the 5 best chunks for the query. part is optional: company, letters, summary or lawyer.
read_pages(start, end): returns every chunk on those PDF pages, in reading order (at most 5 pages per call)."""