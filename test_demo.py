import os
os.environ.setdefault("CORPUS_DIR", "demo")
os.environ.setdefault("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
os.environ.setdefault("RERANK_MODEL", "none")
from rag import RAG

CHECKS = [
    ("Who signed the termination letter?", "benedict tallowmere"),
    ("When did she return the laptop?", "15 may 2025"),
    ("What did the 10 March feedback say?", "weekly reports"),
    ("What reference number did the labour complaint get?", "lab/2025/04417"),
    ("Was notice pay paid?", "not known"),
    ("What does Clause 12 say?", "clause 12"),
]
rag = RAG()
ok = 0
for q, needle in CHECKS:
    hit = any(needle in rag.chunks[i]["text"].lower() for i in rag.ranked(q)[:3])
    ok += hit
    print(("PASS  " if hit else "FAIL  ") + q)
print(f"{ok}/{len(CHECKS)} passed")