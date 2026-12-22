"""Builds the public demo index from demo_data/demo_case.txt (a fictional document)."""
import hashlib, json, os, re
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

SRC = Path("demo_data/demo_case.txt")
OUT = Path("demo")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
PART = "Demo case file"
MIN_WORDS = 25
FLAGS = ["PAPER", "SAID", "ORAL", "CHECK", "CONFIRM", "HAVE"]


def blocks():
    raw = SRC.read_text(encoding="utf-8")
    pieces = re.split(r"^=== PAGE (\d+) ===\s*$", raw, flags=re.M)
    section = ""
    for page, body in zip(pieces[1::2], pieces[2::2]):
        for block in re.split(r"\n\s*\n", body.strip()):
            block = " ".join(block.split())
            if not block:
                continue
            if block.startswith("# "):
                section = block[2:].strip()
                continue
            yield int(page), section, block


def build():
    records, buf = [], None

    def flush():
        nonlocal buf
        if not buf:
            return
        body = "\n".join(buf["texts"])
        pages = str(buf["p0"]) if buf["p0"] == buf["p1"] else f"{buf['p0']}-{buf['p1']}"
        label = f"{PART} | {buf['section']} | page {pages}"
        records.append({
            "id": hashlib.md5(f"{label}{body[:60]}".encode()).hexdigest(),
            "part": PART, "section": buf["section"],
            "page_start": buf["p0"], "page_end": buf["p1"],
            "flags": ",".join(f for f in FLAGS if f"[{f}" in body),
            "text": f"[{label}]\n{body}"})
        buf = None

    for page, section, text in blocks():
        if buf and (buf["section"] != section or buf["p1"] != page or buf["words"] >= MIN_WORDS):
            flush()
        if buf is None:
            buf = {"section": section, "p0": page, "p1": page, "texts": [], "words": 0}
        buf["texts"].append(text)
        buf["p1"] = page
        buf["words"] += len(text.split())
    flush()
    return records


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    recs = build()
    model = TextEmbedding(EMBED_MODEL)
    vecs = np.array(list(model.embed([r["text"] for r in recs])), dtype="float32")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    (OUT / "chunks.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
    np.save(OUT / "vectors.npy", vecs)
    (OUT / "meta.json").write_text(json.dumps({"embed_model": EMBED_MODEL, "chunks": len(recs)}), encoding="utf-8")
    print(f"{len(recs)} chunks, {vecs.shape[1]} numbers each, model {EMBED_MODEL}")