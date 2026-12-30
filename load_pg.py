# load_pg.py - turns demo/chunks.jsonl + demo/vectors.npy into load.sql
# Run from D:\rag-public:  python load_pg.py
import json
import numpy as np

# 1) Read the chunks (one JSON object per line) and the vectors (a 2-D numpy table).
chunks = [json.loads(line) for line in open("demo/chunks.jsonl", encoding="utf-8") if line.strip()]
vectors = np.load("demo/vectors.npy")

# 2) Safety check: row i of vectors.npy must belong to line i of chunks.jsonl.
#    We can only verify the counts match; if they differ, stop instead of loading wrong data.
assert len(chunks) == vectors.shape[0], f"{len(chunks)} chunks but {vectors.shape[0]} vectors"
dim = vectors.shape[1]          # e.g. 384: how many numbers per chunk
print("chunks:", len(chunks), "| numbers per vector:", dim)

def q(value):
    """Make a Python value into a SQL text literal. NULL if missing; ' doubled to ''."""
    if value is None:
        return "NULL"
    return "'" + str(value).replace("'", "''") + "'"

lines = [
    "CREATE EXTENSION IF NOT EXISTS vector;",
    "DROP TABLE IF EXISTS demo_chunks;",
    f"CREATE TABLE demo_chunks (id text PRIMARY KEY, part text, section text, page_start int, page_end int, flags jsonb, text text, embedding vector({dim}));",
]
for chunk, vec in zip(chunks, vectors):
    vec_text = "[" + ",".join(repr(float(x)) for x in vec) + "]"   # pgvector's text form: [0.1,0.2,...]
    lines.append(
        "INSERT INTO demo_chunks VALUES ("
        f"{q(chunk.get('id'))}, {q(chunk.get('part'))}, {q(chunk.get('section'))}, "
        f"{chunk.get('page_start') if chunk.get('page_start') is not None else 'NULL'}, "
        f"{chunk.get('page_end') if chunk.get('page_end') is not None else 'NULL'}, "
        f"{q(json.dumps(chunk.get('flags')))}::jsonb, {q(chunk.get('text'))}, '{vec_text}');"
    )
open("load.sql", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("wrote load.sql with", len(chunks), "rows")