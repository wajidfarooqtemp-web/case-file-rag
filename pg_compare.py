# pg_compare.py - same question, two searches (numpy vs Postgres), compare the top 5.
# Run from D:\rag-project:  python pg_compare.py "your question"
import json, subprocess, sys
import numpy as np
from fastembed import TextEmbedding

question = sys.argv[1] if len(sys.argv) > 1 else "What happened to the employee?"

# 1) Turn the question into 384 numbers with the same model the demo uses.
model = TextEmbedding("BAAI/bge-small-en-v1.5")
qvec = np.array(list(model.query_embed(question))[0], dtype="float64")

# 2) numpy search: cosine similarity = dot product / (length * length), highest = closest.
chunks = [json.loads(l) for l in open("demo/chunks.jsonl", encoding="utf-8") if l.strip()]
vectors = np.load("demo/vectors.npy").astype("float64")
sims = vectors @ qvec / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(qvec))
numpy_top = [chunks[i]["id"] for i in np.argsort(-sims)[:5]]   # -sims so highest comes first

# 3) Postgres search: send the SQL to psql inside the container through stdin.
vec_text = "[" + ",".join(repr(float(x)) for x in qvec) + "]"
sql = f"SELECT id FROM demo_chunks ORDER BY embedding <=> '{vec_text}' LIMIT 5;"
out = subprocess.run(
    ["docker", "exec", "-i", "pgvec", "psql", "-U", "postgres", "-t", "-A"],  # -t no header, -A no padding
    input=sql, capture_output=True, text=True, encoding="utf-8",
).stdout
pg_top = [line.strip() for line in out.splitlines() if line.strip()]

# 4) Compare.
print("question :", question)
for rank, (a, b) in enumerate(zip(numpy_top, pg_top), 1):
    print(rank, "numpy", a[:8], "| postgres", b[:8], "| same" if a == b else "| DIFFERENT")
print("RESULT:", "MATCH" if numpy_top == pg_top else "MISMATCH")