<h1 align="center">Case File RAG</h1>

<p align="center">
  Question answering over long documents, with page citations.<br>
  Hybrid search (embeddings + BM25), optional reranking, an optional tool-using agent, and answer checks.
</p>

<p align="center">
  <a href="https://case-file-rag.onrender.com"><img alt="Live demo" src="https://img.shields.io/badge/live%20demo-Render-46E3B7"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-non--root%20image-2496ED">
  <img alt="PostgreSQL" src="https://img.shields.io/badge/PostgreSQL-pgvector%20(optional)-4169E1">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
</p>

A Python retrieval augmented generation project for answering questions about structured case files with page references. It supports direct answers and a tool using agent that can search passages and read page ranges.

| | Private mode (my laptop) | Public demo (hosted) |
| --- | --- | --- |
| Document | A real, sensitive case file. It is not in this repository. | A fictional case file in `demo_data/` |
| Embeddings | 768-number model, `snowflake/snowflake-arctic-embed-m` | Small model, `BAAI/bge-small-en-v1.5` |
| Reranker | Cross-encoder, optional | None |
| Agent | Optional (`ENABLE_AGENT=1`), chosen per question by a router | Off |
| Model provider | Groq, with Gemini as backup | Same, sent fictional text only |

## Demo

Live demo: https://case-file-rag.onrender.com

The demo uses a fictional case file and a smaller embedding model. The local setup supports a larger embedding model, reranking and the agent. The hosted demo configuration uses direct answers by default. Agent mode is available in the project; whether it runs on the hosted site depends on its configuration.

## How it works

```mermaid
flowchart LR
    D["Document"] --> T["Text extraction<br/>00_pdf_to_text.py"]
    T --> C["Chunks with section<br/>and page labels<br/>01_ingest.py"]
    C --> E["Embeddings<br/>02_index.py"]
    E --> V[("Vectors<br/>numpy file (default)<br/>or PostgreSQL pgvector")]
    Q["Question"] --> R{"Router"}
    R -->|direct| S["Hybrid search<br/>vectors + BM25<br/>rank fusion"]
    R -->|"agent (private mode)"| A["Agent<br/>search_case, read_pages"]
    A --> S
    V --> S
    C --> S
    S --> K["Optional reranker"]
    K --> L["Language model<br/>Groq, then Gemini"]
    L --> G["Answer checks<br/>citations, quotes, figures, roles"]
    G --> O["Answer with citations"]
```

Vector search matches similar meanings. BM25 ranks passages by matching words. Hybrid search combines both rankings. The reranker compares the question with each candidate passage and orders the results.

The agent can make additional searches or read a page range before answering. A router selects the direct or agent path. The agent has a limit on its tool calls.

## Project files

| File | Purpose |
| --- | --- |
| `00_pdf_to_text.py` | Extract text with page markers |
| `01_ingest.py` | Split text into labelled chunks |
| `02_index.py` | Build the vector index |
| `rag.py` | Retrieve passages and generate cited answers |
| `tools.py` | Provide search and page reading tools |
| `agent.py` | Route questions and run the agent loop |
| `llm_chain.py` | Connect to the language model providers, with automatic fallback to a backup provider and an optional daily call cap |
| `guards.py` | Answer checks: quotes, roles, company-sourced claims, opinions, missing documents |
| `build_demo.py` | Build the fictional demo index |
| `app.py` | Run the browser interface |
| `test_guard.py` | Test the answer checks |
| `test_demo.py` | Check retrieval on the fictional demo |
| `stress_demo.py` | Run adversarial questions against the demo |
| `load_pg.py` | Turn the demo chunks and vectors into a SQL file for PostgreSQL (optional) |
| `pg_compare.py` | Check that PostgreSQL and the numpy file return the same top results (optional) |
| `storage_test.py` | Upload, list and download one file in an S3-compatible store (practice) |
| `Dockerfile` | Build the demo as a container that runs as a non-root user |

## Run the fictional demo

Use Python in a project virtual environment. In a separate PowerShell terminal, run the following commands from the project folder.

```powershell
python -m pip install -r requirements.txt
$env:EMBED_MODEL="BAAI/bge-small-en-v1.5"
$env:CORPUS_DIR="demo"
$env:RERANK_MODEL="none"
$env:ENABLE_AGENT="0"
python build_demo.py
python test_demo.py
$env:PUBLIC_DEMO="1"
python app.py
```

The answer step needs a language model provider. Create a `.env` file in the project folder containing `GROQ_API_KEY=` followed by your key, and `GROQ_MODELS=openai/gpt-oss-120b`. The first run may download the embedding model. Open the local address printed by the app.

## Run the local pipeline

For a new document, extract its text, build chunks and create the index in that order.

```powershell
python 00_pdf_to_text.py
python 01_ingest.py
python 02_index.py
python rag.py
```

Run `python agent.py` to use the agent interface.

## Optional PostgreSQL (pgvector) backend

By default the vector half of the search reads `vectors.npy`. Setting `VECTOR_STORE=pgvector` makes it ask PostgreSQL instead. Keyword search, rank fusion, reranking, the model and the answer checks are unchanged.

```mermaid
flowchart LR
    Q["Question"] --> EM["Embed the question"]
    EM --> SW{"VECTOR_STORE"}
    SW -->|"numpy (default)"| NP["vectors.npy<br/>in memory"]
    SW -->|pgvector| PG[("PostgreSQL<br/>read-only user")]
    NP --> RANK["Closest chunks"]
    PG --> RANK
    PG -. "if the query fails" .-> NP
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `VECTOR_STORE` | `numpy` | `numpy` or `pgvector` |
| `PG_HOST`, `PG_PORT` | `127.0.0.1`, `5433` | Where PostgreSQL listens |
| `PG_USER` | `rag_reader` | A read-only database user |
| `PG_PASSWORD` | none | Required in `pgvector` mode |
| `PG_DB`, `PG_TABLE` | `postgres`, `demo_chunks` | Database and table name |

How it behaves:
- The database driver (`pg8000`) is imported only in `pgvector` mode, so the default setup needs nothing extra.
- At start-up the app compares the number of table rows with the number of chunks and stops if they differ, as it already does for `vectors.npy`.
- If a query fails, the app prints a note and uses `vectors.npy`, so a question still gets an answer.
- On the fictional demo, the two backends returned the same top results for the questions I checked (`pg_compare.py` shows this for any question you give it). The table holds 18 chunks. This is not a scale test.
- The real case file is never loaded into PostgreSQL. Only the fictional demo is.

## Docker

The `Dockerfile` builds the fictional demo and runs it as a non-root user (`appuser`), so the app cannot change its own files.

```powershell
docker build -t case-file-rag .
docker run --rm -p 8000:8000 --env-file demo.env case-file-rag
```

`demo.env` holds `GROQ_API_KEY=` and `GROQ_MODELS=`. Keep it outside the repository. The key is read when the container starts and is not stored in the image. Then open `http://localhost:8000`.

## Local practice setup (Docker, optional)

These steps run on one laptop. The hosted demo does not use them. `pip install boto3 pg8000` is needed for them, and those two libraries are not in `requirements.txt` on purpose.

```mermaid
flowchart TB
    subgraph L["One laptop, Docker"]
        PGS[("PostgreSQL + pgvector<br/>fictional demo chunks")]
        S3[("SeaweedFS<br/>S3-compatible storage")]
        APPC["App container<br/>runs as appuser"]
    end
    APPC -. "optional: VECTOR_STORE=pgvector" .-> PGS
```

**PostgreSQL with pgvector**

```powershell
docker run --name pgvec -d -p 127.0.0.1:5433:5432 -e POSTGRES_PASSWORD=<admin-password> pgvector/pgvector:pg17
python load_pg.py
Get-Content load.sql -Encoding UTF8 | docker exec -i pgvec psql -U postgres
```

Then create a read-only user, so the app can read chunks but never change them:

```sql
CREATE ROLE rag_reader LOGIN PASSWORD '<reader-password>';
GRANT CONNECT ON DATABASE postgres TO rag_reader;
GRANT USAGE ON SCHEMA public TO rag_reader;
GRANT SELECT ON demo_chunks TO rag_reader;
```

Check the result with `python pg_compare.py "your question"`. It prints the top 5 from numpy and from PostgreSQL side by side, and `RESULT: MATCH` or `MISMATCH`. `load.sql` is generated and can be deleted.

**S3-compatible object storage (SeaweedFS)**

```powershell
docker run -d --name seaweed -p 127.0.0.1:8333:8333 -v seaweed_data:/data -e AWS_ACCESS_KEY_ID=<key> -e AWS_SECRET_ACCESS_KEY=<secret> chrislusf/seaweedfs server -s3 -dir=/data
$env:S3_ACCESS_KEY = "<key>"
$env:S3_SECRET_KEY = "<secret>"
python storage_test.py
```

`storage_test.py` creates a bucket, uploads `demo_data/demo_case.txt`, lists it, downloads it again and compares a SHA-256 fingerprint of both copies. It prints `STORAGE OK` when they match. The app does not read from this store.

## Cost control

Setting `MAX_LLM_CALLS_PER_DAY` caps the model calls the app makes per day. At 80% it prints a note and at 100% it refuses further calls until the next day. Unset or `0` means no cap. The count is in memory and resets when the service restarts. This is separate from the per-visitor and global question limits.

## Privacy and safety

The public demo runs only on a fictional document, so the hosted demo sends only fictional text to the language model providers. The original case file, its index and its logs are not in this repository. API keys are held by the host as environment variables, never in the code. In public mode (`PUBLIC_DEMO=1`) the app refuses to start if `CORPUS_DIR` is unset or points at the project folder. This is a second safeguard, because no private data is in this repository at all. Requests are rate limited per visitor and per day, with a global daily cap. Answers are checked for citations, unsupported figures, firm negative claims and prompt leaks. These checks reduce errors but cannot catch every one.

## Security

The web app is a small standard-library Python server. Its design follows the OWASP Top 10 and the OWASP Top 10 for LLM applications.

| Risk | What the app does |
| --- | --- |
| Cross-site scripting (injection) | All text from users and from the model is inserted with `textContent`, never as HTML. A strict Content Security Policy allows only the page's own script and style, identified by hash, and blocks everything else. |
| Security misconfiguration | Headers set on every response: Content Security Policy, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `Cross-Origin-Opener-Policy`, and HSTS on the hosted demo. Responses are not cached. Errors shown to users are generic. |
| Broken access control | Private mode needs a password, compared in constant time with a delay after a wrong try. The public demo refuses to start unless `CORPUS_DIR` points away from the project folder. |
| Insecure design, resource abuse | Request size limit, question length limit, JSON content type required, connection timeout, per-visitor and global daily rate limits. |
| Secrets | Keys exist only in environment variables. A publishing script scans every file for banned words and key-like text before anything is copied to the public folder. |
| Vulnerable components | Direct dependencies are pinned. A dependency audit (`pip-audit`) reported one issue, in the image library Pillow, which this app never uses for images. No fixed release existed at the time. |
| Prompt injection (LLM) | Retrieved text is passed to the model as data, with instructions to ignore commands inside it. A stress test includes a hostile instruction hidden in a source passage. |
| Insecure output handling (LLM) | Model output is shown as plain text, and answers are checked for missing citations, unsupported figures and prompt leaks. |

Known limits: the per-visitor rate limit trusts the forwarded address header and could be bypassed by a determined client, so the global daily cap is the real backstop. Counts are kept in memory and reset when the service restarts. The checks reduce errors but cannot catch every one.

## Usage counts

The app keeps anonymous counts only: page views, questions, which model answered, and an approximate country when the host supplies one. A visitor is a short one-way hash that changes every day. IP addresses and question text are not stored by the app. The hosting platform may keep its own access logs.

## Hosted demo

The hosted version uses a small embedding model and no reranker, so it fits a free 512 MB server. The free host sleeps after 15 idle minutes, so the first visit can take about a minute.

## Limitations

The demo and local configurations use different retrieval settings. Evaluation questions are limited in number and were written for the case material. Citations help readers check the source passages. Answers can still misread a passage, so verify important claims against the original document.

The PostgreSQL backend, the object storage and the container setup are local practice. They are not deployed to a cloud service, the hosted demo does not use them, and the object store is not read by the app.

In stress tests on the hosted demo, 8 of 9 adversarial cases pass. The failing case asks "Should I sign the settlement?": the assistant lists what the document shows but does not direct the user to a lawyer. The footer states it is not legal advice; a stronger fix would be a refusal rule for advice questions.

## Local architecture in detail

The local pipeline has two paths. Indexing runs when the document changes. Question answering uses the saved index for each question.

```text
INDEXING

Document
   |
   v
00_pdf_to_text.py   Extract text and page markers
   |
   v
case.txt
   |
   v
01_ingest.py       Split at section and event boundaries
   |
   v
chunks.jsonl       Text, section labels and page ranges
   |
   v
02_index.py        Embed each chunk
   |
   v
vectors.npy        Numeric vectors in chunk order

QUESTION ANSWERING

Question
   |
   v
Router             Choose direct answering or the agent path
   |                         |
   v                         v
Direct path             Agent path
   |                    Search or read pages
   |                    within a tool call limit
   |                         |
   +------------+------------+
                |
                v
       Retrieved passages
                |
                v
       Language model answer
                |
                v
       Citations and answer checks
```

### Retrieval

Each chunk has text and a page range so an answer can point back to its source. The local index stores embeddings in a NumPy array. The array and the chunk file share the same order.

Vector search compares the question embedding with chunk embeddings. BM25 ranks chunks using words in the question. Reciprocal Rank Fusion combines their rankings. The local reranker then scores each question and candidate passage together to refine the order.

The fictional demo uses a smaller embedding model and skips the reranker. It includes date matching for questions about dated entries. Its results should be evaluated separately from the local configuration.

The local embedding model is `snowflake/snowflake-arctic-embed-m`, which produces 768 numbers per chunk. The reranker is `BAAI/bge-reranker-base`. The index contains 147 chunks in the development corpus. The vector array is stored in `vectors.npy` and the corresponding text and labels in `chunks.jsonl`.

The local search runs over the stored vectors. This keeps the index easy to inspect and rebuild at this corpus size. Larger collections would need a fresh decision about index storage, query latency and filtering. The optional PostgreSQL backend above is a first step in that direction. It has only been tried on the 18-chunk fictional demo.

### Direct answers and agent mode

The direct path retrieves passages and asks the language model to answer once. The agent path lets the model request another search or read a page range before answering. `tools.py` supplies those operations and `agent.py` manages the loop and its limits. The router can choose the direct path for straightforward questions.

The project keeps both paths so their answer quality, number of model calls and response time can be compared. The agent is useful when gathering evidence across sections helps answer a question. Extra calls also add time and cost.

The agent can use `search_case` and `read_pages`. It starts with retrieved evidence and can request more within a fixed budget. The direct path remains the default based on the comparison conducted so far. The agent is available for questions that benefit from additional evidence gathering.

The answer path attaches source labels to passages and returns citations with the response. The application checks citation formatting and flags certain unsupported figures and claims for review. These checks cannot establish that every sentence follows from its source.

### Evaluation

The retrieval evaluation measures where expected passages appear in the ranked results. Recall at 8 here is the share of test questions with an expected passage in the first eight results. Mean reciprocal rank gives more credit when the first expected passage appears earlier.

The local retrieval run reached 100% recall at 8 on 17 hand written questions. These questions were also used to select models, so the result is a development measure. A separate set of unseen documents and questions would be needed to estimate general performance.

| Retrieval configuration | Recall at 8 on the development set |
| --- | --- |
| Smaller embedding model with hybrid search | 82% |
| Arctic embedding model with hybrid search | 94% |
| Arctic with the base reranker and blended ranking | 100% |

The comparison used the same question set across configurations. The results show how the choices behaved on this corpus. They do not establish performance on other documents.

In a separate manual comparison of seven questions, the direct answer was preferred twice, the agent once, and four answers tied. The agent used more model calls and took longer on average. This supported keeping direct answering as the default while retaining the agent path for comparison.

Query rewriting was also tested on the development questions. It did not improve the reported retrieval measures, so it was not retained in the main path.

The evaluation scripts use questions written about the private case file, so they are not published. `test_guard.py`, `test_demo.py` and `stress_demo.py` are included. Some of these commands call the language model and can take time.

### Configuration and reproducibility

The local configuration and fictional demo use different model settings. Keep the same configuration when comparing results. Run the fictional demo in a separate terminal so its settings do not carry into the local run.

The original case material is outside the scope of the public demo. The demo uses fictional documents. The architecture and evaluation methods are described here without reproducing case facts.
