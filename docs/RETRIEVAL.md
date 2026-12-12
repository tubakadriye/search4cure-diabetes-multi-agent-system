# Source-linked semantic retrieval

This stage adds exact text retrieval to the local research workspace. It is a
retrieval component for the future multi-agent system, not a chatbot and not a
clinical decision system. It reuses the stored MiniLM configuration and vectors
from the embedding-storage stage; it does not create another embedding path.

## Data flow

```mermaid
flowchart LR
    Q[Question] --> E[Stored MiniLM configuration]
    E --> V[Normalized query vector]
    V --> S[Exact pgvector cosine search]
    S --> C[Best input per source chunk]
    C --> P[Document version, PDF hash, page, title and source URL]
    P --> R[Retrieval result for later evidence review]
```

Each result has a parent `chunk_id`, even when a long chunk produced more than
one model-sized input. The query returns only the best input for each parent
chunk, preventing duplicate source chunks in a top-k result list.

## Inspect the local data

`data_inspection.py` opens PostgreSQL through the existing `database.py`
connection function. It reports counts, document/version provenance, embedding
configuration and actual index definitions. Its issue checks cover missing
title/source URL, duplicate document versions/chunks/embedding inputs, orphaned
chunks or embeddings, missing page-context links and vector dimension mismatch.

```bash
.venv/bin/python -u -m data_inspection --output data/retrieval/inspection.json
```

The output is a local report. It is a point-in-time check, not continuous data
quality monitoring or a compliance control.

## Retrieve

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -u -m semantic_retrieval \
  --configuration-id <configuration-id> \
  --questions evaluation/questions.json --split development --top-k 5
```

The command loads the named stored configuration, checks its 384-dimensional
normalized-vector assumptions, and requires the local model runtime to match
the stored configuration. It then embeds each question and uses pgvector cosine
distance only within that configuration. Results are written to local JSON
under `data/retrieval/runs/`.

Returned fields include title, arXiv ID, version, source PDF SHA-256, physical
page number, chunk ID, input offsets, source URL and similarity. A similarity
score is only a vector-space ranking signal. It does not prove relevance,
entailment, factual accuracy or that a paper supports a future answer.

There is currently no HNSW or IVFFlat pgvector index and no metadata/date
filtering. The database therefore performs an exact search over the selected
configuration. A later retrieval agent can add explicit filters and an index
only after their behavior and recall/latency trade-offs are tested.

## Manual evaluation data

`evaluation/questions.json` separates development and held-out questions.
`evaluation/relevance_annotations.json` includes every question but begins with
empty, `unreviewed` judgments. A reviewer must add exact retrieved `chunk_id`
values and explicitly choose `relevant` or `not_relevant`; no label is inferred
from a similarity score or generated answer.

```bash
.venv/bin/python -u -m retrieval_evaluation \
  --annotations evaluation/relevance_annotations.json \
  --results data/retrieval/runs/<report>.json
```

Metrics are calculated only for questions marked `complete` with at least one
manually relevant chunk. Until then, the command explicitly reports that
quantitative metrics are unavailable. When annotations are complete, it reports
binary Precision@5, Recall@5, MRR, nDCG@5 and Hit Rate@5. Development questions
must not be used as the final held-out result.

## Benchmark

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -u -m benchmark_retrieval \
  --configuration-id <configuration-id> \
  --questions evaluation/questions.json --split development --top-k 5
```

The benchmark runs configured warm-ups first and excludes them from its samples.
It records separate query-embedding, database-retrieval and end-to-end timings,
then mean, median and nearest-rank p95. It also saves the corpus count, local
runtime details and current index inventory. Measurements describe only that
machine, corpus, configuration and exact-search implementation; they are not a
production load test or scale forecast.

## Verified scope and limits

The validation record contains the exact local corpus and benchmark observation.
The result set must be reviewed before using it to answer a research question.
An out-of-evidence query still receives nearest chunks today; the later evidence
agent must detect insufficient support and abstain. Answer generation, citation
support validation, metadata/date filtering, image retrieval, authorization,
monitoring, backup/restore and cloud deployment remain future work.
