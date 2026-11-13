# Persistent text embeddings

Store validated, model-sized source spans and their text vectors in local
PostgreSQL. Complete repeated imports reuse vectors without calling the encoder.
This step provides persistence and source-linked readback; it does not implement
question search, relevance scoring or answers. See the
[recorded validation](VALIDATION.md#persistent-text-embeddings-and-repeat-imports).

## Contents

- [Run](#run)
- [Data flow](#data-flow)
- [Functions](#functions)
- [Tables and identifiers](#tables-and-identifiers)
- [Repeat imports and recovery](#repeat-imports-and-recovery)
- [Counters and reports](#counters-and-reports)
- [SQL checks](#sql-checks)
- [Tests and limits](#tests-and-limits)

## Run

From the project root, install the optional runtime and complete the
[document, page-context and chunk imports](../README.md#store-text-chunks).
Cache the pinned MiniLM weights with the
[local comparison command](../README.md#local-text-model-comparison) first.

```bash
.venv/bin/python -m pip install -r requirements-embeddings.txt
.venv/bin/python -m database init-schema
.venv/bin/python -u -m store_embeddings --chunks path/to/chunk-record.json
```

Repeat `--chunks` for another document. The default registry is
[`models.json`](../evaluation/models.json), with `--model minilm` selected by
default. `--chunk-id ID` limits storage to one or more explicit parent IDs.
The default is offline model loading; `--allow-model-download` permits fetching
the pinned public snapshot. No inference service or AWS resource is used.

Notebook section 17 exposes the same functions and actual SQL DataFrames. It
can run independently using saved source manifests after their document/page
imports exist. Existing cache contents affect the observed inserted/reused counts;
the example does not delete rows to force a cold run.

## Data flow

```mermaid
flowchart TD
    A["Original PDF + extraction + chunk manifests"] --> B["Revalidate exact parent text and source identity"]
    B --> C["Pinned model + serialized tokenizer + runtime configuration"]
    C --> D["Prepare exact source spans within the token budget"]
    D --> E["Lock parent/configuration; check SQL parent and cached inputs"]
    E -->|"Valid cached input"| R["Reuse vector"]
    E -->|"Missing input"| F["Check tokens; encode; validate vectors"]
    F --> G["Commit all new vectors for this parent"]
    F -->|"Failure"| H["Roll back parent; record failure; continue other parents"]
    G --> I["Explicit-configuration SQL readback + notebook tables"]
    R --> I
```

Input spans partition each original chunk without gaps or added overlap. Overlap
between different original word-window chunks remains intentional. Source PDF,
JSON, page images and original SQL chunks are preserved.

## Functions

| Function / class | Responsibility |
|---|---|
| `store_embeddings()` | Revalidate source manifests, select parents, load the pinned model, manage configuration/cache checks and per-parent transactions |
| `configuration_for()` | Verify loaded model limits/dimension and fingerprint tokenizer, runtime, policy and encoding configuration |
| `missing_inputs()` | Require the exact SQL parent; check cached input identities, spans, text, tokens and vectors before reuse |
| `TrackedEncoder` | Count actual `.encode()` invocations and attempted inputs, including calls that raise errors |
| `read_embeddings()` | Read one explicit configuration and join every vector to its parent document/version/page |
| `main()` | Run the CLI, save a new local JSON attempt report and return a failure exit code when needed |

Existing helpers provide source validation (`load_corpus()`), source-preserving
splitting (`prepare_documents()`), token checks (`checked_encode()`) and finite,
dimension/unit-norm validation (`validate_vectors()`). Model imports remain lazy.

## Tables and identifiers

[`005_text_embeddings.sql`](../sql/005_text_embeddings.sql) adds two tables;
`database.initialize_schema()` applies it after the source tables.

| Table / key | Meaning |
|---|---|
| `embedding_configurations.configuration_id` | SHA-256 of the complete configuration, including model/revision, tokenizer serialization hash, package versions, CPU/precision/normalization, batch/thread settings, input policy and execution kind |
| `text_embeddings (configuration_id, input_id)` | One exact derived input and vector in one explicit configuration space |
| `text_embeddings.chunk_id` | Foreign key to the original validated source chunk |
| `(configuration_id, chunk_id, input_number)` | Unique sequence position within a parent and configuration |

Derived IDs include parent identity, model revision/tokenizer identity, splitting
policy, budget, exact text and relative source span. Absolute offsets use Python
Unicode character indices, with the end excluded. A runtime/batch-setting change
can keep a derived input ID but create a different configuration ID; the composite
key keeps those cache spaces separate.

The initial table is deliberately limited to `vector(384)`. Equal dimensions do
not make models interchangeable. Native pgvector storage uses finite float32
elements; the schema also checks unit norm, text length and positive offsets/counts.
Python verifies the parent relationship and exact substring, which foreign keys
alone cannot establish. Larger text models and image vectors require a separately
designed schema; they must not be coerced into this one.

The extension is expected in `public`, matching local Docker initialization.
Storage uses a bound textual vector value cast to `public.vector`, so an extra
Python vector-adapter dependency is unnecessary. See the official
[pgvector reference](https://github.com/pgvector/pgvector#reference) for vector
storage/functions and [Psycopg transaction contexts](https://www.psycopg.org/psycopg3/docs/basic/transactions.html#transaction-contexts)
for commit/rollback behavior.

## Repeat imports and recovery

| Situation | Behavior |
|---|---|
| First import | Encode missing inputs and commit them for each successful parent |
| Complete unchanged repeat | Validate and reuse existing inputs; insert no rows and make zero encode calls |
| Changed model/revision/tokenizer/runtime/policy | Keep a separate configuration; never reuse another space's vectors |
| New document version | Separate parent/input identities, even if literal text is unchanged |
| Missing SQL parent | Fail that parent before encoding; import the exact source prerequisites and retry |
| Encoder or invalid-vector failure | Save no new rows for that parent; preserve other successful parents |
| A write fails after some child inserts | Roll back all new children for that parent; retry only its remaining work |
| A previously stored child is absent | Recompute the missing child and reuse the other valid inputs |
| Stored source/input content conflicts | Report failure and preserve existing rows; do not silently overwrite |

A PostgreSQL advisory transaction lock serializes the cache check and writes for
the same configuration/parent. The current single-process local workflow is
tested; concurrent-worker races and process-kill recovery have not been exercised.
Long model inference happens inside a parent transaction, so this design needs
reconsideration for large or slow distributed workloads. The existing database
statement timeout applies to lock/SQL statements, not to Python inference.

The importer preserves existing vectors. An authorized SQL user can still update
or delete rows directly; the checks are not a universal immutability policy.

## Counters and reports

| Report field | Meaning |
|---|---|
| `parent_count` | Validated original chunks selected for this run |
| `input_count` | Derived inputs prepared for those parents; excludes parents whose preparation failed |
| `inserted_count` / `reused_count` | New / already present inputs belonging to successfully committed parents |
| `new_embeddings` | Newly computed vectors that passed validation, including vectors whose later SQL writes failed |
| `encode_api_calls` | Actual `.encode()` calls, including failures; not internal forward-pass counts |
| `encoding_attempted_inputs` | Inputs submitted to those calls; a failed call does not prove successful inference |
| `configuration_row_count` | All stored vectors in that configuration, potentially beyond the selected parents |
| `failed_parent_count`, `parents` | Per-parent failure count, safe error information and successful import counts |
| `encode_seconds` | Time around actual encode calls, including failed calls |
| `elapsed_seconds` | Storage operation after source-corpus validation; includes model loading and SQL, excludes later JSON report publication |

`stored` means every selected parent was processed or validly reused. `partial`
means some parents failed, and `failed` means none succeeded or setup failed.
CLI exit code 0 requires `stored`. Actual run attempts are saved as UUID JSON
files in `data/embedding_storage/runs`, excluded from Git. Invalid source arguments
can fail before a run report is created. A process interruption can leave committed
parents without a final report; retrying can still reuse them. There is no durable
SQL run-audit table or crash-complete audit guarantee yet.

## SQL checks

List model spaces without mixing their vectors:

```sql
SELECT e.configuration_id, cfg.configuration ->> 'model_id' AS model_id,
       count(*) AS vectors, count(DISTINCT e.chunk_id) AS parent_chunks
FROM text_embeddings AS e
JOIN embedding_configurations AS cfg USING (configuration_id)
GROUP BY e.configuration_id, cfg.configuration;
```

Follow stored inputs to their source pages:

```sql
SELECT c.arxiv_id, c.version, c.page_number, e.input_number,
       e.start_char, e.end_char, e.input_text,
       public.vector_dims(e.embedding) AS dimensions
FROM text_embeddings AS e JOIN text_chunks AS c USING (chunk_id)
WHERE e.configuration_id = 'REPLACE_WITH_THE_EXACT_CONFIGURATION_ID'
ORDER BY c.arxiv_id, c.version, c.page_number, c.chunk_number, e.input_number;
```

[`quality.sql`](../sql/quality.sql) additionally checks source substrings,
token limits, vector norms/dimensions and gaps/overlaps within represented parents.
It cannot detect all missing expected parents without a run's selected inventory.

## Tests and limits

```bash
S4C_TEST_POSTGRES=1 .venv/bin/python -u -m unittest discover -s tests -p test_store_embeddings.py -v
```

Synthetic encoders/text are explicit. SQL tests use real PostgreSQL/pgvector in
temporary schemas inside rolled-back transactions. Synthetic execution has a
distinct configuration identity so it cannot be reused as real inference.
Tests cover repeated imports, new versions, model separation, bad vectors,
source tampering, SQL rollback, missing children and retry. Notebook section 17
demonstrates actual cached MiniLM inference on validated arXiv text.

The cache still loads the model/tokenizer and validates source files on every
run; it is not a zero-work shortcut. Runtime identity conservatively includes all
installed package versions. Changes unrelated to inference can therefore create
a new cache space. The comparison command remains an independent experiment and
continues to recompute its own vectors. No claim of improved retrieval quality,
scientific support, historical validity or clinical usefulness follows from these
storage checks. Image embeddings, pgvector question search, backup/restore and
AWS operation remain untested or unimplemented as described in the README.
