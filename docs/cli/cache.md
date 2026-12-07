# Evaluation Caches

BenchmarkQED can cache individual LLM evaluations so interrupted or repeated
runs do not need to make the same model calls again. Standard and differential
pairwise scoring, reference scoring, standard single-RAG assertion scoring,
chunk-assertion scoring, calibrated absolute scoring, and retrieval relevance
assessment use the shared
GraphRAG cache configuration format.

## Migrating existing cache configuration

`cache_dir` has been replaced by the GraphRAG `cache_config` object. Existing
configurations that contain `cache_dir` are rejected so that BenchmarkQED does
not silently select a different cache backend or location.

For example, replace a chunk-assertion configuration such as:

```yaml
cache_dir: .benchmark_qed_cache
```

with:

```yaml
cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/chunk_assertions
  database_name: chunk_assertions.sqlite3
```

For retrieval relevance caches, use the same `cache_config` structure and
choose a workflow-specific `base_dir` and `database_name`. Use `type: json`
instead of `sqlite` when entries must be stored through a GraphRAG storage
backend such as Azure Blob Storage.

Existing chunk-assertion JSONL files are imported automatically when they are
adjacent to the configured SQLite database. For example, configuring
`cache.sqlite3` imports an existing `cache.jsonl` once and leaves the source
file unchanged.

The corresponding Python APIs also changed:

| Previous API | Current API |
|---|---|
| `ContentAddressedCache(path)` | `ContentAddressedCache(cache_config)` |
| `cache.get(...)`, `put(...)`, `flush()` | `await cache.get(...)`, `await cache.put(...)`, `await cache.flush()` |
| `run_assertion_eval_chunk_mode(cache_path=...)` | `run_assertion_eval_chunk_mode(cache_config=...)` |
| Relevance raters with `cache_dir` and `cache_enabled` | Relevance raters with `cache_config` |

Use `create_default_cache_config()` to construct the standard local SQLite
configuration from Python:

```python
from benchmark_qed.cache import create_default_cache_config

cache_config = create_default_cache_config(
    ".benchmark_qed_cache/chunk_assertions",
    database_name="chunk_assertions.sqlite3",
)
```

Standard pairwise, differential pairwise, reference, assertion, chunk-assertion,
and calibrated absolute configurations enable persistent SQLite judgment
caching by default. Select `type: none` with
`storage: null` when every run must issue fresh provider requests.

## Cache backends

Set `cache_config.type` to one of:

| Type | Persistence | Intended use |
|---|---|---|
| `sqlite` | Persistent, local file | Recommended for normal runs, resumability, and concurrent processes. |
| `json` | Persistent GraphRAG storage | Useful when JSON entries are preferred over a SQLite database. |
| `memory` | Lifetime of one cache instance | Reuses work within that instance; new instances start empty, even in the same process. |
| `none` | None | Does not retain completed judgments for later reuse. |

Most scoring entry points construct a new cache instance for each invocation,
so memory caches do not carry judgments into a second invocation. Relevance
raters retain their cache for the lifetime of the rater instance. Use JSON or
SQLite when reuse across separate invocations is required.

Disabling the cache does not disable in-run batching or deduplication, and it
does not bypass existing output-file reuse described below.

A SQLite configuration has this shape:

```yaml
cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/pairwise
  database_name: pairwise.sqlite3
```

`cache_config.storage` is independent of `input_storage` and `output_storage`.
Configuring inputs or outputs in Azure Blob Storage does not automatically move
the cache to blob storage. SQLite requires `cache_config.storage.type: file`, so
its `base_dir` is always a local filesystem path.

A JSON file cache can be configured as:

```yaml
cache_config:
  type: json
  storage:
    type: file
    base_dir: .benchmark_qed_cache/pairwise-json
```

With `storage.type: file`, a relative `base_dir` is resolved from the working
directory where `benchmark-qed` is executed, not from the directory containing
`settings.yaml`. For example, running from `/work/my-evaluation` resolves the
configuration above to:

```text
/work/my-evaluation/.benchmark_qed_cache/pairwise-json
```

The JSON backend writes individual entries under namespaced subdirectories; it
does not create one JSON database file. `database_name` applies only to SQLite
and should be omitted from JSON configurations.

To store JSON cache entries in Azure Blob Storage, configure the cache storage
itself as blob storage:

```yaml
cache_config:
  type: json
  storage:
    type: blob
    container_name: my-cache-container
    base_dir: benchmark-qed/chunk-assertions
    account_url: https://<account>.blob.core.windows.net
```

Alternatively, replace `account_url` with:

```yaml
    connection_string: ${AZURE_STORAGE_CONNECTION_STRING}
```

Entries are then stored below
`my-cache-container/benchmark-qed/chunk-assertions/`. Cache storage does not
inherit the container, credentials, or base directory from input or output
storage; those values must be configured explicitly under
`cache_config.storage`.

Use `memory` or `none` without a storage block:

```yaml
cache_config:
  type: memory
  storage: null
```

```yaml
cache_config:
  type: none
  storage: null
```

## Pairwise cache behavior

Pairwise scoring stores one entry for each question, criterion, and trial. It
does not reuse one stochastic judgment for all trials. The cache identity
includes:

- The question, both answer labels, and both answer texts
- The trial number, which also preserves counterbalanced answer ordering
- The criterion name and description
- The system and user prompt templates
- The model, provider, initialization arguments, and call arguments
- Whether the score ID is included in the prompt

Changing any of these values creates a new cache entry. API keys and other
credentials are redacted and do not affect the cache identity.

Successful judgments are published as soon as they complete. If a run is
interrupted, the next run can reuse completed judgments and evaluate only
missing entries. Expiring work leases prevent concurrent processes sharing the
same persistent cache from evaluating the same entry more than once.

`--include-score-id-in-prompt` controls whether each new provider request
contains a unique score ID. It can avoid provider-side prompt caching, but it
does **not** bypass BenchmarkQED's `cache_config`. Use `cache_config.type: none`
when you need BenchmarkQED to issue fresh LLM requests.

## Differential pairwise cache behavior

Differential pairwise scoring uses two independent namespaces in one configured
cache:

- `differential_pairwise/extraction` stores the common and unique content
  extracted from each answer pair.
- `differential_pairwise/verdict` stores the judgment over the extracted unique
  content.

This stage separation provides two useful forms of reuse:

- If a judge call fails after extraction succeeds, the next run reuses the
  extraction and retries only the verdict.
- If criteria or judge prompts change, extraction remains reusable while the
  verdict is recomputed.

Each trial remains independent. Extraction identity includes the question,
answers and labels, trial/order, extraction prompts, model/provider, call
arguments, and score-ID mode. Verdict identity additionally includes the
extracted content, criteria, and judge prompts.

The generated differential configuration uses:

```yaml
cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/differential_pairwise
  database_name: differential_pairwise.sqlite3
```

Inspect it with:

```sh
benchmark-qed cache inspect \
  .benchmark_qed_cache/differential_pairwise/differential_pairwise.sqlite3
```

The output lists extraction and verdict namespaces separately, making it
possible to confirm that both stages are being persisted.

## Reference score cache behavior

Reference scoring stores one entry for each question, criterion, and trial. Its
identity includes the question, reference and generated answers, criterion,
trial/order, score range, prompts, model/provider configuration, call
arguments, and score-ID mode. Changing any of those values produces a cache
miss.

The generated reference configuration uses:

```yaml
cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/reference
  database_name: reference.sqlite3
```

Inspect it with:

```sh
benchmark-qed cache inspect \
  .benchmark_qed_cache/reference/reference.sqlite3
```

Reference scoring rewrites its output CSV on every invocation, but cache hits
avoid repeating the underlying LLM calls. Set `type: none` with `storage: null`
when fresh judgments are required.

## Standard assertion score cache behavior

Standard single-RAG assertion scoring stores one entry for each question,
assertion, and trial. Its identity includes the question, generated answer,
assertion text, trial, prompt templates, model/provider configuration, call
arguments, and score-ID mode. `top_k` is not part of an entry's identity, so
overlapping assertions remain reusable when that selection limit changes.

The following changes produce new assertion cache entries:

- `llm_config.model` or `llm_config.llm_provider`
- Values under `llm_config.init_args`, including `azure_endpoint` and
  `api_version`
- Values under `llm_config.call_args`, such as `temperature`, `seed`, or token
  limits
- Custom provider configuration
- System or user prompt contents
- Score-ID mode
- Question, generated-answer, or assertion text
- Trial number

Changing one of these values does not delete or overwrite the old entries. The
new configuration receives a different fingerprint in the same database. If
the previous configuration is restored later, its entries are reusable again.
For example, moving from one Azure OpenAI endpoint to another causes cache
misses, while switching back to the original endpoint makes its prior entries
available again.

The following settings do not change an assertion judgment's identity:

- `llm_config.concurrent_requests`
- Retry policy, retry count, delays, and jitter
- `pass_threshold`
- `top_k`
- Input and output paths when the question, answer, and assertion contents are
  unchanged
- API keys, access tokens, credentials, and connection strings, which are
  redacted before fingerprinting

Increasing `trials` reuses existing trial numbers and evaluates only the newly
requested trials. Decreasing it simply selects fewer trials.

Changing the cache backend, `base_dir`, or database name selects a different
cache store rather than invalidating entries in the old store. The old entries
remain available if that original cache configuration is restored.

The generated `autoe_assertion` configuration uses:

```yaml
cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/assertion
  database_name: assertion.sqlite3
```

Inspect it with:

```sh
benchmark-qed cache inspect \
  .benchmark_qed_cache/assertion/assertion.sqlite3
```

Successful judgments are persisted immediately, so rerunning after an
interruption evaluates only missing entries. Set `type: none` with
`storage: null` for fresh judgments.

This cache applies only to the standard single-RAG `AssertionConfig` path.
Multi-RAG and hierarchical assertion scoring do not use this cache. The
chunk-assertion workflow has its own cache at assertion/chunk granularity under
`.benchmark_qed_cache/chunk_assertions`.

## Calibrated absolute cache behavior

The calibration and scoring stages use separate cache locations by default:

| Stage | Default directory | SQLite database |
|---|---|---|
| Calibration | `.benchmark_qed_cache/absolute_calibrate` | `absolute_calibrate.sqlite3` |
| Exemplar scoring | `.benchmark_qed_cache/absolute_score` | `absolute_score.sqlite3` |

Calibration caches completed, validated rankings of answer batches. Scoring
caches completed, validated judgments for a target answer, criterion, and set of
level exemplars. Interrupted runs can reuse those completed judgments.
Initial calibration rankings and refinement comparisons use separate cache
identities, even when their answer batches are identical. Refinement therefore
gets a fresh judgment rather than replaying the initial comparison; subsequent
runs can reuse the cached refinement judgment.

Identity includes the full run fingerprint, judgment inputs, criterion,
credential-safe model/provider configuration, policy version, and prompt
contents. Ranking identities include the phase and scheduled batch index;
scoring identities include the percentile pass. Identical repeated batches
and identical exemplar sets therefore still receive separate judgments.
Repeating the exact same run can reuse each corresponding cached judgment.

If a cache lease is lost before publication, an existing canonical cached
judgment is reused. If none exists, the valid model judgment is still included
in the evaluation and a warning explains that it was not cached. A later rerun
may recompute that judgment when there is no completed output to reuse.

The current policy version is 3. Older entries remain on disk but are not
reused. Editing any ranking or exemplar prompt changes its fingerprint,
invalidating cache reuse and checkpoint compatibility automatically.

The CLI automatically reuses `calibration.json` and completed per-condition
score CSVs before consulting the judgment cache. No resume flag is needed.
Missing outputs are regenerated using cached judgments, including after an
interruption. With `type: none`, interrupted work is not retained by the CLI.
Legacy run checkpoints are ignored; explicit strict checkpoints remain available
through the Python API. To obtain fresh judgments, disable caching and remove
the relevant completed outputs or use a new output directory.

For example, a scoring cache can be configured as:

```yaml
cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/absolute_score
  database_name: absolute_score.sqlite3
```

Inspect it with:

```sh
benchmark-qed cache inspect \
  .benchmark_qed_cache/absolute_score/absolute_score.sqlite3
```

Use `type: none` with `storage: null` to bypass judgment caches. This does not
modify the frozen calibration state or bypass completed outputs. See
[Calibrated Absolute Scoring](autoe.md#calibrated-absolute-scoring) for both stages.

## Output files versus cached judgments

Pairwise scoring has two separate reuse mechanisms:

1. If an output file such as
   `activity_global_vector_rag--lazygraphrag.csv` already exists, the CLI reads
   that completed output and skips generation for that comparison.
2. If the output file does not exist, pairwise scoring checks `cache_config`
   entry by entry and calls the LLM only for cache misses.

To recompute a comparison from scratch, use a new output directory (or remove
the specific completed output CSV) **and** either set `cache_config.type: none`,
use a new cache location, or remove the old cache.

## Inspecting a SQLite cache

Run:

```sh
benchmark-qed cache inspect .benchmark_qed_cache/pairwise/pairwise.sqlite3
```

This reports the cache backend, namespace entry counts, and active evaluation
leases. Use JSON output for scripts:

```sh
benchmark-qed cache inspect .benchmark_qed_cache/pairwise/pairwise.sqlite3 --json
```

The inspection command accepts SQLite cache files only. It does not inspect
`json`, `memory`, or `none` backends.

## Clearing or bypassing a cache

- **One fresh run:** set `type: none`.
- **Keep old results but start a new cache:** change `base_dir` or
  `database_name`.
- **Permanently clear a SQLite cache:** stop active evaluation processes, then
  remove the configured database and its adjacent
  `.benchmark_qed_cache_leases` directory.

Do not delete a cache while evaluations are actively using it.

## Reproducibility guidance

- Keep the cache with the configuration and outputs used to produce a benchmark.
- Use stable model versions and deterministic call arguments where supported.
- A cache hit reproduces the previously stored judgment; it does not ask the
  provider to generate a new sample.
- Use `type: none` when the purpose of a run is to collect new stochastic
  judgments rather than reproduce or resume previous work.
