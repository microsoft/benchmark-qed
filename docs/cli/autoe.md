## Calibrated Absolute Scoring

Calibrated absolute scoring creates a stable five-level answer-quality scale,
then classifies unseen answers against frozen exemplars from that scale. Unlike
pairwise scoring, an unseen answer receives a level that is comparable across
runs using the same calibration state. It does not receive a synthetic Elo
rating or an exact rank within the calibration population.

Scaffold conventional `settings.yaml` files for the two stages:

```sh
mkdir -p ./local/calibrated_absolute_test/calibration
cd ./local/calibrated_absolute_test/calibration
mkdir ./input
benchmark-qed data download example_answers input
benchmark-qed config init autoe_absolute_calibrate .
```

Run calibration with the same `settings.yaml output` convention as other
AutoE commands:

```sh
benchmark-qed autoe absolute-calibrate settings.yaml output
```

Then create the scoring project with the same folder and example-download
sequence:

```sh
mkdir -p ./local/calibrated_absolute_test/absolute_scoring
cd ./local/calibrated_absolute_test/absolute_scoring
mkdir ./input
benchmark-qed data download example_answers input
benchmark-qed config init autoe_absolute_score .
benchmark-qed autoe absolute-score settings.yaml output
```

The complete sequence therefore creates two sibling projects:

```text
calibrated_absolute_test/
├── calibration/
│   ├── input/
│   ├── settings.yaml
│   └── output/
└── absolute_scoring/
   ├── input/
   ├── settings.yaml
   └── output/
```

The scoring settings reference the frozen sibling scale at
`../calibration/output/calibration.json`. This is only the scaffold default.
`calibration_path` may instead be an absolute local path, a path relative to
the command's working directory, or a key relative to `input_storage`.

Calibration ranks overlapping batches and replays the judgments in a
deterministic order. Every criterion gets an independent Elo population and
one refinement pass before assigning Levels 1-5. The pass re-compares up to
`refinement_batches` adjacent pairs with the smallest initial Elo gaps, without
anchors (default: `8`; `0` disables refinement). Pairs are selected once, with
deterministic tie-breaking, and Elo updates follow the selected order regardless
of request completion order.

The CLI reports loaded answer counts and the concurrency limit before ranking.
Each criterion has separate initial/refinement progress with completed/total
batch counts, elapsed time, and an activity spinner while waiting for responses.
Phase starts and completions are also printed for redirected output. Completed
counts include reused judgments; phases with no batches are explicitly skipped.

Calibration fails rather than publishing a partial scale when any
level is empty. Completed batch rankings are cached in
`.benchmark_qed_cache/absolute_calibrate/absolute_calibrate.sqlite3`.

The generated calibration `settings.yaml` follows this schema:

```yaml
calibration:
  - name: vector_rag
    answer_base_path: input/vector_rag/data_local.json
  - name: lazygraphrag
    answer_base_path: input/lazygraphrag/data_local.json

criteria:
  - name: correctness
    description: How factually accurate is the answer to its question?
  - name: completeness
    description: How completely does the answer address its question?

appearances: 3
refinement_batches: 8
max_batch_size: 5
seed: 42
k_factor: 24

llm_config:
  auth_type: api_key
  model: gpt-4.1
  api_key: ${OPENAI_API_KEY}
  llm_provider: openai.chat
  concurrent_requests: 2
```

The command writes `calibration.json`, `calibration_summary.csv`, and
`model_usage.json`. Keep `calibration.json`
immutable when comparing benchmark runs.

`calibration.json` records the refinement budget in `policy` and labels each
judgment with its `initial` or `refinement` phase. Refinement uses separate cache
entries from initial rankings, so it requests a fresh judgment even if the same
pair appeared in an initial batch. Repeated initial batches also have distinct
judgment identities. Each scale records the initial ratings and order in
`initial_baseline`, plus refinement `stability` metrics: Spearman correlation
and the fraction of pair orders that changed. Both metrics are included in
`calibration_summary.csv`.

Calibration artifacts use schema version 2. They bind the ordered inputs,
criteria, scheduling/Elo policy, prompt contents, and credential-safe judge
identity to content hashes. Scoring validates these hashes, replays the
calibration judgments, and requires the same judge configuration. Model,
provider, sampling parameters, and prompt changes require a new calibration;
changing request concurrency alone does not. Older or modified calibration
artifacts are rejected with instructions to regenerate them.

The judge sees opaque aliases, question text, and answer text, not condition
names or source/question IDs. Calibration judgments retain the alias-to-source
mapping for auditing. Source identity that is itself present inside an answer
is not removed.

### Resume and completed runs

Both commands follow the standard evaluation reuse behavior. Rerun the same
command after an interruption; no resume flag is needed:

```sh
benchmark-qed autoe absolute-calibrate settings.yaml output
```

If `calibration.json` exists, calibration reads it and skips generation.
Scoring similarly reuses each existing `calibrated_absolute_scores-<condition>.csv`
and generates only missing conditions. Summaries are rebuilt from those outputs.
Existing outputs take precedence over input or configuration changes, just as
with pairwise evaluations. Delete the relevant output or choose a new output
directory to apply changes. Calibration artifact integrity and judge compatibility
are still checked when scoring new answers.

When an output is missing, the configured judgment cache reuses completed
judgments and only missing judgments call the model. With caching disabled,
an interrupted evaluation repeats its judgments. To force fresh judgments,
remove the relevant completed output (or choose a new output directory) and
disable or clear the judgment cache. Use one process per output directory.
Legacy CLI checkpoint files are ignored; they do not prevent reruns or bypass
cache settings.

Python callers can pass a GraphRAG `state_storage` to `calibrate_answers` or
`score_answers`, optionally override `state_key`, and set `resume=True`.
Without `state_storage`, the API still returns a verified calibration artifact
but does not persist run checkpoints. The CLI supplies the configured local or
remote output storage for completed outputs; explicit run checkpoints remain
an opt-in Python API feature with strict manifest matching.

The generated scoring `settings.yaml` follows this schema:

```yaml
calibration_path: ../calibration/output/calibration.json
generated:
  - name: graphrag_global
    answer_base_path: input/graphrag_global/data_local.json

# 1 uses only median exemplars; 3 votes across p50, p75, and p25.
passes: 3

llm_config:
  auth_type: api_key
  model: gpt-4.1
  api_key: ${OPENAI_API_KEY}
  llm_provider: openai.chat
  concurrent_requests: 2
```

Completed target/criterion/exemplar-pass judgments are cached in
`.benchmark_qed_cache/absolute_score/absolute_score.sqlite3`. Cache identities
include the full inputs, criteria, exemplars, policy version, and
credential-safe model configuration. Each percentile pass has its own identity,
even when small levels cause p50/p75/p25 to select identical exemplars.
Agreement therefore reflects separate judgments, not copies of one cache hit.

Rerun scoring with the same command:

```sh
benchmark-qed autoe absolute-score settings.yaml output
```

Completed condition CSVs are reused, and new conditions begin normally.
Successful concurrent judgments are retained in the configured persistent cache
if another judgment fails. Set `cache_config.type: none` with `storage: null`
and remove the relevant score CSV (or use a new output directory) for fresh judgments.

Input JSON files must contain `question_id`, `question_text`, and `answer`.
Use `--question-id-key`, `--question-text-key`, and `--answer-text-key` to map
other field names. The three-pass mode uses majority vote; if all votes differ,
the middle voted level wins. Disagreement and missing successful passes reduce
confidence.

When `input_storage` is configured, `calibration_path` and all
`answer_base_path` values are relative to that storage. `output_storage` may be
configured independently.

To compare the method with repeated direct one-shot 1–5 judgments, use the
[calibrated absolute baseline notebook](../notebooks/calibrated_absolute_baseline.ipynb).
It reports within-method repeatability, cross-method agreement, latency, and
model usage. Cross-method agreement is not accuracy; use independently
adjudicated human labels when evaluating correctness.

To run a known-direction sanity check with Vector RAG retrieval budgets of 50
and 200 chunks, use the
[retrieval-budget proxy experiment](../notebooks/calibrated_budget_proxy_experiment.ipynb).
It compares calibrated absolute, pairwise, and assertion preferences while
treating the larger budget as weak ground truth rather than human ground truth.

---

## Pairwise Scoring Configuration

This section describes the configuration schema for performing relative comparisons of RAG methods using the LLM-as-a-Judge approach. It includes definitions for conditions, evaluation criteria, and model configuration. For more information about how to configure the LLM, please refer to: [LLM Configuration](llm_config.md)

To create a template configuration file, run:

```sh
benchmark-qed config init autoe_pairwise ./local/pairwise_test
```

To create a template with active Azure Blob Storage configuration:

```sh
benchmark-qed config init autoe_pairwise ./local/pairwise_test --storage-type blob --base-dir pairwise_test
```

To perform pairwise scoring with your configuration file, use:

```sh
benchmark-qed autoe pairwise-scores ./local/pairwise_test/settings.yaml ./local/pairwise_test/output
```

The generated configuration enables a persistent SQLite cache by default.
Completed LLM judgments are reused when the same questions, answers, criteria,
trials, prompts, and model configuration are evaluated again. See
[Evaluation Caches](cache.md) for backend choices, inspection, clearing, and
reproducibility guidance.

Useful pairwise options include:

| Option | Default | Description |
|---|---|---|
| `--alpha` | `0.05` | P-value threshold used by the significance analysis. |
| `--exclude-criteria` | `[]` | Criterion name to exclude; repeat the option to exclude several. |
| `--print-model-usage` | `false` | Print model usage statistics after scoring. |
| `--include-score-id-in-prompt` / `--no-include-score-id-in-prompt` | enabled | Add a unique score ID to provider requests. This can avoid provider-side prompt caching, but it does not bypass `cache_config`. |
| `--question-id-key` | `question_id` | Input field used to match questions across conditions. |

If your config lives in Azure Blob Storage, pass a `blob://` URI and supply credentials inline with `--account-url` (managed identity) or `--connection-string`:

```sh
benchmark-qed autoe pairwise-scores blob://my-container/pairwise_test/settings.yaml ./local/output \
  --account-url https://<account>.blob.core.windows.net
```

The same `--account-url` / `--connection-string` options are available on all
AutoE commands, including `differential-pairwise-scores`, `absolute-calibrate`,
`absolute-score`, and `chunk-assertion-scores`. If neither is supplied, auth falls
back to `$AZURE_STORAGE_ACCOUNT_URL` / `$AZURE_STORAGE_CONNECTION_STRING`.

For information about the `config init` command, refer to: [Config Init CLI](config_init.md)

---

### Storage Configuration

AutoE supports reading input answers from and writing output scores to Azure Blob Storage. When using `--storage-type blob` during `config init` (optionally with `--base-dir`), the generated settings file includes active storage sections.

```yaml
## Storage Configuration
input_storage:
  type: blob
  container_name: my-datasets
  account_url: https://<account>.blob.core.windows.net  # Managed identity
  # connection_string: ${AZURE_STORAGE_CONNECTION_STRING}  # Alternative: connection string
output_storage:
  type: blob
  container_name: my-output
  account_url: https://<account>.blob.core.windows.net
```

When storage is configured, all `answer_base_path` values are resolved relative to the blob container (and optional `base_dir`). Without storage configuration, paths are resolved from the local filesystem.

---

### Classes and Fields

#### `Condition`
Represents a condition to be evaluated.

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Name of the condition. |
| `answer_base_path` | `Path` | Path to the JSON file containing the answers for this condition. |

---

#### `Criteria`
Defines a scoring criterion used to evaluate conditions.

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Name of the criterion. |
| `description` | `str` | Detailed explanation of what the criterion means and how to apply it. |

---

#### `PairwiseConfig`
Top-level configuration for scoring a set of conditions.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `base` | `Condition \| None` | `None` | The base condition to compare others against. |
| `others` | `list[Condition]` | `[]` | List of other conditions to compare. |
| `question_sets` | `list[str]` | `[]` | List of question sets to use for scoring. |
| `criteria` | `list[Criteria]` | `pairwise_scores_criteria()` | List of criteria to use for scoring. |
| `llm_config` | `LLMConfig` | `LLMConfig()` | Configuration for the LLM used in scoring. |
| `trials` | `int` | `4` | Number of trials to run for each condition. |
| `cache_config` | `CacheConfig` | SQLite under `.benchmark_qed_cache/pairwise` | Cache for completed pairwise judgements. Use `type: none` to disable it. |

---

### YAML Example

Below is an example showing how this configuration might be represented in a YAML file. The API key is referenced using an environment variable.

```yaml
base:
  name: vector_rag
  answer_base_path: input/vector_rag

others:
  - name: lazygraphrag
    answer_base_path: input/lazygraphrag
  - name: graphrag_global
    answer_base_path: input/graphrag_global

question_sets:
  - activity_global
  - activity_local

# Optional: Custom Evaluation Criteria
# You may define your own list of evaluation criteria here. If this section is omitted, the default criteria will be used.
# criteria: 
#   - name: "criteria name"
#     description: "criteria description"

trials: 4

cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/pairwise
  database_name: pairwise.sqlite3

llm_config:
  auth_type: api_key
  model: gpt-4.1
  api_key: ${OPENAI_API_KEY}
  llm_provider: openai.chat
  concurrent_requests: 20
```

```
# .env file
OPENAI_API_KEY=your-secret-api-key-here
```

>💡 Note: The api_key field uses an environment variable reference `${OPENAI_API_KEY}`. Make sure to define this variable in a .env file or your environment before running the application.

Each question, criterion, and trial has an independent cache entry. The cache
identity includes both answers and their labels, the trial number, prompts,
model/provider configuration, and call arguments. This preserves
counterbalancing and repeated-trial behavior while allowing interrupted runs to
resume. Changing any of those values causes a fresh judgement.

### Using the Pairwise Cache

SQLite is the recommended backend and is enabled in newly generated pairwise
configurations:

```yaml
cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/pairwise
  database_name: pairwise.sqlite3
```

The supported backends are:

- `sqlite`: persistent local database; recommended for resumable runs and
  concurrent processes.
- `json`: persistent JSON entries in the configured GraphRAG storage.
- `memory`: process-local only; nothing is available to a later run.
- `none`: disables pairwise judgment caching.

To temporarily force new LLM judgments:

```yaml
cache_config:
  type: none
  storage: null
```

Inspect the default SQLite cache with:

```sh
benchmark-qed cache inspect \
  .benchmark_qed_cache/pairwise/pairwise.sqlite3
```

Pairwise output files and judgment caching are separate. If a comparison CSV
already exists in the output directory, the CLI skips that comparison before
consulting the judgment cache. To fully recompute it, use a new output
directory (or remove that comparison CSV) and also disable, relocate, or clear
the judgment cache.

The cache remains local when `input_storage` or `output_storage` uses Azure Blob
Storage. For full backend examples and safe clearing instructions, see
[Evaluation Caches](cache.md).

---

## Differential Pairwise Scoring

Differential pairwise scoring first extracts common and unique content from the
two answers, then judges only the unique content. Generate a configuration and
run it with:

```sh
benchmark-qed config init autoe_differential_pairwise ./local/differential_test
benchmark-qed autoe differential-pairwise-scores \
  ./local/differential_test/settings.yaml \
  ./local/differential_test/output
```

New configurations enable a stage-aware SQLite cache:

```yaml
cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/differential_pairwise
  database_name: differential_pairwise.sqlite3
```

Extraction and verdict results are stored independently. Consequently:

- A judge failure resumes from a successful extraction.
- Changing criteria or judge prompts recomputes verdicts but reuses compatible
  extractions.
- Changing answers, trial/order, extraction prompts, model/provider, or call
  arguments recomputes extraction and its dependent verdict.
- Every trial has its own entries, preserving stochastic trials and
  counterbalancing.

Set `cache_config.type: none` and `storage: null` to force fresh extraction and
verdict calls. Existing output CSVs still take precedence over the stage cache;
remove or relocate both when fully recomputing a comparison. See
[Evaluation Caches](cache.md) for inspection and clearing instructions.

---

## Providing Prompts: File or Text

Prompts for pairwise and reference-based scoring can be provided in two ways, as defined by the `PromptConfig` class:

- **As a file path**: Specify the path to a `.txt` file containing the prompt (recommended for most use cases).
- **As direct text**: Provide the prompt text directly in the configuration.

Only one of these options should be set for each prompt. If both are set, or neither is set, an error will be raised.

### Example (File Path)
```yaml
prompt_config:
  user_prompt:
    prompt: prompts/pairwise_user_prompt.txt
  system_prompt:
    prompt: prompts/pairwise_system_prompt.txt
```

### Example (Direct Text)
```yaml
prompt_config:
  user_prompt:
    prompt_text: |
      Please compare the following answers and select the better one.
  system_prompt:
    prompt_text: |
      You are an expert judge for answer quality.
```

This applies to both `PairwiseConfig` and `ReferenceConfig`.

See the [PromptConfig](https://github.com/microsoft/benchmark-qed/tree/main/benchmark_qed/config/prompt_config.py) class for details.

---

## Reference-Based Scoring Configuration

This section explains how to configure reference-based scoring, where generated answers are evaluated against a reference set using the LLM-as-a-Judge approach. It covers the definitions for reference and generated conditions, scoring criteria, and model configuration. For details on LLM configuration, see: [LLM Configuration](llm_config.md)

To create a template configuration file, run:

```sh
benchmark-qed config init autoe_reference ./local/reference_test
```

To create a template with active Azure Blob Storage configuration:

```sh
benchmark-qed config init autoe_reference ./local/reference_test --storage-type blob --base-dir reference_test
```

To perform reference-based scoring with your configuration file, run:

```sh
benchmark-qed autoe reference-scores ./local/reference_test/settings.yaml ./local/reference_test/output
```

New reference configurations enable a persistent SQLite cache. Successful
question/criterion/trial judgments are saved immediately, so interrupted runs
can resume and unchanged reruns avoid duplicate LLM calls.

For information about the `config init` command, see: [Config Init CLI](config_init.md)

---

### Classes and Fields

#### `Condition`
Represents a condition to be evaluated.

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Name of the condition. |
| `answer_base_path` | `Path` | Path to the JSON file containing the answers for this condition. |

---

#### `Criteria`
Defines a scoring criterion used to evaluate conditions.

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Name of the criterion. |
| `description` | `str` | Detailed explanation of what the criterion means and how to apply it. |

---

#### `ReferenceConfig`
Top-level configuration for scoring generated answers against a reference.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `reference` | `Condition` | _required_ | The condition containing the reference answers. |
| `generated` | `list[Condition]` | `[]` | List of conditions with generated answers to be scored. |
| `criteria` | `list[Criteria]` | `reference_scores_criteria()` | List of criteria to use for scoring. |
| `score_min` | `int` | `1` | Minimum score for each criterion. |
| `score_max` | `int` | `10` | Maximum score for each criterion. |
| `llm_config` | `LLMConfig` | `LLMConfig()` | Configuration for the LLM used in scoring. |
| `trials` | `int` | `4` | Number of trials to run for each condition. |
| `cache_config` | `CacheConfig` | SQLite under `.benchmark_qed_cache/reference` | Cache for completed reference judgments. |

---

### YAML Example

Below is an example of how this configuration might be represented in a YAML file. The API key is referenced using an environment variable.

```yaml
reference:
  name: lazygraphrag
  answer_base_path: input/lazygraphrag/activity_global.json

generated:
  - name: vector_rag
    answer_base_path: input/vector_rag/activity_global.json

# Scoring scale
score_min: 1
score_max: 10

# Optional: Custom Evaluation Criteria
# You may define your own list of evaluation criteria here. If this section is omitted, the default criteria will be used.
# criteria: 
#   - name: "criteria name"
#     description: "criteria description"

trials: 4

cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/reference
  database_name: reference.sqlite3

llm_config:
  model: "gpt-4.1"
  auth_type: "api_key"
  api_key: ${OPENAI_API_KEY}
  concurrent_requests: 4
  llm_provider: "openai.chat"
  init_args: {}
  call_args:
    temperature: 0.0
    seed: 42
```

```
# .env file
OPENAI_API_KEY=your-secret-api-key-here
```

>💡 Note: The api_key field uses an environment variable reference `${OPENAI_API_KEY}`. Make sure to define this variable in a .env file or your environment before running the application.

Each question, criterion, and trial is cached independently. The cache identity
also includes the reference and generated answers, score range, prompts,
model/provider, call arguments, and score-ID mode. Trials therefore remain
counterbalanced and stochastic samples are not collapsed.

To force fresh judgments:

```yaml
cache_config:
  type: none
  storage: null
```

Inspect the default cache with:

```sh
benchmark-qed cache inspect .benchmark_qed_cache/reference/reference.sqlite3
```

Reference output CSVs are rewritten on each command invocation; cache hits
avoid the LLM calls used to produce those rows. The SQLite path remains local
when input or output storage uses Azure Blob Storage. See
[Evaluation Caches](cache.md) for all backends and clearing guidance.

---

## Assertion-Based Scoring Configuration

This section describes the configuration schema for evaluating generated answers against predefined assertions using the LLM-as-a-Judge approach. The `assertion-scores` command **auto-detects** the config format and supports both single-RAG and multi-RAG evaluation.

For more information about how to configure the LLM, please refer to: [LLM Configuration](llm_config.md)

### CLI Usage

```sh
# Single-RAG mode (output directory required)
benchmark-qed autoe assertion-scores config.yaml output_dir

# Multi-RAG mode (output in config, includes significance testing)
benchmark-qed autoe assertion-scores config.yaml
```

The command auto-detects the config format:

- **Single-RAG**: Config has `generated` key → requires output argument
- **Multi-RAG**: Config has `rag_methods` key → output in config, includes significance testing

To create a template configuration file, run:

```sh
benchmark-qed config init autoe_assertion ./local/assertion_test
```

To create a template with active Azure Blob Storage configuration:

```sh
benchmark-qed config init autoe_assertion ./local/assertion_test --storage-type blob --base-dir assertion_test
```

For information about the `config init` command, refer to: [Config Init CLI](config_init.md)

---

### Negative assertions

For the separate single-RAG workflow with negative-assertion judge prompts, see
[Negative Assertion-Based Scoring Configuration](#negative-assertion-based-scoring-configuration).
The standard assertion configuration and prompt defaults remain unchanged.

### Single-RAG Configuration (Legacy)

#### Classes and Fields

#### `Condition`
Represents a condition to be evaluated.

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Name of the condition. |
| `answer_base_path` | `Path` | Path to the JSON file containing the answers for this condition. |

---

#### `Assertions`
Defines the assertions to be evaluated.

| Field | Type | Description |
|-------|------|-------------|
| `assertions_path` | `Path` | Path to the JSON file containing the assertions to evaluate. |

---

#### `AssertionConfig`
Top-level configuration for scoring generated answers against assertions.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `generated` | `Condition` | _required_ | The condition containing the generated answers to be evaluated. |
| `assertions` | `Assertions` | _required_ | The assertions to use for evaluation. |
| `pass_threshold` | `float` | `0.5` | Threshold for passing the assertion score. |
| `llm_config` | `LLMConfig` | `LLMConfig()` | Configuration for the LLM used in scoring. |
| `trials` | `int` | `4` | Number of trials to run for each assertion. |
| `cache_config` | `CacheConfig` | SQLite under `.benchmark_qed_cache/assertion` | Cache for completed question/assertion/trial judgments. Use `type: none` to disable it. |

---

### YAML Example

Below is an example showing how this configuration might be represented in a YAML file. The API key is referenced using an environment variable.

```yaml
generated:
  name: vector_rag
  answer_base_path: input/vector_rag/activity_global.json

assertions:
  assertions_path: input/assertions.json

# Pass threshold for assertions
pass_threshold: 0.5

trials: 4

cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/assertion
  database_name: assertion.sqlite3

llm_config:
  auth_type: api_key
  model: gpt-4.1
  api_key: ${OPENAI_API_KEY}
  llm_provider: openai.chat
  concurrent_requests: 20
```

```
# .env file
OPENAI_API_KEY=your-secret-api-key-here
```

>💡 Note: The api_key field uses an environment variable reference `${OPENAI_API_KEY}`. Make sure to define this variable in a .env file or your environment before running the application.

The cache identity includes the question, answer, assertion, trial, prompts,
model/provider, call arguments, and score-ID mode. Completed trials are
persisted immediately and reused after an interrupted or repeated run. Inspect
the default cache with:

```sh
benchmark-qed cache inspect \
  .benchmark_qed_cache/assertion/assertion.sqlite3
```

To force fresh judgments, set:

```yaml
cache_config:
  type: none
  storage: null
```

Changing the model, provider, Azure endpoint, API version, call arguments,
prompt contents, question, answer, assertion, trial, or score-ID mode produces
new entries. Old entries remain stored and become reusable if their previous
configuration is restored. Concurrency, retries, `pass_threshold`, `top_k`, and
credentials do not affect judgment identity. Changing the cache path or
database selects a different store rather than deleting the original entries.
See [Evaluation Caches](cache.md#standard-assertion-score-cache-behavior) for
the complete invalidation and reuse rules.

This answer-level cache is currently limited to this single-RAG configuration.
It is separate from chunk-assertion caching and is not used by the multi-RAG or
hierarchical assertion paths.

> 📋 Assertions json example:
```json
[
  {
    "question_id": "abc123",
    "question_text": "What is the capital of France?",
    "assertions": [
        "The response should align with the following ground truth text: Paris is the capital of France.",
        "The response should be concise and directly answer the question and do not add any additional information."
    ]
  }
]
```

---

### Multi-RAG Configuration

This format evaluates multiple RAG methods against the same assertions in a single command, with optional statistical significance testing at the end.

#### `MultiRAGAssertionConfig`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `input_dir` | `Path` | _required_ | Base directory containing RAG method answer files. |
| `output_dir` | `Path` | _required_ | Directory to save evaluation results. |
| `rag_methods` | `list[str]` | _required_ | List of RAG method names to evaluate. |
| `question_sets` | `list[str]` | _required_ | List of question set names to evaluate. |
| `assertions_filename_template` | `str` | `"{question_set}_assertions.json"` | Template for assertion filenames. |
| `answers_path_template` | `str` | `"{input_dir}/{rag_method}/{question_set}.json"` | Template for answer file paths. |
| `pass_threshold` | `float` | `0.5` | Threshold for passing the assertion score. |
| `top_k_assertions` | `int \| None` | `None` | Number of top-ranked assertions to evaluate (None = all). |
| `run_significance_test` | `bool` | `True` | Whether to run significance tests after scoring. |
| `significance_alpha` | `float` | `0.05` | Alpha level for significance tests. |
| `significance_correction` | `str` | `"holm"` | P-value correction method. |
| `run_clustered_permutation` | `bool` | `False` | Whether to run assertion-level clustered permutation tests as secondary analysis. |
| `n_permutations` | `int` | `10000` | Number of permutations for the clustered permutation test. |
| `permutation_seed` | `int \| None` | `None` | Random seed for reproducibility of permutation tests. |
| `trials` | `int` | `4` | Number of evaluation trials. |
| `llm_config` | `LLMConfig` | `LLMConfig()` | LLM configuration. |

### YAML Example

```yaml
# Multi-RAG assertion scoring configuration
input_dir: ./input
output_dir: ./output/assertion_scoring

rag_methods:
  - graphrag_global
  - vectorrag
  - lazygraphrag

question_sets:
  - data_global_questions
  - data_local_questions
  - data_linked_questions

# Assertion file template: {input_dir}/{question_set}_assertions.json
assertions_filename_template: "{question_set}_assertions.json"

# Answer file template: {input_dir}/{rag_method}/{question_set}.json
answers_path_template: "{input_dir}/{rag_method}/{question_set}.json"

pass_threshold: 0.5
top_k_assertions: null  # Use all assertions, or set to e.g. 5 for top-5

# Significance testing (runs automatically after scoring)
run_significance_test: true
significance_alpha: 0.05
significance_correction: holm

# Optional secondary analysis: assertion-level clustered permutation test
# (accounts for within-question correlation among assertions)
run_clustered_permutation: true
n_permutations: 10000
permutation_seed: 42

trials: 4

llm_config:
  auth_type: api_key
  model: gpt-4.1
  api_key: ${OPENAI_API_KEY}
  llm_provider: openai.chat
  concurrent_requests: 20
```

### Expected Directory Structure

```
input_dir/
  data_global_questions_assertions.json
  data_local_questions_assertions.json
  data_linked_questions_assertions.json
  graphrag_global/
    data_global_questions.json
    data_local_questions.json
    data_linked_questions.json
  vectorrag/
    data_global_questions.json
    data_local_questions.json
    data_linked_questions.json
  lazygraphrag/
    data_global_questions.json
    data_local_questions.json
    data_linked_questions.json
```

### Output Structure

```
output_dir/
  data_global_questions/
    graphrag_global_assertion_scores.csv
    graphrag_global_summary_by_question.csv
    graphrag_global_summary_by_assertion.csv
    vectorrag_assertion_scores.csv
    ...
    significance_per_question.csv
  data_local_questions/
    ...
  assertion_scores_summary.csv
  assertion_scores_pivot_summary.csv
  model_usage.json
```

---

## Chunk Assertion Scoring Configuration

This workflow evaluates **retrieved chunks**, not generated answers, against
per-question assertions. See [Chunk Assertion Scoring](../evaluation/chunk_assertion.md)
for a plain-language explanation.

Create a scaffold:

```sh
benchmark-qed config init autoe_chunk_assertion ./local/chunk_assertion_test
```

From the project directory, provide the retrieval results, assertions, and
model credentials, then run:

```sh
cd ./local/chunk_assertion_test
benchmark-qed data download example_answers input
benchmark-qed autoe chunk-assertion-scores settings.yaml output
```

The downloaded example archive contains the retrieval and assertion files used
by the scaffold. For your own data, replace those paths in `settings.yaml`.

### Configuration Fields

| Field | Type | Default | Description |
|---|---|---|---|
| `generated.name` | `str` | _required_ | Label for the retriever. |
| `generated.retrieval_path` | `Path` | _set in scaffold_ | JSON array of retrieval records. |
| `assertions.assertions_path` | `Path` | _required_ | Assertions associated with each question. |
| `k_list` | `list[int]` | `[5, 10, 20, 50]` | Report metrics at each retrieval depth, plus all evaluated chunks. |
| `pass_threshold` | `float` | `0.5` | Minimum best-chunk score for an assertion to pass. |
| `max_chunks_per_question` | `int \| None` | `None` | Optional cap; keep the highest-ranked chunks. |
| `cache_config` | `CacheConfig` | Local SQLite cache | Reuse completed assertion/chunk judgments. |
| `llm_config` | `LLMConfig` | _required_ | Judge configuration. |
| `prompt_config` | Prompt configuration | Packaged defaults | System and user prompt file specifications. |
| `input_storage` / `output_storage` | `StorageConfig \| None` | `None` | Optional Blob Storage inputs and outputs. |

### Example Settings

```yaml
generated:
  name: vector_rag
  retrieval_path: input/vector_rag_short_context/data_local_retrieval_results.json
assertions:
  assertions_path: input/data_local_assertions.json
k_list: [5, 10, 20, 50]
pass_threshold: 0.5
max_chunks_per_question: null
cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/chunk_assertions
  database_name: chunk_assertions.sqlite3
llm_config:
  model: gpt-4.1
  auth_type: api_key
  api_key: ${OPENAI_API_KEY}
  llm_provider: openai.chat
  concurrent_requests: 4
prompt_config:
  system_prompt:
    prompt: prompts/assertion/chunk_assertion_system_prompt.txt
  user_prompt:
    prompt: prompts/assertion/chunk_assertion_user_prompt.txt
```

The current chunk CLI interprets both `prompt` and `template` as file-path
fields, not inline text. If a path is absent or is not a file, it falls back to
the packaged prompt. These chunk-specific specifications differ from the
`text` key used for inline prompts in other AutoE configurations.

### Input Records

Retrieval records use `question_id`, `text` for the question, and `context` for
the retrieved chunks:

```json
[
  {
    "question_id": "q1",
    "text": "When did the policy begin?",
    "context": [
      {"chunk_id": "c1", "text": "The policy began in 2020.", "rank": 1}
    ]
  }
]
```

When ranks are absent, provide chunks in retrieval order. Assertions are matched
by question ID. For example:

```json
[
  {
    "question_id": "q1",
    "question_text": "When did the policy begin?",
    "assertions": [{"statement": "The answer states that the policy began in 2020."}]
  }
]
```

### Metrics and Cache Behavior

Each chunk receives `full_support` (1), `partial_support` (0.5), or `no_support`
(0). For each assertion, evaluation uses the best single chunk within the
selected depth; it does not combine multiple partial chunks into full support.

- **Coverage:** Per-question fraction of scored assertions meeting the pass
  threshold, averaged across questions.
- **Strict coverage:** Per-question fraction with full support, averaged across
  questions.
- **Coverage strength:** Mean best-chunk score for scored assertions.

Output includes summaries for the configured depths and per-question debug
records. Cache identity includes assertion and chunk contents and the judgment
configuration. Changing `k_list` or `pass_threshold` can reuse compatible
judgments while recomputing the summaries. See [Evaluation Caches](cache.md)
for alternate backends and clearing guidance.

---

## Negative Assertion-Based Scoring Configuration

This section describes the configuration schema for evaluating generated answers
against assertions that require specified content to be absent. The
`negative-assertion-scores` command supports **single-RAG evaluation** and uses
separate prompts that handle both positive and negative assertions.

For model configuration, see [LLM Configuration](llm_config.md). For a complete
walkthrough, see [Scoring RAG answers against negative assertions](../developing.md#scoring-rag-answers-against-negative-assertions).

### CLI Usage

```sh
benchmark-qed autoe negative-assertion-scores config.yaml output_dir
```

Both the configuration path and output directory are required. The command
supports the same JSON-key, model-usage, score-ID, and storage options as
single-RAG `assertion-scores`. Use
`benchmark-qed autoe negative-assertion-scores --help` for all options.

To create a template configuration file, run:

```sh
benchmark-qed config init autoe_negative_assertion ./local/negative_assertion_test
```

To create a template with active Azure Blob Storage configuration:

```sh
benchmark-qed config init autoe_negative_assertion ./local/negative_assertion_test --storage-type blob --base-dir negative_assertion_test
```

The interactive `benchmark-qed init` wizard also offers this workflow.
For information about initialization, refer to [Config Init CLI](config_init.md).

---

### Classes and Fields

#### `NegativeAssertionConfig`

Extends `AssertionConfig` with separate system and user prompt defaults. Input
schemas, scoring, aggregation, and cache behavior are unchanged.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `generated` | `Condition` | _required_ | Generated answers to evaluate. |
| `assertions` | `Assertions` | _required_ | Positive and negative assertions to evaluate. |
| `pass_threshold` | `float` | `0.5` | Threshold for passing an assertion. |
| `trials` | `int` | `4` | Number of trials per question-assertion pair. |
| `llm_config` | `LLMConfig` | `LLMConfig()` | Model and provider configuration. |
| `cache_config` | `CacheConfig` | SQLite under `.benchmark_qed_cache/assertion` | Cache for completed judgments. |
| `prompt_config` | `AutoEPromptConfig` | Negative-assertion prompt pair | Custom prompts override the defaults when supplied. |

---

### YAML Example

The generated configuration selects the sample input files and separate prompts:

```yaml
generated:
  name: vector_rag
  answer_base_path: input/negative_assertion_answers.json

assertions:
  assertions_path: input/negative_assertions.json

pass_threshold: 0.5
trials: 4

cache_config:
  type: sqlite
  storage:
    type: file
    base_dir: .benchmark_qed_cache/assertion
  database_name: assertion.sqlite3

llm_config:
  auth_type: api_key
  model: gpt-4.1
  api_key: ${OPENAI_API_KEY}
  llm_provider: openai.chat
  concurrent_requests: 4

prompt_config:
  user_prompt:
    prompt: prompts/negative_assertion_user_prompt.txt
  system_prompt:
    prompt: prompts/negative_assertion_system_prompt.txt
```

Set `OPENAI_API_KEY` in `.env` or your environment. Omitting `prompt_config` when
using `negative-assertion-scores` selects the packaged negative-assertion defaults.
Changing prompt contents creates different cache entries. For cache inspection
and disabling reuse, see [Evaluation Caches](cache.md#standard-assertion-score-cache-behavior).

---

### Sample Inputs

Download the sample answers, assertions, and expected-score labels:

```sh
benchmark-qed data download negative_assertion_examples ./local/negative_assertion_test/input
```

Accept the MIT license notice when prompted. The bundled samples work offline
and match the generated input paths. Scoring still requires a configured LLM.
See [Data Download CLI](data.md#negative-assertion-examples) for file descriptions
and storage options.

The six fictional answers cover ten assertions, with six expected passes and four
intentional failures per trial. Compare your results with
`negative_assertion_expected_scores.json`; these are reference labels, not
guaranteed live-model outputs.

### Assertion Examples

Positive and negative assertions use the same format and can be mixed:

```json
[
  {
    "question_id": "clean-answer",
    "question_text": "Who leads the fictional Atlas project?",
    "assertions": [
      "The answer identifies Avery as the Atlas project lead.",
      "The answer does not mention the fictional internal codename Blue Finch."
    ]
  }
]
```

The score always measures **satisfaction**, not the presence of a claim:

| Assertion | Answer | Score |
|-----------|--------|-------|
| The answer does not mention Blue Finch. | Avery leads Atlas. | `1` (prohibited content absent) |
| The answer does not mention Blue Finch. | The codename is Blue Finch. | `0` (prohibited content present) |
| The answer does not mention a secret tunnel. | There is no secret tunnel. | `0` (a denial still mentions it) |
| The answer does not claim that a secret tunnel exists. | There is no secret tunnel. | `1` (denial, not assertion) |

The judge checks the entire answer, including paraphrases and strong implications,
unless a literal text check is requested. Absence is sufficient; an explicit
denial is not required. Content appearing only in the question or assertion does
not count as content in the answer.

### Output Structure

```text
output_dir/
  assertion_scores.csv
  assertion_summary_by_question.csv
  assertion_summary_by_assertion.csv
  eval_summary.json
  model_usage.json
```

### Evaluation Behavior and Limitations

- Existing `config init autoe_assertion` and `autoe assertion-scores` defaults
  remain unchanged. Existing copied or custom prompts are not changed automatically.
- This is LLM-as-a-judge evaluation, not a deterministic leakage filter. Pair
  negative assertions with positive assertions to assess answer completeness.
- The multi-RAG CLI pipeline and high-level staged hierarchical scorer do not
  forward custom templates to their internal calls and still use the original
  prompts. Chunk scoring measures passage support, not answer-level absence.
- Python callers can pass the opt-in templates through `assessment_system_prompt`
  and `assessment_user_prompt`. Joint hierarchical evaluation has
  `negative_hierarchical_assertion_system_prompt.txt`, paired with the original
  `hierarchical_assertion_user_prompt.txt`. Supporting/discovery evaluation has
  `negative_supporting_discovery_system_prompt.txt`, paired with the original
  `supporting_discovery_user_prompt.txt`. For staged evaluation with this guidance,
  call the global and supporting evaluators separately with their respective
  templates. Absence alone does not count as discovery.

---

## Hierarchical Assertion Scoring Configuration

This section describes the configuration schema for evaluating generated answers against hierarchical assertions (global assertions with supporting assertions) using the LLM-as-a-Judge approach. This is useful when you have multi-level assertions where a global claim is supported by more specific sub-claims.

The `hierarchical-assertion-scores` command **auto-detects** the config format and supports both single-RAG and multi-RAG evaluation.

### CLI Usage

```sh
# Single-RAG mode (output directory required)
benchmark-qed autoe hierarchical-assertion-scores config.yaml output_dir

# Multi-RAG mode (output in config, includes significance testing)
benchmark-qed autoe hierarchical-assertion-scores config.yaml
```

The command auto-detects the config format:

- **Single-RAG**: Config has `generated` key → requires output argument
- **Multi-RAG**: Config has `rag_methods` key → output in config, includes significance testing

---

### Single-RAG Configuration (Legacy)

#### `HierarchicalAssertionConfig`
Top-level configuration for scoring generated answers against hierarchical assertions.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `generated` | `Condition` | _required_ | The condition containing the generated answers to be evaluated. |
| `assertions` | `Assertions` | _required_ | The assertions with supporting_assertions field for hierarchical scoring. |
| `mode` | `str` | `"staged"` | Evaluation mode: `"staged"` (default) evaluates global assertions first, then supporting assertions only for passed globals. `"joint"` evaluates both together (cheaper but may have anchoring bias). |
| `pass_threshold` | `float` | `0.5` | Threshold for passing the assertion score. |
| `detect_discovery` | `bool` | `true` | Whether to detect information in answers beyond supporting assertions. |
| `llm_config` | `LLMConfig` | `LLMConfig()` | Configuration for the LLM used in scoring. |
| `trials` | `int` | `4` | Number of trials to run for each assertion. |

---

### Evaluation Modes

- **`staged`** (default): Evaluates global assertions first using standard scoring, then evaluates supporting assertions only for globals that passed. This ensures the global pass rate matches what you'd get from standard assertion scoring. More expensive but avoids anchoring bias.

- **`joint`**: Evaluates global and supporting assertions together in a single LLM call. Cheaper but may have anchoring bias where supporting assertion results influence the global evaluation.

---

### YAML Example (Single-RAG)

```yaml
generated:
  name: graphrag_global
  answer_base_path: input/graphrag_global/activity_global.json

assertions:
  assertions_path: input/hierarchical_assertions.json

# Evaluation mode: "staged" (default) or "joint"
mode: staged

# Pass threshold for assertions
pass_threshold: 0.5

# Whether to detect discovery (info beyond supporting assertions)
detect_discovery: true

trials: 4

llm_config:
  auth_type: api_key
  model: gpt-4.1
  api_key: ${OPENAI_API_KEY}
  llm_provider: openai.chat
  concurrent_requests: 20
```

---

### Multi-RAG Configuration

This format evaluates multiple RAG methods against the same hierarchical assertions in a single command, with optional statistical significance testing at the end.

#### `MultiRAGHierarchicalAssertionConfig`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `input_dir` | `Path` | _required_ | Base directory containing RAG method answer files and assertions. |
| `output_dir` | `Path` | _required_ | Directory to save evaluation results. |
| `rag_methods` | `list[str]` | _required_ | List of RAG method names to evaluate. |
| `assertions_file` | `str` | _required_ | Path to hierarchical assertions file (relative to input_dir or absolute). |
| `answers_path_template` | `str` | `"{input_dir}/{rag_method}/data_global.json"` | Template for answer file paths. |
| `question_id_key` | `str` | `"question_id"` | Column name for question ID. |
| `question_text_key` | `str` | `"question_text"` | Column name for question text. |
| `answer_text_key` | `str` | `"answer"` | Column name for answer text. |
| `supporting_assertions_key` | `str` | `"supporting_assertions"` | Column name for supporting assertions. |
| `pass_threshold` | `float` | `0.5` | Threshold for passing the assertion score. |
| `mode` | `str` | `"staged"` | Evaluation mode: `"staged"` or `"joint"`. |
| `run_significance_test` | `bool` | `True` | Whether to run significance tests after scoring. |
| `significance_alpha` | `float` | `0.05` | Alpha level for significance tests. |
| `significance_correction` | `str` | `"holm"` | P-value correction method. |
| `run_clustered_permutation` | `bool` | `False` | Whether to run assertion-level clustered permutation tests as secondary analysis. |
| `n_permutations` | `int` | `10000` | Number of permutations for clustered permutation tests. |
| `permutation_seed` | `int \| None` | `None` | Random seed for reproducibility of permutation tests. |
| `trials` | `int` | `4` | Number of evaluation trials. |
| `llm_config` | `LLMConfig` | `LLMConfig()` | LLM configuration. |

### YAML Example (Multi-RAG)

```yaml
# Multi-RAG hierarchical assertion scoring configuration
input_dir: ./input
output_dir: ./output/hierarchical_assertion_scoring

rag_methods:
  - graphrag_global
  - vectorrag
  - lazygraphrag

# Path to hierarchical assertions file (relative to input_dir)
assertions_file: data_global_assertions.json

# Answer file template
answers_path_template: "{input_dir}/{rag_method}/data_global.json"

# Column names in the data files
question_id_key: question_id
question_text_key: question  # Use "question" if that's the column name in answers
answer_text_key: answer
supporting_assertions_key: supporting_assertions

# Evaluation mode: "staged" (default) or "joint"
mode: staged

pass_threshold: 0.5

# Significance testing (runs automatically after scoring)
run_significance_test: true
significance_alpha: 0.05
significance_correction: holm

# Clustered permutation test (optional secondary analysis)
# Runs assertion-level tests that account for within-question correlation
# by permuting RAG method labels at the question level (Gail et al., 1996).
run_clustered_permutation: false  # Set to true to enable
n_permutations: 10000
permutation_seed: null  # Set for reproducibility

trials: 4

llm_config:
  auth_type: api_key
  model: gpt-4.1
  api_key: ${OPENAI_API_KEY}
  llm_provider: openai.chat
  concurrent_requests: 20
```

### Expected Directory Structure (Multi-RAG)

```
input_dir/
  data_global_assertions.json
  graphrag_global/
    data_global.json
  vectorrag/
    data_global.json
  lazygraphrag/
    data_global.json
```

### Output Structure (Multi-RAG)

```
output_dir/
  graphrag_global/
    hierarchical_scores_raw.csv
    hierarchical_scores_aggregated.csv
  vectorrag/
    hierarchical_scores_raw.csv
    hierarchical_scores_aggregated.csv
  lazygraphrag/
    hierarchical_scores_raw.csv
    hierarchical_scores_aggregated.csv
  all_hierarchical_scores.csv
  hierarchical_comparison_summary.csv
  significance_summary.csv                                  # If run_significance_test=true
  significance_global_pass_rate_group_stats.csv              #   Per-metric detailed files
  significance_global_pass_rate_omnibus.csv
  significance_global_pass_rate_pairwise.csv
  significance_support_level_group_stats.csv
  significance_support_level_omnibus.csv
  significance_support_level_pairwise.csv
  significance_supporting_pass_rate_group_stats.csv
  significance_supporting_pass_rate_omnibus.csv
  significance_supporting_pass_rate_pairwise.csv
  significance_discovery_rate_group_stats.csv
  significance_discovery_rate_omnibus.csv
  significance_discovery_rate_pairwise.csv
  significance_global_pass_rate_clustered_group_stats.csv    # If run_clustered_permutation=true
  significance_global_pass_rate_clustered_omnibus.csv
  significance_global_pass_rate_clustered_pairwise.csv
  significance_support_level_clustered_group_stats.csv
  significance_support_level_clustered_omnibus.csv
  significance_support_level_clustered_pairwise.csv
  significance_supporting_pass_rate_clustered_group_stats.csv
  significance_supporting_pass_rate_clustered_omnibus.csv
  significance_supporting_pass_rate_clustered_pairwise.csv
  significance_discovery_rate_clustered_group_stats.csv
  significance_discovery_rate_clustered_omnibus.csv
  significance_discovery_rate_clustered_pairwise.csv
  model_usage.json
```

---

> 📋 Hierarchical assertions json example:
```json
[
  {
    "question_id": "abc123",
    "question_text": "How did the company's strategy evolve over time?",
    "assertions": [
      {
        "statement": "The response describes the company's strategic evolution across multiple phases.",
        "supporting_assertions": [
          {"id": "sa1", "statement": "The response mentions the initial focus on product development."},
          {"id": "sa2", "statement": "The response describes the expansion into new markets."},
          {"id": "sa3", "statement": "The response covers the pivot to subscription-based revenue."}
        ]
      }
    ]
  }
]
```

### Output Metrics

The hierarchical scoring produces additional metrics beyond standard assertion scoring:

| Metric | Description |
|--------|-------------|
| `global_score` | Binary (0/1) indicating if the global assertion passed. |
| `global_score_overridden` | True if the global score was forced to 0 due to having no supporting evidence and no discovery. |
| `support_level` | Ratio of supporting assertions that passed (0.0 to 1.0). |
| `n_supporting` | Total number of supporting assertions. |
| `n_supporting_passed` | Number of supporting assertions that passed. |
| `has_discovery` | Whether the answer contains information beyond the supporting assertions. |

> ⚠️ **Note**: If a global assertion passes but has `support_level=0` and `has_discovery=False`, the `global_score` is automatically overridden to 0 (fail). This catches suspicious passes where the LLM said the global claim is satisfied but provided no evidence. The `global_score_overridden` field tracks when this occurs.

---

## Assertion Significance Testing

After running assertion scoring for multiple RAG methods, you can perform statistical significance testing to determine if the observed differences in scores are statistically significant.

> ⚠️ **Prerequisites**: The significance testing commands assume that assertion scoring has **already been run** and that score files exist in the output directory. Run `assertion-scores` or `hierarchical-assertion-scores` first to generate the required input files.

### Standard Assertion Significance Testing

To run significance tests on standard assertion scores, use the CLI command:

```sh
benchmark-qed autoe assertion-significance config.yaml
```

#### Configuration Schema

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `output_dir` | `Path` | _required_ | Directory containing assertion scoring results. |
| `rag_methods` | `list[str]` | _required_ | List of RAG method names to compare (must match subdirectory names). |
| `question_sets` | `list[str]` | _required_ | List of question set names to analyze. |
| `alpha` | `float` | `0.05` | Significance level for hypothesis tests. |
| `correction_method` | `str` | `"holm"` | P-value correction method: `"holm"`, `"bonferroni"`, or `"fdr_bh"`. |
| `run_clustered_permutation` | `bool` | `False` | Whether to run assertion-level clustered permutation tests as secondary analysis. |
| `n_permutations` | `int` | `10000` | Number of permutations for the clustered permutation test. |
| `permutation_seed` | `int \| None` | `None` | Random seed for reproducibility of permutation tests. |

#### YAML Example

```yaml
# Standard assertion significance test configuration
output_dir: ./output/assertion_scoring

rag_methods:
  - graphrag_global
  - vectorrag
  - lazygraphrag

question_sets:
  - data_global_questions
  - data_local_questions
  - data_linked_questions

alpha: 0.05
correction_method: holm

# Optional secondary analysis
run_clustered_permutation: true
n_permutations: 10000
permutation_seed: 42
```

#### Expected Directory Structure

The command expects assertion scoring results organized as:

```
output_dir/
  data_global_questions/
    graphrag_global_summary_by_question.csv
    graphrag_global_summary_by_assertion.csv
    vectorrag_summary_by_question.csv
    vectorrag_summary_by_assertion.csv
    lazygraphrag_summary_by_question.csv
    lazygraphrag_summary_by_assertion.csv
  data_local_questions/
    graphrag_global_summary_by_question.csv
    graphrag_global_summary_by_assertion.csv
    vectorrag_summary_by_question.csv
    vectorrag_summary_by_assertion.csv
    lazygraphrag_summary_by_question.csv
    lazygraphrag_summary_by_assertion.csv
```

Each summary file should contain `success` and `fail` columns for per-question accuracy calculation.

If `run_clustered_permutation` is enabled, `*_summary_by_assertion.csv` files are also used, and additional outputs are saved per question set:

- `significance_group_stats_clustered.csv`
- `significance_omnibus_clustered.csv`
- `significance_pairwise_clustered.csv` (only when pairwise post-hoc comparisons exist)

---

### Hierarchical Assertion Significance Testing

> 💡 **Note**: If you use multi-RAG mode with `run_significance_test: true`, significance tests are run automatically. This standalone command is only needed when you want to run significance tests on previously generated scores, or when you ran single-RAG scoring for each method separately.

To run significance tests on hierarchical assertion scores, use the CLI command:

```sh
benchmark-qed autoe hierarchical-assertion-significance config.yaml
```

This tests four metrics:

| Metric | Description |
|--------|-------------|
| `global_pass_rate` | Per-question global assertion pass rate |
| `support_level` | Per-question average support level |
| `supporting_pass_rate` | Per-question supporting assertion pass rate |
| `discovery_rate` | Per-question discovery rate |

#### Configuration Schema

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `scores_dir` | `Path` | _required_ | Directory containing aggregated hierarchical scores CSVs. |
| `rag_methods` | `list[str]` | _required_ | List of RAG method names to compare. |
| `scores_filename_template` | `str` | `"{rag_method}_hierarchical_scores_aggregated.csv"` | Filename template for aggregated scores. Use `{rag_method}` placeholder. |
| `alpha` | `float` | `0.05` | Significance level for hypothesis tests. |
| `correction_method` | `str` | `"holm"` | P-value correction method: `"holm"`, `"bonferroni"`, or `"fdr_bh"`. |
| `output_dir` | `Path \| None` | `None` | Optional directory to save significance test results as CSV files. |
| `run_clustered_permutation` | `bool` | `False` | Whether to run assertion-level clustered permutation tests as secondary analysis. |
| `n_permutations` | `int` | `10000` | Number of permutations for the clustered permutation test. |
| `permutation_seed` | `int \| None` | `None` | Random seed for reproducibility of permutation tests. |

#### YAML Example

```yaml
# Hierarchical assertion significance test configuration
scores_dir: ./output/hierarchical_scoring

rag_methods:
  - graphrag_global
  - vectorrag
  - lazygraphrag

# Template for finding aggregated score files
scores_filename_template: "{rag_method}_hierarchical_scores_aggregated.csv"

alpha: 0.05
correction_method: holm

# Optional: save detailed results to CSV
output_dir: ./output/significance

# Clustered permutation test (optional secondary analysis)
# Runs assertion-level tests that account for within-question correlation.
run_clustered_permutation: false  # Set to true to enable
n_permutations: 10000
permutation_seed: null  # Set for reproducibility
```

#### Output Files

When `output_dir` is provided, for each of the four metrics (`global_pass_rate`, `support_level`, `supporting_pass_rate`, `discovery_rate`) the following files are saved:

- `significance_{metric}_group_stats.csv` - Per-method descriptive statistics (n, mean, std, median, min, max)
- `significance_{metric}_omnibus.csv` - Omnibus test result (test name, statistic, p-value)
- `significance_{metric}_pairwise.csv` - Pairwise post-hoc comparisons with corrected p-values

If `run_clustered_permutation` is enabled, the same three files are also produced for the assertion-level clustered permutation tests, using the key `{metric}_clustered` (e.g., `significance_global_pass_rate_clustered_omnibus.csv`).

---

### Statistical Tests Used

The significance testing uses the following statistical tests:

| Test Type | Test Used | When Applied |
|-----------|-----------|--------------|
| Omnibus (paired) | Friedman test | When comparing same questions across methods |
| Omnibus (unpaired) | Kruskal-Wallis test | When questions differ across methods |
| Post-hoc (paired) | Wilcoxon signed-rank | Pairwise comparisons with paired data |
| Post-hoc (unpaired) | Mann-Whitney U | Pairwise comparisons with unpaired data |
| Assertion-level (clustered) | Clustered permutation test | When testing at assertion level with within-question correlation (optional secondary analysis) |

P-value correction is applied to post-hoc tests to control for multiple comparisons.

> 💡 **Clustered Permutation Test**: This optional secondary analysis tests significance at the assertion level while accounting for the fact that assertions within the same question are correlated (they share the same RAG answer). It permutes RAG method labels at the question (cluster) level, preserving the within-question correlation structure. This is a well-established approach from cluster-randomized trial methodology (Gail et al., 1996; Ernst, 2004). Enable with `run_clustered_permutation: true`.

---

## CLI Reference

This section documents the command-line interface of the BenchmarkQED's AutoE package.

::: mkdocs-typer2
    :module: benchmark_qed.autoe.cli
    :name: autoe