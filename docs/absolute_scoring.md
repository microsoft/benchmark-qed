# Absolute Scoring

Think of calibrated absolute scoring as **building a grading ruler first, then
using that same ruler to grade new answers**, instead of asking the model to
invent a score each time.

## The whole flow

```mermaid
flowchart TD
    subgraph Calibration["1. CALIBRATE - Build the ruler"]
        A["Choose a fixed collection<br/>of questions and answers"]
        B["Choose what to judge<br/>Example: correctness"]
        C["AI ranks small groups of answers<br/>from strongest to weakest"]
        D["Combine the rankings using Elo<br/>Like a chess ranking"]
        R["Compare closest adjacent Elo pairs again<br/>Update the ratings"]
        E["Assign answers to Levels 1-5<br/>1 = lower end, 5 = higher end"]
        F["Pick example answers<br/>to represent each level"]
        G["Save and freeze the ruler"]

        A --> B --> C --> D --> R --> E --> F --> G
    end

    subgraph Scoring["2. SCORE - Use the ruler"]
        H["Take a new question and answer"]
        I["Compare it with the frozen examples<br/>Start at Level 3"]
        J["Better? Look toward Levels 4-5<br/>Worse? Look toward Levels 1-2"]
        K["Choose the closest matching level"]
        L["Repeat with different examples<br/>Normally 3 passes"]
        M["Combine the votes"]
        N["Return level, confidence,<br/>evidence, and explanation"]

        H --> I --> J --> K --> L --> M --> N
    end

    G --> I
```

## 1. Calibration: What does each level look like?

We give the AI a fixed collection of answers. It compares them in small groups,
with each answer appearing multiple times.

Those rankings produce **Elo ratings**, like the ratings used to rank chess
players. These help order the answers. Before assigning levels, we refine the
ranking by comparing adjacent answers with the smallest Elo gaps again.
By default, this is one pass over up to eight pairs, selected from the initial
ratings without additional anchor answers. The pair list stays fixed during
the pass, and its judgments update Elo in deterministic order.

Set `refinement_batches` to change the comparison limit, or to `0` to disable
refinement. We then assign the refined answers to five levels and select
representative answers, called **exemplars**, from each level.

The defaults match the reference document-ranking pipeline: three initial
appearances per answer, an Elo K-factor of 24, and up to eight refinement
comparisons. Explicit settings override these defaults; existing configurations
and frozen scales are not rewritten.

**We build a separate ruler for each criterion**, such as correctness or
completeness. A strong answer on one criterion is not automatically strong on
another.

Once saved, that ruler is frozen. New answers **do not change it**, and we do not
give those new answers Elo ratings.

Calibration must populate all five levels. If it cannot, it fails rather than
saving an incomplete ruler.

The ranking and exemplar judges assess each answer against its own question,
using only the stated criterion. They compare criterion performance rather
than shared wording or topics, and do not reward length, presentation order,
or system identity by themselves. Their explanations must identify relevant
evidence rather than invent support for a decision.

Judges receive opaque IDs rather than condition names or source/question IDs.
The saved calibration retains the mapping for audit purposes.

Each scale also records its pre-refinement ratings and order, Spearman
correlation after refinement, and the fraction of pair orders that changed.
These metrics measure stability, not whether refinement improved accuracy.

Schema-version-2 calibration artifacts bind inputs, policy, prompt contents,
and judge configuration to hashes and are verified by replay before scoring.
Older scales are not rewritten; regenerate them to use this verified format.
Scoring requires the same judge configuration and prompts used in calibration.
Cache policy version 3 prevents reuse of judgments from earlier policies.

## 2. Scoring: Which example is this new answer closest to?

For each new answer, the AI receives examples from all five levels.

It starts with the middle example:

> Compared with the Level 3 example, is this answer better, similar, or worse?

Then it looks upward or downward and chooses the closest level. Each answer is
judged against **its own question**, not against whether it says the same thing
as the examples. For an equal tie between adjacent levels, the judge chooses the
lower level and marks the result as borderline.

Normally, we do this three times, using different representative examples from
each level, not three different grading scales:

- **Pass 1:** examples near the middle of each level (the 50th percentile).
- **Pass 2:** examples toward the stronger end of each level (the 75th percentile).
- **Pass 3:** examples toward the weaker end of each level (the 25th percentile).

These percentiles are **within each level**, not across the whole collection.
If a level contains very few answers, the same example can appear in more than
one pass. The passes still request separate judgments; they do not count a
single cached judgment as multiple votes. A one-pass mode is also supported
and uses the middle examples.

CLI runs automatically reuse completed calibration/score outputs and recover
interrupted work through the configured judgment cache; no resume flag is needed.
Existing outputs take precedence over changed inputs or configuration. Remove
the relevant output to apply changes, and also disable or clear the cache for
fresh judgments. Strict hash-bound checkpoints remain an opt-in Python API feature.

### Example: Combining the votes

```mermaid
flowchart TD
    A["New answer"] --> B["Pass 1: Level 4"]
    A --> C["Pass 2: Level 4"]
    A --> D["Pass 3: Level 3"]
    B --> E["Final: Level 4<br/>Votes: 4, 4, 3<br/>Disagreement flagged"]
    C --> E
    D --> E
```

The majority wins. If all three votes differ, the middle voted level wins. For
example, votes of 2, 4, and 3 produce Level 3.

A pass can report **insufficient evidence** instead of forcing a score. The
system combines the usable votes and reduces confidence when fewer passes can
provide a score. If no pass has enough evidence, the final result is
**insufficient evidence**, with no assigned level.

## What do I get back?

For each answer and criterion, the result includes:

- **Level:** the selected grade from 1 to 5, when there is sufficient evidence.
- **Confidence:** the judge's reported confidence, adjusted for vote agreement
  and the number of usable passes.
- **Votes:** the levels selected by the usable passes.
- **Evidence and explanation:** why the answer fits that level.
- **Borderline status:** whether the selected judgment was borderline or the
  passes disagreed.

## The important limitation

**"Absolute" means the grading ruler stays fixed, not that the score is universal
truth.**

Level 5 means the higher end of **your calibration collection**. If that
collection contains only weak answers, Level 5 does not automatically mean
excellent in the real world.

Likewise, reported confidence is not a proven probability of correctness.
Review the exemplars and judgments, and use human-labeled examples when
validating whether the scale measures the quality you care about.

## Try it

- Follow the [calibration and scoring walkthrough](developing.md#calibrating-and-applying-an-absolute-answer-quality-scale)
  to create a ruler and score new answers.
- See the [AutoE CLI documentation](cli/autoe.md) for the `absolute-calibrate`
  and `absolute-score` commands.
- Use the [calibrated absolute baseline notebook](notebooks/calibrated_absolute_baseline.ipynb)
  to compare this method with direct one-shot grading.
- Use the [retrieval-budget proxy notebook](notebooks/calibrated_budget_proxy_experiment.ipynb)
  to compare **BQED absolute (1-10), pairwise, assertion, and CDR (1-5)**.
  Choose `QUESTION_SET = "data_global"` or `"data_local"`; all four paid-run
  flags default to false. `RUN_ABSOLUTE` scores only the ten-level QED ruler,
  using 1,200 classifications for 50 paired questions and four criteria.
  Its ten populated levels and within-level p50/p75/p25 exemplars are derived
  from the validated saved QED Elo ratings without calibration calls, not by
  doubling old five-level scores. Tied ratings stay tied. The ten-anchor
  protocol begins at Level 5, followed by Level 6; the normal five-level CLI
  implementation remains unchanged.
  `RUN_DOCUMENT_RANKING` uses a separately installed local
  `calibrated-document-ranking` checkout and retains its five-level calibration.
  `RUN_PAIRWISE` and `RUN_ASSERTION` retain the existing evaluator settings.
  Successful calls are cached/checkpointed for resume. Earlier pairwise,
  assertion, and CDR CSVs and caches are reused from
  `output/budget_proxy_experiment/<question_set>`.
  New absolute-10 results, its sealed calibration/checkpoints, and comparison
  reports live under `output/budget_proxy_absolute10_comparison/<question_set>`.
  Old absolute-five scores are never loaded as absolute-ten results.
  The notebook reports overall and individual-criterion wins/ties/losses,
  explicitly highlights relevance, requires all four criteria for overall
  calibrated/pairwise margins, and includes matched common-cohort summaries,
  Holm-adjusted sign tests, direction agreement, and exact paired method
  contrasts. Assertion has only overall results. Do not compare raw margin
  magnitudes across methods, or infer accuracy/superiority from fewer ties or
  separate p-values.
  Controlled-arm, repeatability, and scale-comparison workflows were removed
  from the simplified notebook; their existing files under
  `output/budget_proxy_parity` and `output/budget_proxy_scale_resolution`
  are preserved. Avoid concurrent executions writing the same evaluator's
  checkpoints. Changing inputs, model settings, or implementation requires a
  different checkpoint namespace rather than overwriting prior judgments.
- Read [Direct Absolute Baseline](evaluation/direct_absolute.md) to understand
  how direct grading differs from the frozen example-based scale.
- See [Evaluation Caches](cli/cache.md) for reusing completed judgments across
  interrupted runs.
