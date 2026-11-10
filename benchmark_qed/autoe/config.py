# Copyright (c) 2025 Microsoft Corporation.
"""Scoring configuration models."""

from pathlib import Path
from typing import Any, Literal, Self

from graphrag_cache import CacheConfig, CacheType
from graphrag_storage.storage_config import StorageConfig
from pydantic import BaseModel, Field, model_validator

from benchmark_qed.autoe.assertion.hierarchical import HierarchicalMode
from benchmark_qed.autoe.prompts import assertion as assertion_prompts
from benchmark_qed.autoe.prompts import pairwise as pairwise_prompts
from benchmark_qed.autoe.prompts import reference as reference_prompts
from benchmark_qed.cache import create_default_cache_config
from benchmark_qed.config.llm_config import LLMConfig
from benchmark_qed.config.model.score import (
    Assertions,
    Condition,
    Criteria,
    pairwise_scores_criteria,
    reference_scores_criteria,
)
from benchmark_qed.config.prompt_config import PromptConfig

# Available relevance assessor types
RelevanceAssessorType = Literal["rationale", "bing"]


class TextUnitFieldsConfig(BaseModel):
    """Configuration for mapping text unit column names from input data.

    Use this to map column names from your parquet/JSON file to the expected fields.
    Set a field to None if the column doesn't exist and should be auto-generated.
    """

    id_col: str = Field(
        default="id",
        description="Column name for unique text unit identifier.",
    )

    text_col: str = Field(
        default="text",
        description="Column name for text content.",
    )

    embedding_col: str | None = Field(
        default="text_embedding",
        description="Column name for embeddings. Set to None to auto-generate embeddings.",
    )

    short_id_col: str | None = Field(
        default="short_id",
        description="Column name for short ID. Set to None to auto-generate from index.",
    )


class AutoEPromptConfig(BaseModel):
    """Configuration for prompts used in AutoE scoring."""

    user_prompt: PromptConfig = Field(
        ...,
        description="User prompt configuration for scoring.",
    )

    system_prompt: PromptConfig = Field(
        ...,
        description="System prompt configuration for scoring.",
    )


class BaseAutoEConfig(BaseModel):
    """Base configuration for AutoE scoring."""

    llm_config: LLMConfig = Field(
        default_factory=LLMConfig,
        description="Configuration for the LLM to use for scoring.",
    )

    trials: int = Field(
        default=4,
        description="Number of trials to run for each condition.",
    )

    prompt_config: AutoEPromptConfig = Field(
        ...,
        description="Configuration for prompts used in scoring.",
    )

    input_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for reading input from Azure Blob Storage. When omitted, reads from local filesystem paths.",
    )

    output_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for writing output to Azure Blob Storage. When omitted, writes to the local filesystem path specified in the CLI.",
    )

    @model_validator(mode="after")
    def check_trials_even(self) -> Self:
        """Check if the number of trials is even."""
        if self.trials % 2 != 0:
            msg = "The number of trials must be even to allow for counterbalancing of conditions."
            raise ValueError(msg)
        return self


class PairwiseConfig(BaseAutoEConfig):
    """Configuration for scoring a set of conditions."""

    base: Condition | None = Field(default=None, description="Base Conditions.")

    others: list[Condition] = Field(
        default_factory=list,
        description="Other Conditions to compare against the base.",
    )

    question_sets: list[str] = Field(
        default_factory=list,
        description="List of question sets to use for scoring.",
    )

    criteria: list[Criteria] = Field(
        default_factory=pairwise_scores_criteria,
        description="List of criteria to use for scoring.",
    )

    cache_config: CacheConfig = Field(
        default_factory=lambda: create_default_cache_config(
            ".benchmark_qed_cache/pairwise",
            database_name="pairwise.sqlite3",
        ),
        description="GraphRAG cache configuration for pairwise judgements.",
    )

    prompt_config: AutoEPromptConfig = Field(
        default=AutoEPromptConfig(
            user_prompt=PromptConfig(
                prompt=Path(pairwise_prompts.__file__).parent
                / "pairwise_user_prompt.txt",
            ),
            system_prompt=PromptConfig(
                prompt=Path(pairwise_prompts.__file__).parent
                / "pairwise_system_prompt.txt",
            ),
        ),
        description="Configuration for prompts used in pairwise scoring.",
    )


class CalibratedAbsoluteCalibrationConfig(BaseModel):
    """Configuration for calibrating an absolute answer-quality scale."""

    llm_config: LLMConfig = Field(
        default_factory=LLMConfig,
        description="Configuration for the LLM used to rank calibration batches.",
    )
    calibration: list[Condition] = Field(
        min_length=1,
        description="Answer files used to build the frozen scale.",
    )
    criteria: list[Criteria] = Field(
        default_factory=pairwise_scores_criteria,
        min_length=1,
        description="Independent dimensions to calibrate.",
    )
    appearances: int = Field(
        default=3,
        ge=1,
        description="Number of ranking-batch appearances per answer.",
    )
    refinement_batches: int = Field(
        default=8,
        ge=0,
        description="Maximum closest-adjacent-pair comparisons after initial ranking. Set to 0 to disable refinement.",
    )
    max_batch_size: int = Field(
        default=5,
        ge=2,
        le=5,
        description="Maximum answers in one ranking batch.",
    )
    seed: int = Field(default=0, description="Deterministic scheduling seed.")
    k_factor: float = Field(default=24.0, gt=0, description="Elo K-factor.")
    initial_rating: float = Field(
        default=1500.0,
        description="Initial Elo rating for every calibration answer.",
    )
    cache_config: CacheConfig = Field(
        default_factory=lambda: create_default_cache_config(
            ".benchmark_qed_cache/absolute_calibrate",
            database_name="absolute_calibrate.sqlite3",
        ),
        description="Cache for completed calibration batch rankings.",
    )
    input_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for input answer files.",
    )
    output_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for the calibration state.",
    )


class CalibratedAbsoluteScoringConfig(BaseModel):
    """Configuration for scoring unseen answers on a calibrated scale."""

    llm_config: LLMConfig = Field(
        default_factory=LLMConfig,
        description="Configuration for the LLM used for exemplar classification.",
    )
    calibration_path: Path = Field(
        description="Path to the frozen calibration-state JSON file. Local paths may be absolute or relative to the command's working directory; with input_storage, the path is relative to that storage.",
    )
    generated: list[Condition] = Field(
        min_length=1,
        description="Unseen answer files to score.",
    )
    passes: Literal[1, 3] = Field(
        default=3,
        description="Use p50 only (1) or p50/p75/p25 voting (3).",
    )
    cache_config: CacheConfig = Field(
        default_factory=lambda: create_default_cache_config(
            ".benchmark_qed_cache/absolute_score",
            database_name="absolute_score.sqlite3",
        ),
        description="Cache for completed exemplar-scoring passes.",
    )
    input_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for inputs and calibration.",
    )
    output_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for score outputs.",
    )


class DifferentialPairwisePromptConfig(BaseModel):
    """Prompt configuration for differential (extract-and-judge) pairwise scoring."""

    extract_user_prompt: PromptConfig = Field(
        default=PromptConfig(
            prompt=Path(pairwise_prompts.__file__).parent
            / "pairwise_extract_user_prompt.txt",
        ),
        description="User prompt for the common/unique extraction step.",
    )
    extract_system_prompt: PromptConfig = Field(
        default=PromptConfig(
            prompt=Path(pairwise_prompts.__file__).parent
            / "pairwise_extract_system_prompt.txt",
        ),
        description="System prompt for the common/unique extraction step.",
    )
    judge_user_prompt: PromptConfig = Field(
        default=PromptConfig(
            prompt=Path(pairwise_prompts.__file__).parent
            / "pairwise_unique_judge_user_prompt.txt",
        ),
        description="User prompt for judging the unique content.",
    )
    judge_system_prompt: PromptConfig = Field(
        default=PromptConfig(
            prompt=Path(pairwise_prompts.__file__).parent
            / "pairwise_unique_judge_system_prompt.txt",
        ),
        description="System prompt for judging the unique content.",
    )


class DifferentialPairwiseConfig(BaseModel):
    """Configuration for differential (extract-and-judge) pairwise scoring.

    Reduces length/formatting bias by extracting the common and unique content of
    each answer and judging only the unique content on the configured criteria
    (the standard defaults or any user-defined criteria).
    This extends the standard pairwise flow; it does not replace it.
    """

    llm_config: LLMConfig = Field(
        default_factory=LLMConfig,
        description="Configuration for the LLM to use for scoring.",
    )

    criteria: list[Criteria] = Field(
        default_factory=pairwise_scores_criteria,
        description="List of criteria to judge on the extracted unique content.",
    )

    trials: int = Field(
        default=4,
        description="Number of trials to run for each condition.",
    )

    cache_config: CacheConfig = Field(
        default_factory=lambda: create_default_cache_config(
            ".benchmark_qed_cache/differential_pairwise",
            database_name="differential_pairwise.sqlite3",
        ),
        description="GraphRAG cache configuration for extraction and verdict stages.",
    )

    input_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for reading input from Azure Blob Storage. When omitted, reads from local filesystem paths.",
    )

    output_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for writing output to Azure Blob Storage. When omitted, writes to the local filesystem path specified in the CLI.",
    )

    base: Condition | None = Field(default=None, description="Base Conditions.")

    others: list[Condition] = Field(
        default_factory=list,
        description="Other Conditions to compare against the base.",
    )

    question_sets: list[str] = Field(
        default_factory=list,
        description="List of question sets to use for scoring.",
    )

    prompt_config: DifferentialPairwisePromptConfig = Field(
        default_factory=DifferentialPairwisePromptConfig,
        description="Configuration for prompts used in differential pairwise scoring.",
    )

    @model_validator(mode="after")
    def check_trials_even(self) -> Self:
        """Check if the number of trials is even for order counterbalancing."""
        if self.trials % 2 != 0:
            msg = "The number of trials must be even to allow for counterbalancing of conditions."
            raise ValueError(msg)
        return self


class ReferenceConfig(BaseAutoEConfig):
    """Configuration for scoring based on reference answers."""

    reference: Condition = Field(
        ..., description="Condition with the reference answers."
    )
    generated: list[Condition] = Field(
        default_factory=list,
        description="Conditions with the generated answers to score.",
    )
    criteria: list[Criteria] = Field(
        default_factory=reference_scores_criteria,
        description="List of criteria to use for scoring.",
    )
    score_min: int = Field(1, description="Minimum score for the criteria.")
    score_max: int = Field(10, description="Maximum score for the criteria.")

    cache_config: CacheConfig = Field(
        default_factory=lambda: create_default_cache_config(
            ".benchmark_qed_cache/reference",
            database_name="reference.sqlite3",
        ),
        description="GraphRAG cache configuration for reference judgments.",
    )

    prompt_config: AutoEPromptConfig = Field(
        default=AutoEPromptConfig(
            user_prompt=PromptConfig(
                prompt=Path(reference_prompts.__file__).parent
                / "reference_user_prompt.txt",
            ),
            system_prompt=PromptConfig(
                prompt=Path(reference_prompts.__file__).parent
                / "reference_system_prompt.txt",
            ),
        ),
        description="Configuration for prompts used in reference scoring.",
    )


class AssertionConfig(BaseAutoEConfig):
    """Configuration for scoring based on assertions."""

    generated: Condition = Field(
        ...,
        description="Conditions with the generated answers to test.",
    )
    assertions: Assertions = Field(
        ...,
        description="List of assertions to use for scoring.",
    )

    pass_threshold: float = Field(
        0.5,
        description="Threshold for passing the assertion score.",
    )

    cache_config: CacheConfig = Field(
        default_factory=lambda: create_default_cache_config(
            ".benchmark_qed_cache/assertion",
            database_name="assertion.sqlite3",
        ),
        description="GraphRAG cache configuration for answer-level assertion judgments.",
    )

    prompt_config: AutoEPromptConfig = Field(
        default=AutoEPromptConfig(
            user_prompt=PromptConfig(
                prompt=Path(assertion_prompts.__file__).parent
                / "assertion_user_prompt.txt",
            ),
            system_prompt=PromptConfig(
                prompt=Path(assertion_prompts.__file__).parent
                / "assertion_system_prompt.txt",
            ),
        ),
        description="Configuration for prompts used in assertion scoring.",
    )

    @model_validator(mode="after")
    def check_trials_even(self) -> Self:
        """Even number of trials check does not apply for assertion scoring."""
        return self


class NegativeAssertionConfig(AssertionConfig):
    """Answer-level assertion scoring with opt-in negative assertion guidance."""

    prompt_config: AutoEPromptConfig = Field(
        default=AutoEPromptConfig(
            user_prompt=PromptConfig(
                prompt=Path(assertion_prompts.__file__).parent
                / "negative_assertion_user_prompt.txt",
            ),
            system_prompt=PromptConfig(
                prompt=Path(assertion_prompts.__file__).parent
                / "negative_assertion_system_prompt.txt",
            ),
        ),
        description="Prompts supporting both positive and negative assertions.",
    )


class HierarchicalAssertionConfig(BaseAutoEConfig):
    """Configuration for hierarchical assertion scoring with supporting assertions.

    This config is used for global assertions that have supporting (local) assertions.
    It evaluates both the global assertion and its supporting assertions in a single
    LLM call, computing support coverage and detecting discovery.
    """

    generated: Condition = Field(
        ...,
        description="Conditions with the generated answers to test.",
    )
    assertions: Assertions = Field(
        ...,
        description="Assertions with supporting_assertions field for hierarchical scoring.",
    )

    mode: HierarchicalMode = Field(
        default=HierarchicalMode.STAGED,
        description="Evaluation mode: 'staged' evaluates global assertions first then "
        "supporting assertions only for passed globals, 'joint' evaluates together "
        "(cheaper but may have anchoring bias).",
    )

    pass_threshold: float = Field(
        0.5,
        description="Threshold for passing the assertion score.",
    )

    detect_discovery: bool = Field(
        default=True,
        description="Whether to detect information in answers beyond supporting assertions.",
    )

    prompt_config: AutoEPromptConfig = Field(
        default=AutoEPromptConfig(
            user_prompt=PromptConfig(
                prompt=Path(assertion_prompts.__file__).parent
                / "hierarchical_assertion_user_prompt.txt",
            ),
            system_prompt=PromptConfig(
                prompt=Path(assertion_prompts.__file__).parent
                / "hierarchical_assertion_system_prompt.txt",
            ),
        ),
        description="Configuration for prompts used in hierarchical assertion scoring.",
    )

    @model_validator(mode="after")
    def check_trials_even(self) -> Self:
        """Even number of trials check does not apply for assertion scoring."""
        return self


class MultiRAGAssertionConfig(BaseAutoEConfig):
    """Configuration for assertion scoring across multiple RAG methods.

    This config enables batch evaluation of multiple RAG methods against the same
    assertions, with optional statistical significance testing at the end.
    """

    input_dir: Path = Field(
        ...,
        description="Base directory containing RAG method answer files.",
    )

    output_dir: Path = Field(
        ...,
        description="Directory to save evaluation results.",
    )

    rag_methods: list[str] = Field(
        ...,
        description="List of RAG method names to evaluate (subdirectory names in input_dir).",
    )

    question_sets: list[str] = Field(
        ...,
        description="List of question set names to evaluate.",
    )

    assertions_filename_template: str = Field(
        "{question_set}_assertions.json",
        description="Template for assertion filename in input_dir. Use {question_set} placeholder.",
    )

    answers_path_template: str = Field(
        "{input_dir}/{rag_method}/{question_set}.json",
        description="Template for answers file path. Use {input_dir}, {rag_method}, {question_set} placeholders.",
    )

    question_text_key: str = Field(
        "question_text",
        description="Column name for question text in the answer files.",
    )

    answer_text_key: str = Field(
        "answer",
        description="Column name for answer text in the answer files.",
    )

    pass_threshold: float = Field(
        0.5,
        description="Threshold for passing the assertion score.",
    )

    top_k_assertions: int | None = Field(
        None,
        description="Number of top-ranked assertions to evaluate per question. None means all.",
    )

    run_significance_test: bool = Field(
        default=True,
        description="Whether to run statistical significance tests after scoring.",
    )

    significance_alpha: float = Field(
        0.05,
        description="Alpha level for significance tests.",
    )

    significance_correction: Literal["holm", "bonferroni", "fdr_bh"] = Field(
        "holm",
        description="P-value correction method for post-hoc tests.",
    )

    run_clustered_permutation: bool = Field(
        default=False,
        description=(
            "Whether to run assertion-level clustered permutation tests "
            "as secondary analysis alongside question-level tests."
        ),
    )

    n_permutations: int = Field(
        10_000,
        description="Number of permutations for clustered permutation tests.",
    )

    permutation_seed: int | None = Field(
        None,
        description="Random seed for reproducibility of permutation tests.",
    )

    prompt_config: AutoEPromptConfig = Field(
        default=AutoEPromptConfig(
            user_prompt=PromptConfig(
                prompt=Path(assertion_prompts.__file__).parent
                / "assertion_user_prompt.txt",
            ),
            system_prompt=PromptConfig(
                prompt=Path(assertion_prompts.__file__).parent
                / "assertion_system_prompt.txt",
            ),
        ),
        description="Configuration for prompts used in assertion scoring.",
    )

    @model_validator(mode="after")
    def check_trials_even(self) -> Self:
        """Even number of trials check does not apply for assertion scoring."""
        return self


class MultiRAGHierarchicalAssertionConfig(BaseAutoEConfig):
    """Configuration for hierarchical assertion scoring across multiple RAG methods.

    This config enables batch evaluation of multiple RAG methods against the same
    hierarchical assertions, with optional statistical significance testing at the end.
    """

    input_dir: Path = Field(
        ...,
        description="Base directory containing RAG method answer files and assertions.",
    )

    output_dir: Path = Field(
        ...,
        description="Directory to save evaluation results.",
    )

    rag_methods: list[str] = Field(
        ...,
        description="List of RAG method names to evaluate (subdirectory names in input_dir).",
    )

    assertions_file: str = Field(
        ...,
        description="Path to hierarchical assertions file (relative to input_dir or absolute).",
    )

    answers_path_template: str = Field(
        "{input_dir}/{rag_method}/data_global.json",
        description="Template for answers file path. Use {input_dir}, {rag_method} placeholders.",
    )

    question_id_key: str = Field(
        "question_id",
        description="Column name for question ID in the answer files.",
    )

    question_text_key: str = Field(
        "question_text",
        description="Column name for question text in the answer files.",
    )

    answer_text_key: str = Field(
        "answer",
        description="Column name for answer text in the answer files.",
    )

    supporting_assertions_key: str = Field(
        "supporting_assertions",
        description="Column name for supporting assertions in the assertions file.",
    )

    pass_threshold: float = Field(
        0.5,
        description="Threshold for passing the assertion score.",
    )

    mode: HierarchicalMode = Field(
        default=HierarchicalMode.STAGED,
        description="Evaluation mode: 'staged' or 'joint'.",
    )

    run_significance_test: bool = Field(
        default=True,
        description="Whether to run statistical significance tests after scoring.",
    )

    significance_alpha: float = Field(
        0.05,
        description="Alpha level for significance tests.",
    )

    significance_correction: Literal["holm", "bonferroni", "fdr_bh"] = Field(
        "holm",
        description="P-value correction method for post-hoc tests.",
    )

    run_clustered_permutation: bool = Field(
        default=False,
        description=(
            "Whether to run assertion-level clustered permutation tests "
            "as secondary analysis alongside question-level tests."
        ),
    )

    n_permutations: int = Field(
        10_000,
        description="Number of permutations for clustered permutation tests.",
    )

    permutation_seed: int | None = Field(
        None,
        description="Random seed for reproducibility of permutation tests.",
    )

    prompt_config: AutoEPromptConfig = Field(
        default=AutoEPromptConfig(
            user_prompt=PromptConfig(
                prompt=Path(assertion_prompts.__file__).parent
                / "hierarchical_assertion_user_prompt.txt",
            ),
            system_prompt=PromptConfig(
                prompt=Path(assertion_prompts.__file__).parent
                / "hierarchical_assertion_system_prompt.txt",
            ),
        ),
        description="Configuration for prompts used in hierarchical assertion scoring.",
    )

    @model_validator(mode="after")
    def check_trials_even(self) -> Self:
        """Even number of trials check does not apply for assertion scoring."""
        return self


class AssertionSignificanceConfig(BaseModel):
    """Configuration for assertion significance testing across RAG methods.

    This config is used to compare assertion scores across multiple RAG methods
    using statistical significance tests.
    """

    output_dir: Path = Field(
        ...,
        description="Directory containing assertion scoring results.",
    )

    rag_methods: list[str] = Field(
        ...,
        description="List of RAG method names to compare (must match subdirectory names).",
    )

    question_sets: list[str] = Field(
        ...,
        description="List of question set names to analyze.",
    )

    alpha: float = Field(
        0.05,
        description="Significance level for hypothesis tests.",
    )

    correction_method: Literal["holm", "bonferroni", "fdr_bh"] = Field(
        "holm",
        description="P-value correction method for post-hoc tests.",
    )

    run_clustered_permutation: bool = Field(
        default=False,
        description=(
            "Whether to run assertion-level clustered permutation tests "
            "as secondary analysis."
        ),
    )

    n_permutations: int = Field(
        10_000,
        description="Number of permutations for clustered permutation tests.",
    )

    permutation_seed: int | None = Field(
        None,
        description="Random seed for reproducibility of permutation tests.",
    )

    output_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for reading inputs and writing significance results to Azure Blob Storage. When omitted, uses the local filesystem path specified in output_dir.",
    )


class HierarchicalAssertionSignificanceConfig(BaseModel):
    """Configuration for hierarchical assertion significance testing.

    This config is used to compare hierarchical assertion scores across multiple
    RAG methods using statistical significance tests on multiple metrics.
    """

    scores_dir: Path = Field(
        ...,
        description="Directory containing aggregated hierarchical scores CSVs.",
    )

    rag_methods: list[str] = Field(
        ...,
        description="List of RAG method names to compare.",
    )

    scores_filename_template: str = Field(
        "{rag_method}_hierarchical_scores_aggregated.csv",
        description="Filename template for aggregated scores. Use {rag_method} placeholder.",
    )

    alpha: float = Field(
        0.05,
        description="Significance level for hypothesis tests.",
    )

    correction_method: Literal["holm", "bonferroni", "fdr_bh"] = Field(
        "holm",
        description="P-value correction method for post-hoc tests.",
    )

    output_dir: Path | None = Field(
        None,
        description="Optional directory to save significance test results as CSV files.",
    )

    run_clustered_permutation: bool = Field(
        default=False,
        description=(
            "Whether to run assertion-level clustered permutation tests "
            "as secondary analysis."
        ),
    )

    n_permutations: int = Field(
        10_000,
        description="Number of permutations for clustered permutation tests.",
    )

    permutation_seed: int | None = Field(
        None,
        description="Random seed for reproducibility of permutation tests.",
    )

    input_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for reading aggregated score CSVs from Azure Blob Storage. When omitted, reads from the local filesystem.",
    )

    output_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for writing significance results to Azure Blob Storage. When omitted, writes to the local filesystem path specified in output_dir.",
    )


class RAGMethod(BaseModel):
    """Configuration for a RAG method to evaluate."""

    name: str = Field(..., description="Name of the RAG method.")
    retrieval_results_path: Path = Field(
        ..., description="Path to the retrieval results JSON file."
    )


class QuestionSetConfig(BaseModel):
    """Configuration for a single question set."""

    name: str = Field(
        ...,
        description="Name identifier for this question set (e.g., 'global', 'local').",
    )
    questions_path: Path = Field(..., description="Path to JSON file with questions.")


class RetrievalReferenceConfig(BaseModel):
    """Configuration for generating retrieval reference data.

    Supports multiple question sets and cluster counts for batch processing.
    Results are saved in structured subdirectories:
      output_dir/
        clusters/
          clusters_{num_clusters}.json
        {question_set_name}/
          clusters_{num_clusters}/
            reference.json
            model_usage.json
    """

    llm_config: LLMConfig = Field(
        default_factory=LLMConfig,
        description="Configuration for the LLM to use for relevance assessment.",
    )

    embedding_config: LLMConfig = Field(
        default_factory=LLMConfig,
        description="Configuration for the embedding model (used if text units need embeddings).",
    )

    # Support both single path (backward compatible) and multiple question sets
    questions_path: Path | None = Field(
        default=None,
        description="Path to JSON file with questions (for single question set mode).",
    )

    question_sets: list[QuestionSetConfig] | None = Field(
        default=None,
        description="List of question sets to process. If provided, questions_path is ignored.",
    )

    clusters_path: Path | None = Field(
        default=None,
        description="Path to JSON file with pre-computed cluster data. If not provided, clustering will be performed on text_units_path.",
    )

    text_units_path: Path = Field(
        ..., description="Path to parquet or JSON file with text units and embeddings."
    )

    output_dir: Path = Field(..., description="Directory to save reference results.")

    # Support both single value (backward compatible) and multiple cluster counts
    num_clusters: int | list[int] | None = Field(
        default=None,
        description="Number of clusters to create. Can be a single int or list of ints for multiple runs. If None, will be auto-determined.",
    )

    save_clusters: bool = Field(
        default=True,
        description="Whether to save clustering results to separate files for debugging.",
    )

    semantic_neighbors: int = Field(
        default=10,
        description="Number of semantically similar chunks to test per cluster.",
    )

    centroid_neighbors: int = Field(
        default=5,
        description="Number of centroid neighbors to test per cluster.",
    )

    relevance_threshold: int = Field(
        default=2,
        description="Minimum relevance score to consider relevant (0-3 scale).",
    )

    assessor_type: RelevanceAssessorType = Field(
        default="rationale",
        description="Type of relevance assessor: 'rationale' (structured JSON with reasoning) or 'bing' (UMBRELA DNA prompt).",
    )

    concurrent_requests: int = Field(
        default=16,
        description="Maximum number of concurrent LLM requests for relevance assessment.",
    )

    max_questions: int | None = Field(
        default=None,
        description="Maximum number of questions to process. If None, process all questions.",
    )

    text_unit_fields: TextUnitFieldsConfig = Field(
        default_factory=TextUnitFieldsConfig,
        description="Column name mappings for text unit data.",
    )

    cache_config: CacheConfig = Field(
        default_factory=lambda: CacheConfig(type=CacheType.Noop),
        description="GraphRAG cache configuration for relevance assessments.",
    )

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_cache_dir(cls, data: Any) -> Any:
        """Reject the removed cache_dir setting with actionable guidance."""
        if isinstance(data, dict) and "cache_dir" in data:
            msg = "cache_dir was replaced by cache_config"
            raise ValueError(msg)
        return data

    input_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for reading text units, clusters, and question files from Azure Blob Storage. When omitted, reads from local filesystem paths.",
    )

    output_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for writing output to Azure Blob Storage. When omitted, writes to the local filesystem path specified in output_dir.",
    )

    @model_validator(mode="after")
    def validate_question_config(self) -> Self:
        """Ensure either questions_path or question_sets is provided."""
        if self.questions_path is None and self.question_sets is None:
            msg = "Either 'questions_path' or 'question_sets' must be provided."
            raise ValueError(msg)
        return self

    def get_question_sets(self) -> list[QuestionSetConfig]:
        """Get list of question sets to process."""
        if self.question_sets is not None:
            return self.question_sets
        # Backward compatible: single questions_path
        return [QuestionSetConfig(name="default", questions_path=self.questions_path)]  # type: ignore[arg-type]

    def get_cluster_counts(self) -> list[int | None]:
        """Get list of cluster counts to process."""
        if self.num_clusters is None:
            return [None]
        if isinstance(self.num_clusters, int):
            return [self.num_clusters]
        return self.num_clusters  # type: ignore[return-value]


class RetrievalScoresConfig(BaseModel):
    """Configuration for retrieval metrics evaluation."""

    llm_config: LLMConfig = Field(
        default_factory=LLMConfig,
        description="Configuration for the LLM to use for relevance assessment.",
    )

    assessor_type: RelevanceAssessorType = Field(
        default="rationale",
        description="Type of relevance assessor: 'rationale' (structured JSON with reasoning) or 'bing' (UMBRELA DNA prompt). Must match the assessor used in generate-retrieval-reference to use the cache.",
    )

    rag_methods: list[RAGMethod] = Field(
        default_factory=list,
        description="List of RAG methods to evaluate.",
    )

    question_sets: list[str] = Field(
        default_factory=list,
        description="List of question set names to evaluate.",
    )

    reference_dir: Path = Field(
        ...,
        description="Directory containing reference data from generate-retrieval-reference.",
    )

    reference_filename: str = Field(
        default="reference.json",
        description="Filename for reference data within reference_dir.",
    )

    clusters_path: Path = Field(..., description="Path to JSON file with cluster data.")

    text_units_path: Path = Field(..., description="Path to JSON file with text units.")

    output_dir: Path = Field(..., description="Directory to save evaluation results.")

    relevance_threshold: int = Field(
        default=2,
        description="Minimum relevance score to consider relevant (0-3 scale).",
    )

    cache_config: CacheConfig = Field(
        default_factory=lambda: CacheConfig(type=CacheType.Noop),
        description="GraphRAG cache configuration shared across RAG methods.",
    )

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_cache_dir(cls, data: Any) -> Any:
        """Reject the removed cache_dir setting with actionable guidance."""
        if isinstance(data, dict) and "cache_dir" in data:
            msg = "cache_dir was replaced by cache_config"
            raise ValueError(msg)
        return data

    context_id_key: str = Field(
        default="chunk_id",
        description="Key name for chunk ID in retrieval results.",
    )

    context_text_key: str = Field(
        default="text",
        description="Key name for chunk text in retrieval results.",
    )

    cluster_match_by: str = Field(
        default="text",
        description="How to match text units to clusters: 'text' (match by text content), 'id' (match by text unit ID), or 'short_id' (match by short ID).",
    )

    run_significance_test: bool = Field(
        default=True,
        description="Whether to run statistical significance tests.",
    )

    significance_alpha: float = Field(
        default=0.05,
        description="Alpha level for significance tests.",
    )

    significance_correction: str = Field(
        default="holm",
        description="P-value correction method for post-hoc tests.",
    )

    fidelity_metric: str = Field(
        default="js",
        description="Fidelity metric to use: 'js' (Jensen-Shannon) or 'tvd' (Total Variation Distance).",
    )

    input_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for reading clusters, text units, and reference data from Azure Blob Storage. When omitted, reads from local filesystem paths.",
    )

    output_storage: StorageConfig | None = Field(
        default=None,
        description="Optional storage configuration for writing output to Azure Blob Storage. When omitted, writes to the local filesystem path specified in output_dir.",
    )
