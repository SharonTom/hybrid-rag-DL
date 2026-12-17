from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """
    Centralized Configuration Management
    =====================================

    Purpose
    -------
    This module provides a centralized configuration management layer for
    the Hybrid RAG application.

    It separates application configuration from business logic and avoids
    hardcoding environment-specific values, API credentials, model names,
    database paths, and retrieval parameters throughout the application.

    Libraries Used
    --------------

    1. pydantic
       - Provides data validation and type conversion.
       - Field() defines default values and validation constraints.
       - SecretStr protects sensitive values such as API keys from
         accidental exposure in normal object representations.

    2. pydantic-settings
       - Provides BaseSettings for loading configuration from external
         sources such as environment variables and .env files.
       - SettingsConfigDict defines how configuration sources are loaded.
       - Automatically maps environment variable names to Python fields.

    3. functools.lru_cache
       - Caches the Settings instance.
       - Avoids repeatedly creating configuration objects.
       - Provides a reusable settings instance across application modules.

    4. pathlib.Path
       - Resolves the project root directory.
       - Provides reliable, platform-independent filesystem paths.

    Configuration Loading Flow
    --------------------------

    Configuration is loaded in the following order of priority:

        1. Constructor arguments passed to Settings()
        2. Operating-system environment variables
        3. Values defined in the .env file
        4. Default values defined in this module

    For example, if DENSE_TOP_K is not defined in either the environment
    or .env file, the Python default value of 10 is used.

    Environment Variable Mapping
    ----------------------------

    Pydantic Settings automatically maps Python field names to
    environment variable names.

    Example:

        Python field:
            dense_top_k: int = Field(default=10, gt=0)

        Environment variable:
            DENSE_TOP_K=15

        Result:
            settings.dense_top_k == 15

    This mapping is automatic. No manual mapping code is required.

    By default, Pydantic uses the Python field name to identify the
    corresponding environment variable. With case_sensitive=False,
    matching is case-insensitive.

    The .env File
    -------------

    The .env file is located in the project root directory.

    It can contain configuration values such as:

        GEMINI_API_KEY=your_gemini_key
        GROQ_API_KEY=your_groq_key
        DENSE_TOP_K=10
        BM25_TOP_K=10
        FINAL_TOP_K=5

    The .env file is optional. If a variable is absent, the corresponding
    Python default is used.

    Never commit the actual .env file or expose API credentials.

    .env.example contains placeholder configuration names and safe
    example values. It can be committed to Git.

    Validation
    ----------

    Pydantic validates configuration values when the Settings object
    is created.

    Examples:

        dense_top_k: int = Field(default=10, gt=0)

        - The value must be an integer.
        - The value must be greater than zero.

        api_port: int = Field(default=8000, gt=0, le=65535)

        - The port must be between 1 and 65535.

    Invalid values raise a Pydantic ValidationError.

    Sensitive Configuration
    ------------------------

    API credentials use SecretStr instead of plain strings.

    Example:

        gemini_api_key: SecretStr | None = None

    This helps prevent accidental disclosure when configuration objects
    are represented or logged.

    The credentials are optional during application startup because
    ingestion and retrieval components should be usable without an LLM
    provider being configured.

    Provider-specific validation will be performed when the LLM
    integration is initialized.

    Accessing Configuration
    -----------------------

    Other application modules should access configuration through
    get_settings() instead of independently reading environment
    variables using os.getenv().

    Example:

        from app.core.config import get_settings

        settings = get_settings()

        model_name = settings.embedding_model
        top_k = settings.dense_top_k
        qdrant_url = settings.qdrant_url

    Caching
    -------

    get_settings() is decorated with functools.lru_cache.

    The first call creates and loads the Settings object.
    Subsequent calls reuse the cached instance.

    Configuration changes generally require an application restart
    to be picked up.

    Architectural Principle
    -----------------------

    All environment-specific configuration must be centralized in
    this module.

    Application components should depend on typed Settings attributes,
    not directly on environment variables or .env files.

    This improves maintainability, testability, portability, and
    separation of concerns.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Hybrid RAG"
    app_env: Literal["development", "testing", "production"] = "development"
    debug: bool = False

    # API server
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, gt=0, le=65535)

    # LLM providers. llm_provider picks the primary; the other one, if it has a key, is the fallback.
    llm_provider: Literal["gemini", "groq"] = "gemini"
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None

    gemini_model: str = "gemini-3.5-flash-lite"
    groq_model: str = "openai/gpt-oss-120b"

    # Embedding
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Reranking
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    # Vector database
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "iitb_lecture_chunks"

    # Application database
    sqlite_db_path: Path = PROJECT_ROOT / "data" / "hybrid_rag.db"

    # Retrieval
    dense_top_k: int = Field(default=10, gt=0)
    bm25_top_k: int = Field(default=10, gt=0)
    # Keyword index: "scan" scores every chunk per question (rank_bm25); "inverted" reads only
    # chunks containing the question's words (same scores, far faster on large corpora).
    bm25_index: Literal["scan", "inverted"] = "scan"
    final_top_k: int = Field(default=5, gt=0)
    # Candidates RRF passes to the cross-encoder; the best final_top_k are kept.
    rerank_candidates: int = Field(default=20, gt=0)

    # Context management
    max_context_tokens: int = Field(default=6000, gt=0)

    # Embedding configuration
    embedding_device: Literal["cpu", "cuda", "mps"] = "cpu"  # mps = Apple-silicon GPU
    embedding_batch_size: int = Field(default=8, gt=0)
    embedding_dimensions: int = Field(default=384, gt=0)

    # Embedding benchmark configuration
    benchmark_batch_sizes: list[int] = [8, 16, 32]
    benchmark_repetitions: int = Field(default=3, gt=0)
    benchmark_warmup: bool = True
    benchmark_memory_sample_interval: float = Field(
        default=0.05,
        gt=0,
    )

    # Kaggle dataset ingestion
    kaggle_dataset_file: str | None = None
    kaggle_dataset_sql_query: str | None = None

    # Corrective retrieval evidence threshold (lower CRAG band edge).
    # Below it the evidence is INCORRECT. Calibrated on 30 questions:
    # docs/decision/Hybrid_RAG_Final_Relevance_Gate_Decision.md
    minimum_relevance_score: float = -3.68213

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Corpus locations and upload limits
    dataset_dir: Path = PROJECT_ROOT / "dataset"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, gt=0)

    # LLM generation
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_retry_backoff_seconds: float = Field(default=1.0, ge=0)
    llm_temperature: float = Field(default=0.1, ge=0, le=2)
    llm_max_output_tokens: int = Field(default=1024, gt=0)

    # Answer validation (Step 14)
    min_citation_coverage: float = Field(default=0.6, ge=0, le=1)
    min_support_overlap: float = Field(default=0.2, ge=0, le=1)

    # CRAG corrective retrieval (Step 11). Top score at or above the
    # upper edge is CORRECT; between the edges it is AMBIGUOUS.
    # docs/decision/Phase_3_to_6_Completion_Decisions.md
    crag_correct_threshold: float = 1.70
    crag_max_attempts: int = Field(default=2, ge=0, le=5)
    crag_use_llm_judge: bool = True
    crag_use_llm_rewriter: bool = True
    # INCORRECT evidence skips local retries when web search can run (CRAG paper rule).
    crag_incorrect_straight_to_web: bool = True
    # Start the web search for multi-part questions while the first answer is written.
    crag_web_prefetch: bool = True

    # Web fallback for CRAG (off unless enabled and a key is set)
    web_search_enabled: bool = False
    tavily_api_key: SecretStr | None = None
    web_search_max_results: int = Field(default=5, gt=0, le=20)
    web_search_timeout_seconds: float = Field(default=15.0, gt=0)
    web_search_allowed_domains: list[str] = [
        "en.wikipedia.org",
        "arxiv.org",
        "pytorch.org",
        "scikit-learn.org",
        "d2l.ai",
        "distill.pub",
        "developers.google.com",
    ]


@lru_cache
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()
