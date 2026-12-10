
"""Benchmark embedding throughput and process memory consumption."""

from dataclasses import dataclass
from statistics import mean
from threading import Event, Thread
from time import perf_counter, sleep
from typing import Protocol

import psutil

from app.models.chunk import Chunk


class BenchmarkProvider(Protocol):
    """Contract for a batch embedding provider."""

    def embed_batch(
        self,
        chunks: list[Chunk],
        batch_size: int = 32,
    ) -> list:
        """Generate embeddings for a batch of chunks."""
        ...


class EmbeddingBenchmarkError(RuntimeError):
    """Raised when an embedding benchmark cannot be completed."""


@dataclass(frozen=True)
class BenchmarkResult:
    """Performance measurements for one configured batch size."""

    batch_size: int
    repetitions: int
    total_chunks: int
    average_duration_seconds: float
    average_chunks_per_second: float
    average_latency_ms_per_chunk: float
    baseline_memory_mb: float
    average_peak_memory_mb: float
    peak_memory_increase_mb: float


class _MemorySampler:
    """Sample process RSS to estimate peak memory during inference."""

    def __init__(self, interval_seconds: float = 0.05) -> None:
        self.process = psutil.Process()
        self.interval_seconds = interval_seconds
        self.stop_event = Event()
        self.peak_memory_bytes = self.process.memory_info().rss
        self.thread = Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        """Continuously record the highest observed RSS."""
        while not self.stop_event.is_set():
            try:
                current = self.process.memory_info().rss
                self.peak_memory_bytes = max(
                    self.peak_memory_bytes,
                    current,
                )
            except psutil.Error:
                break

            sleep(self.interval_seconds)

    def start(self) -> None:
        """Start background memory sampling."""
        self.thread.start()

    def stop(self) -> None:
        """Stop sampling and collect one final RSS measurement."""
        self.stop_event.set()
        self.thread.join()

        try:
            current = self.process.memory_info().rss
            self.peak_memory_bytes = max(
                self.peak_memory_bytes,
                current,
            )
        except psutil.Error:
            pass


class EmbeddingBenchmark:
    """Measure embedding throughput and memory for multiple batch sizes.

    The provider and input chunks are reused across measurements.
    Model loading time is excluded from benchmark duration.

    Args:
        provider: Already-loaded batch embedding provider.
        chunks: Validated chunks from the PDF processing pipeline.
        memory_sample_interval: RSS sampling interval in seconds.
    """

    def __init__(
        self,
        provider: BenchmarkProvider,
        chunks: list[Chunk],
        memory_sample_interval: float = 0.05,
    ) -> None:
        """Initialize the benchmark."""
        if provider is None or not callable(
            getattr(provider, "embed_batch", None)
        ):
            raise ValueError(
                "provider must implement embed_batch()"
            )

        if not isinstance(chunks, list) or not chunks:
            raise ValueError("chunks must be a non-empty list")

        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, Chunk):
                raise ValueError(
                    f"Item at index {index} must be a Chunk"
                )

        if (
            isinstance(memory_sample_interval, bool)
            or not isinstance(memory_sample_interval, (int, float))
            or memory_sample_interval <= 0
        ):
            raise ValueError(
                "memory_sample_interval must be positive"
            )

        self.provider = provider
        self.chunks = chunks
        self.memory_sample_interval = float(memory_sample_interval)

    @staticmethod
    def _validate_batch_sizes(batch_sizes: list[int]) -> None:
        """Validate benchmark batch-size values."""
        if not isinstance(batch_sizes, list) or not batch_sizes:
            raise ValueError("batch_sizes must be a non-empty list")

        for batch_size in batch_sizes:
            if (
                isinstance(batch_size, bool)
                or not isinstance(batch_size, int)
                or batch_size <= 0
            ):
                raise ValueError(
                    "Every batch size must be a positive integer"
                )

        if len(set(batch_sizes)) != len(batch_sizes):
            raise ValueError("batch_sizes must not contain duplicates")

    def _warm_up(self, batch_size: int) -> None:
        """Run one unmeasured inference to warm up the model."""
        warmup_chunks = self.chunks[:batch_size]

        self.provider.embed_batch(
            chunks=warmup_chunks,
            batch_size=batch_size,
        )

    def _measure_once(
        self,
        batch_size: int,
    ) -> tuple[float, float, float]:
        """Measure one inference run and its process RSS."""
        process = psutil.Process()
        baseline_memory_bytes = process.memory_info().rss

        sampler = _MemorySampler(
            interval_seconds=self.memory_sample_interval
        )

        sampler.start()
        start_time = perf_counter()

        try:
            results = self.provider.embed_batch(
                chunks=self.chunks,
                batch_size=batch_size,
            )
        except Exception as exc:
            sampler.stop()
            raise EmbeddingBenchmarkError(
                f"Embedding failed for batch size {batch_size}"
            ) from exc

        duration = perf_counter() - start_time
        sampler.stop()

        if not isinstance(results, list):
            raise EmbeddingBenchmarkError(
                "Provider must return a list of embeddings"
            )

        if len(results) != len(self.chunks):
            raise EmbeddingBenchmarkError(
                "Embedding count does not match input chunk count"
            )

        for index, (chunk, embedding) in enumerate(
            zip(self.chunks, results)
        ):
            if embedding.chunk_id != chunk.chunk_id:
                raise EmbeddingBenchmarkError(
                    f"Embedding UUID mismatch at index {index}"
                )

        baseline_mb = baseline_memory_bytes / (1024 * 1024)
        peak_mb = sampler.peak_memory_bytes / (1024 * 1024)
        increase_mb = max(0.0, peak_mb - baseline_mb)

        return duration, baseline_mb, peak_mb

    def run(
        self,
        batch_sizes: list[int] | None = None,
        repetitions: int = 3,
        warmup: bool = True,
    ) -> list[BenchmarkResult]:
        """Benchmark each batch size and return comparative results.

        Args:
            batch_sizes: Batch sizes to compare. Defaults to 8, 16, 32.
            repetitions: Number of measured runs per batch size.
            warmup: Whether to run one unmeasured warm-up inference.

        Returns:
            One BenchmarkResult per tested batch size.
        """
        if batch_sizes is None:
            batch_sizes = [8, 16, 32]

        self._validate_batch_sizes(batch_sizes)

        if (
            isinstance(repetitions, bool)
            or not isinstance(repetitions, int)
            or repetitions <= 0
        ):
            raise ValueError("repetitions must be a positive integer")

        if not isinstance(warmup, bool):
            raise ValueError("warmup must be a boolean")

        benchmark_results = []

        for batch_size in batch_sizes:
            if warmup:
                try:
                    self._warm_up(batch_size)
                except Exception as exc:
                    raise EmbeddingBenchmarkError(
                        f"Warm-up failed for batch size {batch_size}"
                    ) from exc

            durations = []
            baseline_values = []
            peak_values = []

            for _ in range(repetitions):
                duration, baseline_mb, peak_mb = self._measure_once(
                    batch_size
                )

                durations.append(duration)
                baseline_values.append(baseline_mb)
                peak_values.append(peak_mb)

            average_duration = mean(durations)
            average_throughput = (
                len(self.chunks) / average_duration
                if average_duration > 0
                else 0.0
            )

            average_latency_ms = (
                average_duration * 1000 / len(self.chunks)
            )

            average_baseline = mean(baseline_values)
            average_peak = mean(peak_values)

            benchmark_results.append(
                BenchmarkResult(
                    batch_size=batch_size,
                    repetitions=repetitions,
                    total_chunks=len(self.chunks),
                    average_duration_seconds=average_duration,
                    average_chunks_per_second=average_throughput,
                    average_latency_ms_per_chunk=average_latency_ms,
                    baseline_memory_mb=average_baseline,
                    average_peak_memory_mb=average_peak,
                    peak_memory_increase_mb=max(
                        0.0,
                        average_peak - average_baseline,
                    ),
                )
            )

        return benchmark_results
