# Copyright 2026 X.AI Corp.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Benchmarks for the Phoenix recommendation system models.

Usage:
    uv run python benchmark.py
"""

import time

import jax
import jax.numpy as jnp

from grok import TransformerConfig
from recsys_model import HashConfig, PhoenixModelConfig
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from runners import (
    ModelRunner,
    RecsysInferenceRunner,
    RecsysRetrievalInferenceRunner,
    RetrievalModelRunner,
    create_example_batch,
    create_example_corpus,
)


def benchmark_ranking(
    emb_size: int = 128,
    history_len: int = 128,
    num_candidates: int = 32,
    num_actions: int = 19,
    batch_size: int = 4,
    num_warmup: int = 3,
    num_iters: int = 20,
):
    """Benchmark the ranking model."""
    print(f"\n{'='*60}")
    print("RANKING MODEL BENCHMARK")
    print(f"{'='*60}")
    print(f"  emb_size={emb_size}, history={history_len}, candidates={num_candidates}")
    print(f"  batch_size={batch_size}, num_actions={num_actions}")

    config = PhoenixModelConfig(
        emb_size=emb_size,
        num_actions=num_actions,
        history_seq_len=history_len,
        candidate_seq_len=num_candidates,
        hash_config=HashConfig(),
        model=TransformerConfig(
            emb_size=emb_size,
            widening_factor=4,
            key_size=64,
            num_q_heads=4,
            num_kv_heads=4,
            num_layers=2,
            attn_output_multiplier=0.125,
        ),
    )

    runner = RecsysInferenceRunner(
        runner=ModelRunner(model=config, bs_per_device=0.125),
        name="benchmark_ranking",
    )

    print("\n  Initializing model...")
    t0 = time.perf_counter()
    runner.initialize()
    init_time = time.perf_counter() - t0
    print(f"  Initialization time: {init_time:.2f}s")

    batch, embeddings = create_example_batch(
        batch_size=batch_size,
        emb_size=emb_size,
        history_len=history_len,
        num_candidates=num_candidates,
        num_actions=num_actions,
    )

    # Warmup
    print(f"\n  Warming up ({num_warmup} iterations)...")
    for _ in range(num_warmup):
        output = runner.rank(batch, embeddings)
        jax.block_until_ready(output.scores)

    # Benchmark
    print(f"  Benchmarking ({num_iters} iterations)...")
    times = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        output = runner.rank(batch, embeddings)
        jax.block_until_ready(output.scores)
        times.append(time.perf_counter() - t0)

    mean_ms = 1000 * sum(times) / len(times)
    min_ms = 1000 * min(times)
    max_ms = 1000 * max(times)
    throughput = batch_size / (sum(times) / len(times))

    print(f"\n  Results:")
    print(f"    Mean latency:  {mean_ms:.2f} ms")
    print(f"    Min latency:   {min_ms:.2f} ms")
    print(f"    Max latency:   {max_ms:.2f} ms")
    print(f"    Throughput:    {throughput:.1f} samples/sec")

    return mean_ms


def benchmark_retrieval(
    emb_size: int = 128,
    history_len: int = 128,
    corpus_size: int = 10000,
    top_k: int = 100,
    batch_size: int = 4,
    num_warmup: int = 3,
    num_iters: int = 20,
):
    """Benchmark the retrieval model."""
    print(f"\n{'='*60}")
    print("RETRIEVAL MODEL BENCHMARK")
    print(f"{'='*60}")
    print(f"  emb_size={emb_size}, history={history_len}")
    print(f"  corpus_size={corpus_size}, top_k={top_k}, batch_size={batch_size}")

    config = PhoenixRetrievalModelConfig(
        emb_size=emb_size,
        history_seq_len=history_len,
        candidate_seq_len=8,
        hash_config=HashConfig(),
        model=TransformerConfig(
            emb_size=emb_size,
            widening_factor=4,
            key_size=64,
            num_q_heads=4,
            num_kv_heads=4,
            num_layers=2,
            attn_output_multiplier=0.125,
        ),
    )

    runner = RecsysRetrievalInferenceRunner(
        runner=RetrievalModelRunner(model=config, bs_per_device=0.125),
        name="benchmark_retrieval",
    )

    print("\n  Initializing model...")
    t0 = time.perf_counter()
    runner.initialize()
    init_time = time.perf_counter() - t0
    print(f"  Initialization time: {init_time:.2f}s")

    batch, embeddings = create_example_batch(
        batch_size=batch_size,
        emb_size=emb_size,
        history_len=history_len,
        num_candidates=8,
        num_actions=19,
    )

    corpus_embeddings, corpus_ids = create_example_corpus(corpus_size, emb_size)
    runner.set_corpus(corpus_embeddings, corpus_ids)

    # Warmup
    print(f"\n  Warming up ({num_warmup} iterations)...")
    for _ in range(num_warmup):
        output = runner.retrieve(batch, embeddings, top_k=top_k)
        jax.block_until_ready(output.top_k_scores)

    # Benchmark
    print(f"  Benchmarking ({num_iters} iterations)...")
    times = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        output = runner.retrieve(batch, embeddings, top_k=top_k)
        jax.block_until_ready(output.top_k_scores)
        times.append(time.perf_counter() - t0)

    mean_ms = 1000 * sum(times) / len(times)
    min_ms = 1000 * min(times)
    max_ms = 1000 * max(times)
    throughput = batch_size / (sum(times) / len(times))

    print(f"\n  Results:")
    print(f"    Mean latency:  {mean_ms:.2f} ms")
    print(f"    Min latency:   {min_ms:.2f} ms")
    print(f"    Max latency:   {max_ms:.2f} ms")
    print(f"    Throughput:    {throughput:.1f} queries/sec")

    return mean_ms


if __name__ == "__main__":
    print("Phoenix Recommendation System Benchmarks")
    print(f"JAX devices: {jax.devices()}")

    benchmark_ranking()
    benchmark_retrieval()

    print(f"\n{'='*60}")
    print("All benchmarks complete!")
    print(f"{'='*60}")
