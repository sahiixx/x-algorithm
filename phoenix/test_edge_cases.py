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

"""Edge case tests for the Phoenix recommendation system."""

import unittest

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from grok import TransformerConfig, make_recsys_attn_mask
from recsys_model import (
    HashConfig,
    PhoenixModelConfig,
    RecsysBatch,
    RecsysEmbeddings,
)
from recsys_retrieval_model import PhoenixRetrievalModelConfig
from runners import (
    ModelRunner,
    RecsysInferenceRunner,
    RecsysRetrievalInferenceRunner,
    RetrievalModelRunner,
    create_example_batch,
    create_example_corpus,
)


def _small_transformer_config(emb_size=32):
    return TransformerConfig(
        emb_size=emb_size,
        widening_factor=2,
        key_size=16,
        num_q_heads=2,
        num_kv_heads=2,
        num_layers=1,
        attn_output_multiplier=0.125,
    )


def _small_ranking_config(emb_size=32, num_actions=19, history_len=4, candidate_len=2):
    return PhoenixModelConfig(
        emb_size=emb_size,
        num_actions=num_actions,
        history_seq_len=history_len,
        candidate_seq_len=candidate_len,
        hash_config=HashConfig(num_user_hashes=2, num_item_hashes=2, num_author_hashes=2),
        product_surface_vocab_size=4,
        model=_small_transformer_config(emb_size),
    )


class TestSingleCandidateRanking(unittest.TestCase):
    """Test ranking with just a single candidate."""

    def test_single_candidate(self):
        config = _small_ranking_config(candidate_len=1)

        def forward(batch, embeddings):
            return config.make()(batch, embeddings)

        fn = hk.without_apply_rng(hk.transform(forward))
        batch, embeddings = create_example_batch(
            batch_size=1, emb_size=32, history_len=4, num_candidates=1,
            num_actions=19, num_user_hashes=2, num_item_hashes=2,
            num_author_hashes=2, product_surface_vocab_size=4,
        )
        rng = jax.random.PRNGKey(0)
        params = fn.init(rng, batch, embeddings)
        out = fn.apply(params, batch, embeddings)

        self.assertEqual(out.logits.shape, (1, 1, 19))
        self.assertTrue(jnp.all(jnp.isfinite(out.logits)))


class TestMinimalHistory(unittest.TestCase):
    """Test with minimal history length."""

    def test_single_history_item(self):
        config = _small_ranking_config(history_len=1)

        def forward(batch, embeddings):
            return config.make()(batch, embeddings)

        fn = hk.without_apply_rng(hk.transform(forward))
        batch, embeddings = create_example_batch(
            batch_size=1, emb_size=32, history_len=1, num_candidates=2,
            num_actions=19, num_user_hashes=2, num_item_hashes=2,
            num_author_hashes=2, product_surface_vocab_size=4,
        )
        rng = jax.random.PRNGKey(0)
        params = fn.init(rng, batch, embeddings)
        out = fn.apply(params, batch, embeddings)

        self.assertEqual(out.logits.shape, (1, 2, 19))
        self.assertTrue(jnp.all(jnp.isfinite(out.logits)))


class TestZeroPaddedHistory(unittest.TestCase):
    """Test with fully zero-padded history (no valid history items)."""

    def test_all_padding(self):
        config = _small_ranking_config(history_len=4)

        def forward(batch, embeddings):
            return config.make()(batch, embeddings)

        fn = hk.without_apply_rng(hk.transform(forward))

        # Create batch with all-zero hashes (= padding)
        batch = RecsysBatch(
            user_hashes=np.zeros((1, 2), dtype=np.int32),
            history_post_hashes=np.zeros((1, 4, 2), dtype=np.int32),
            history_author_hashes=np.zeros((1, 4, 2), dtype=np.int32),
            history_actions=np.zeros((1, 4, 19), dtype=np.float32),
            history_product_surface=np.zeros((1, 4), dtype=np.int32),
            candidate_post_hashes=np.ones((1, 2, 2), dtype=np.int32),
            candidate_author_hashes=np.ones((1, 2, 2), dtype=np.int32),
            candidate_product_surface=np.zeros((1, 2), dtype=np.int32),
        )
        embeddings = RecsysEmbeddings(
            user_embeddings=np.zeros((1, 2, 32), dtype=np.float32),
            history_post_embeddings=np.zeros((1, 4, 2, 32), dtype=np.float32),
            candidate_post_embeddings=np.random.randn(1, 2, 2, 32).astype(np.float32),
            history_author_embeddings=np.zeros((1, 4, 2, 32), dtype=np.float32),
            candidate_author_embeddings=np.random.randn(1, 2, 2, 32).astype(np.float32),
        )

        rng = jax.random.PRNGKey(0)
        params = fn.init(rng, batch, embeddings)
        out = fn.apply(params, batch, embeddings)

        # Should still produce valid output even with all padding
        self.assertEqual(out.logits.shape, (1, 2, 19))
        self.assertTrue(jnp.all(jnp.isfinite(out.logits)))


class TestLargeBatch(unittest.TestCase):
    """Test with a larger batch size."""

    def test_batch_8(self):
        config = _small_ranking_config()

        def forward(batch, embeddings):
            return config.make()(batch, embeddings)

        fn = hk.without_apply_rng(hk.transform(forward))
        batch, embeddings = create_example_batch(
            batch_size=8, emb_size=32, history_len=4, num_candidates=2,
            num_actions=19, num_user_hashes=2, num_item_hashes=2,
            num_author_hashes=2, product_surface_vocab_size=4,
        )
        rng = jax.random.PRNGKey(0)
        params = fn.init(rng, batch, embeddings)
        out = fn.apply(params, batch, embeddings)

        self.assertEqual(out.logits.shape, (8, 2, 19))
        self.assertTrue(jnp.all(jnp.isfinite(out.logits)))


class TestAttnMaskEdgeCases(unittest.TestCase):
    """Edge cases for attention mask generation."""

    def test_offset_equals_seqlen(self):
        """When offset == seq_len, all positions are user+history (no candidates)."""
        mask = make_recsys_attn_mask(4, 4)
        expected = np.tril(np.ones((4, 4)))
        np.testing.assert_array_equal(np.array(mask[0, 0]), expected)

    def test_offset_zero(self):
        """When offset == 0, all positions are candidates."""
        mask = make_recsys_attn_mask(3, 0)
        # Should be identity (each position attends only to itself)
        expected = np.eye(3)
        np.testing.assert_array_equal(np.array(mask[0, 0]), expected)

    def test_large_sequence(self):
        """Test with a larger sequence length."""
        seq_len = 256
        offset = 128
        mask = make_recsys_attn_mask(seq_len, offset)
        self.assertEqual(mask.shape, (1, 1, 256, 256))
        # Candidate diagonal should be 1
        for i in range(offset, seq_len):
            self.assertEqual(float(mask[0, 0, i, i]), 1.0)
            # Cross-candidate should be 0
            for j in range(offset, seq_len):
                if i != j:
                    self.assertEqual(float(mask[0, 0, i, j]), 0.0)


class TestRetrievalEdgeCases(unittest.TestCase):
    """Edge cases for the retrieval model."""

    def test_small_corpus(self):
        """Retrieve from a corpus smaller than top_k."""
        config = PhoenixRetrievalModelConfig(
            emb_size=32,
            history_seq_len=4,
            candidate_seq_len=2,
            hash_config=HashConfig(num_user_hashes=2, num_item_hashes=2, num_author_hashes=2),
            product_surface_vocab_size=4,
            model=_small_transformer_config(32),
        )

        runner = RecsysRetrievalInferenceRunner(
            runner=RetrievalModelRunner(model=config, bs_per_device=0.125),
            name="test",
        )
        runner.initialize()

        batch, embeddings = create_example_batch(
            batch_size=1, emb_size=32, history_len=4, num_candidates=2,
            num_actions=19, num_user_hashes=2, num_item_hashes=2,
            num_author_hashes=2, product_surface_vocab_size=4,
        )

        # Corpus of size 3, but request top_k=3 (equal to corpus)
        corpus, ids = create_example_corpus(3, 32)
        runner.set_corpus(corpus, ids)
        output = runner.retrieve(batch, embeddings, top_k=3)

        self.assertEqual(output.top_k_indices.shape, (1, 3))
        self.assertEqual(output.top_k_scores.shape, (1, 3))


class TestRankingRunnerEdgeCases(unittest.TestCase):
    """Edge cases for the ranking inference runner."""

    def test_batch_size_1(self):
        """Test ranking with batch_size=1."""
        config = _small_ranking_config()
        runner = RecsysInferenceRunner(
            runner=ModelRunner(model=config, bs_per_device=0.125),
            name="test",
        )
        runner.initialize()

        batch, embeddings = create_example_batch(
            batch_size=1, emb_size=32, history_len=4, num_candidates=2,
            num_actions=19, num_user_hashes=2, num_item_hashes=2,
            num_author_hashes=2, product_surface_vocab_size=4,
        )
        output = runner.rank(batch, embeddings)

        self.assertEqual(output.scores.shape, (1, 2, 19))
        self.assertTrue(jnp.all(output.scores >= 0))
        self.assertTrue(jnp.all(output.scores <= 1))
        # Ranked indices should be a valid permutation
        self.assertEqual(output.ranked_indices.shape, (1, 2))


if __name__ == "__main__":
    unittest.main()
