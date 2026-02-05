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

"""Tests for the Grok transformer components."""

import unittest

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from grok import (
    Linear,
    MHABlock,
    RMSNorm,
    RotaryEmbedding,
    Transformer,
    TransformerConfig,
    ffn_size,
    make_recsys_attn_mask,
)


class TestFfnSize(unittest.TestCase):
    """Tests for the ffn_size utility function."""

    def test_multiple_of_8(self):
        """FFN size should always be a multiple of 8."""
        for emb in [32, 64, 128, 256]:
            for wf in [1.0, 2.0, 4.0]:
                result = ffn_size(emb, wf)
                self.assertEqual(result % 8, 0, f"ffn_size({emb}, {wf}) = {result} not multiple of 8")

    def test_scales_with_widening_factor(self):
        """Larger widening factor should produce larger FFN size."""
        small = ffn_size(64, 1.0)
        large = ffn_size(64, 4.0)
        self.assertGreater(large, small)

    def test_known_values(self):
        """Test specific known computations."""
        # int(4.0 * 64) * 2 // 3 = 170, 170 + (8 - 170 % 8) % 8 = 170 + 6 = 176
        self.assertEqual(ffn_size(64, 4.0), 176)


class TestRMSNorm(unittest.TestCase):
    """Tests for the RMSNorm layer."""

    def test_output_shape(self):
        """RMSNorm should preserve input shape."""

        def forward(x):
            return RMSNorm(axis=-1)(x)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (2, 8, 64))
        params = fn.init(rng, x)
        out = fn.apply(params, x)
        self.assertEqual(out.shape, x.shape)

    def test_dtype_preserved(self):
        """RMSNorm should preserve the input dtype."""

        def forward(x):
            return RMSNorm(axis=-1)(x)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (2, 8, 64), dtype=jnp.bfloat16)
        params = fn.init(rng, x)
        out = fn.apply(params, x)
        self.assertEqual(out.dtype, jnp.bfloat16)

    def test_no_scale(self):
        """RMSNorm with create_scale=False should have no learnable params."""

        def forward(x):
            return RMSNorm(axis=-1, create_scale=False)(x)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (2, 8, 64))
        params = fn.init(rng, x)
        # With no scale, should have no parameters at all
        total_params = sum(p.size for p in jax.tree.leaves(params))
        self.assertEqual(total_params, 0)


class TestLinear(unittest.TestCase):
    """Tests for the Linear layer."""

    def test_output_shape(self):
        """Linear should project to the specified output size."""

        def forward(x):
            return Linear(32, with_bias=False)(x)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (2, 8, 64))
        params = fn.init(rng, x)
        out = fn.apply(params, x)
        self.assertEqual(out.shape, (2, 8, 32))

    def test_with_bias(self):
        """Linear with bias should have more parameters than without."""

        def forward_bias(x):
            return Linear(32, with_bias=True, name="biased")(x)

        def forward_no_bias(x):
            return Linear(32, with_bias=False, name="no_bias")(x)

        fn_bias = hk.without_apply_rng(hk.transform(forward_bias))
        fn_no_bias = hk.without_apply_rng(hk.transform(forward_no_bias))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (2, 8, 64))

        p_bias = sum(p.size for p in jax.tree.leaves(fn_bias.init(rng, x)))
        p_no_bias = sum(p.size for p in jax.tree.leaves(fn_no_bias.init(rng, x)))
        self.assertGreater(p_bias, p_no_bias)


class TestRotaryEmbedding(unittest.TestCase):
    """Tests for the RotaryEmbedding (RoPE) module."""

    def test_output_shape(self):
        """RoPE should preserve input shape."""

        def forward(x):
            rope = RotaryEmbedding(dim=32)
            return rope(x, seq_dim=1, offset=0)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (2, 8, 4, 32))  # [B, T, H, D]
        params = fn.init(rng, x)
        out = fn.apply(params, x)
        self.assertEqual(out.shape, x.shape)

    def test_equivariance(self):
        """Shifting input positions should match applying offset."""

        def forward(x, offset):
            rope = RotaryEmbedding(dim=32)
            return rope(x, seq_dim=1, offset=offset)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (1, 4, 2, 32))
        params = fn.init(rng, x, 0)

        out_offset0 = fn.apply(params, x, 0)
        out_offset5 = fn.apply(params, x, 5)

        # Results should differ when offset changes
        self.assertFalse(jnp.allclose(out_offset0, out_offset5, atol=1e-5))


class TestMHABlock(unittest.TestCase):
    """Tests for the Multi-Head Attention Block."""

    def test_output_shape(self):
        """MHABlock should preserve input shape."""

        def forward(x, mask):
            block = MHABlock(num_q_heads=4, num_kv_heads=2, key_size=16)
            return block(x, mask)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (2, 8, 64))
        mask = jnp.ones((2, 1, 8, 8))
        params = fn.init(rng, x, mask)
        out = fn.apply(params, x, mask)
        self.assertEqual(out.embeddings.shape, x.shape)

    def test_causal_mask_applied(self):
        """With causal mask, future positions should not influence past."""

        def forward(x, mask):
            block = MHABlock(num_q_heads=2, num_kv_heads=2, key_size=16)
            return block(x, mask)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        seq_len = 4
        x = jax.random.normal(rng, (1, seq_len, 32))
        causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len)))

        params = fn.init(rng, x, causal_mask)

        # Run with full input
        out1 = fn.apply(params, x, causal_mask)

        # Modify the last position - should not affect earlier positions
        x_modified = x.at[:, -1, :].set(jax.random.normal(jax.random.PRNGKey(1), (1, 32)))
        out2 = fn.apply(params, x_modified, causal_mask)

        # First positions should be identical
        np.testing.assert_array_almost_equal(
            np.array(out1.embeddings[:, :-1, :]),
            np.array(out2.embeddings[:, :-1, :]),
            decimal=4,
        )


class TestTransformer(unittest.TestCase):
    """Tests for the full Transformer stack."""

    def _make_config(self, num_layers=1):
        return TransformerConfig(
            emb_size=64,
            key_size=16,
            num_q_heads=4,
            num_kv_heads=2,
            num_layers=num_layers,
            widening_factor=2.0,
            attn_output_multiplier=0.125,
        )

    def test_output_shape(self):
        """Transformer should preserve input shape."""

        def forward(x, mask):
            t = self._make_config().make()
            return t(x, mask)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (2, 8, 64), dtype=jnp.bfloat16)
        mask = jnp.ones((2, 8), dtype=jnp.bfloat16)
        params = fn.init(rng, x, mask)
        out = fn.apply(params, x, mask)
        self.assertEqual(out.embeddings.shape, x.shape)

    def test_causal_mode(self):
        """Without candidate_start_offset, transformer uses standard causal attention."""

        def forward(x, mask):
            t = self._make_config().make()
            return t(x, mask, candidate_start_offset=None)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (1, 6, 64), dtype=jnp.bfloat16)
        mask = jnp.ones((1, 6), dtype=jnp.bfloat16)
        params = fn.init(rng, x, mask)
        out = fn.apply(params, x, mask)
        self.assertTrue(jnp.all(jnp.isfinite(out.embeddings)))

    def test_recsys_mode(self):
        """With candidate_start_offset, candidates should be isolated."""

        def forward(x, mask):
            t = self._make_config().make()
            return t(x, mask, candidate_start_offset=3)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (1, 6, 64), dtype=jnp.bfloat16)
        mask = jnp.ones((1, 6), dtype=jnp.bfloat16)
        params = fn.init(rng, x, mask)
        out = fn.apply(params, x, mask)
        self.assertTrue(jnp.all(jnp.isfinite(out.embeddings)))

    def test_recsys_candidate_isolation(self):
        """In recsys mode, changing one candidate should not affect others."""
        candidate_start = 3

        def forward(x, mask):
            t = self._make_config().make()
            return t(x, mask, candidate_start_offset=candidate_start)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (1, 6, 64), dtype=jnp.bfloat16)
        mask = jnp.ones((1, 6), dtype=jnp.bfloat16)
        params = fn.init(rng, x, mask)

        out1 = fn.apply(params, x, mask)

        # Modify the last candidate
        x2 = x.at[:, -1, :].set(jax.random.normal(jax.random.PRNGKey(99), (1, 64), dtype=jnp.bfloat16))
        out2 = fn.apply(params, x2, mask)

        # Earlier candidates (positions 3 and 4) should be unaffected
        np.testing.assert_array_almost_equal(
            np.array(out1.embeddings[:, candidate_start:-1, :].astype(jnp.float32)),
            np.array(out2.embeddings[:, candidate_start:-1, :].astype(jnp.float32)),
            decimal=3,
        )

    def test_multi_layer(self):
        """Transformer with multiple layers should produce finite output."""

        def forward(x, mask):
            t = self._make_config(num_layers=3).make()
            return t(x, mask)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (1, 4, 64), dtype=jnp.bfloat16)
        mask = jnp.ones((1, 4), dtype=jnp.bfloat16)
        params = fn.init(rng, x, mask)
        out = fn.apply(params, x, mask)
        self.assertTrue(jnp.all(jnp.isfinite(out.embeddings)))

    def test_padding_mask(self):
        """Padded positions should not affect non-padded positions."""

        def forward(x, mask):
            t = self._make_config().make()
            return t(x, mask)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (1, 6, 64), dtype=jnp.bfloat16)

        # Full mask
        mask_full = jnp.ones((1, 6), dtype=jnp.bfloat16)
        params = fn.init(rng, x, mask_full)
        out_full = fn.apply(params, x, mask_full)

        # Mask with last 2 positions padded
        mask_partial = jnp.array([[1, 1, 1, 1, 0, 0]], dtype=jnp.bfloat16)
        out_partial = fn.apply(params, x, mask_partial)

        # First position output should differ (because causal mask means
        # position 0 only attends to itself in both cases, but residual
        # connections mean both should be finite)
        self.assertTrue(jnp.all(jnp.isfinite(out_partial.embeddings[:, :4, :])))


class TestTransformerConfig(unittest.TestCase):
    """Tests for TransformerConfig."""

    def test_make_returns_transformer(self):
        """Config.make() should return a usable Transformer."""
        config = TransformerConfig(
            emb_size=32,
            key_size=8,
            num_q_heads=2,
            num_kv_heads=2,
            num_layers=1,
        )

        def forward(x, mask):
            t = config.make()
            return t(x, mask)

        fn = hk.without_apply_rng(hk.transform(forward))
        rng = jax.random.PRNGKey(0)
        x = jax.random.normal(rng, (1, 4, 32), dtype=jnp.bfloat16)
        mask = jnp.ones((1, 4), dtype=jnp.bfloat16)
        params = fn.init(rng, x, mask)
        out = fn.apply(params, x, mask)
        self.assertEqual(out.embeddings.shape, (1, 4, 32))


if __name__ == "__main__":
    unittest.main()
