# LICENSE HEADER MANAGED BY add-license-header
#
# Copyright 2018 Kornia Team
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
#

import copy

import pytest
import torch

from kornia.feature import LoFTR
from kornia.feature.loftr.loftr import default_cfg
from kornia.feature.loftr.loftr_module.linear_attention import FullAttention

from testing.base import BaseTester, requires_torchscript


class TestFullAttentionPadding(BaseTester):
    def test_unmasked_matches_all_valid_7153(self, device, dtype):
        q, k, v = [torch.randn(2, n, 2, 4, device=device, dtype=dtype) for n in (3, 4, 4)]
        q_mask = torch.ones(2, 3, device=device, dtype=torch.bool)
        kv_mask = torch.ones(2, 4, device=device, dtype=torch.bool)
        self.assert_close(FullAttention()(q, k, v), FullAttention()(q, k, v, q_mask, kv_mask), atol=0, rtol=0)

    @pytest.mark.parametrize("batch,q_length,kv_length", [(0, 3, 4), (1, 0, 4), (1, 3, 0)])
    def test_empty_attention_7153(self, device, dtype, batch, q_length, kv_length):
        q = torch.ones(batch, q_length, 1, 2, device=device, dtype=dtype, requires_grad=True)
        k = torch.ones(batch, kv_length, 1, 2, device=device, dtype=dtype, requires_grad=True)
        v = torch.ones_like(k, requires_grad=True)
        q_mask = torch.ones(batch, q_length, device=device, dtype=torch.bool)
        kv_mask = torch.ones(batch, kv_length, device=device, dtype=torch.bool)
        actual = FullAttention()(q, k, v, q_mask, kv_mask)
        self.assert_close(actual, torch.zeros_like(q))
        for grad in torch.autograd.grad(actual.sum(), (q, k, v)):
            self.assert_close(grad, torch.zeros_like(grad))

    @pytest.mark.parametrize("training", [False, True])
    def test_dropout_preserves_masked_zeros_7153(self, device, dtype, training):
        q = torch.ones(1, 3, 1, 2, device=device, dtype=dtype, requires_grad=True)
        mask = torch.tensor([[True, False, True]], device=device)
        attention = FullAttention(use_dropout=True, attention_dropout=1.0).train(training)
        actual = attention(q, q, q, mask, mask)
        expected = torch.zeros_like(q) if training else mask[:, :, None, None].expand_as(q).to(dtype)
        self.assert_close(actual, expected)
        assert bool(torch.autograd.grad(actual.sum(), q)[0].isfinite().all())

    @pytest.mark.parametrize("mask_kind", ["queries", "keys", "both", "all_keys", "all_queries"])
    def test_uniform_attention_and_gradients_7153(self, device, dtype, mask_kind):
        q = torch.zeros(1, 3, 1, 2, device=device, dtype=dtype, requires_grad=True)
        k = torch.zeros_like(q, requires_grad=True)
        v = torch.tensor([[[[1.0, 2.0]], [[3.0, 6.0]], [[8.0, 10.0]]]], device=device, dtype=dtype)
        v.requires_grad_()
        q_mask = torch.tensor([[True, False, True]], device=device)
        kv_mask = torch.tensor([[True, True, False]], device=device)
        if mask_kind == "queries":
            kv_mask = None
        elif mask_kind == "keys":
            q_mask = None
        elif mask_kind == "all_keys":
            kv_mask = torch.zeros_like(kv_mask)
        elif mask_kind == "all_queries":
            q_mask = torch.zeros_like(q_mask)

        out = FullAttention()(q, k, v, q_mask, kv_mask)
        # Zero logits give a uniform distribution over the valid keys, independently of the implementation.
        average = [4.0, 6.0] if mask_kind == "queries" else [2.0, 4.0]
        expected = q.new_tensor(average).expand_as(q).clone()
        if q_mask is not None:
            expected[~q_mask] = 0
        if mask_kind == "all_keys":
            expected.zero_()
        self.assert_close(out, expected)
        gradients = torch.autograd.grad(out.sum(), (q, k, v))
        for grad in gradients:
            assert bool(grad.isfinite().all())
        # At q = k = 0 their derivatives vanish. Each valid value receives one contribution per valid query/key.
        self.assert_close(gradients[0], torch.zeros_like(q))
        self.assert_close(gradients[1], torch.zeros_like(k))
        value_gradient = torch.zeros_like(v)
        if mask_kind == "queries":
            value_gradient.fill_(2 / 3)
        elif mask_kind == "keys":
            value_gradient[:, :2] = 3 / 2
        elif mask_kind == "both":
            value_gradient[:, :2] = 1
        self.assert_close(gradients[2], value_gradient)

    def test_valid_token_subset_and_mixed_batch_7153(self, device, dtype):
        gen = torch.Generator().manual_seed(7)
        q, k, v = [torch.randn(2, n, 2, 4, generator=gen).to(device, dtype) for n in (4, 5, 5)]
        q_mask = torch.tensor([[True, False, True, False], [True, True, True, True]], device=device)
        kv_mask = torch.tensor([[True, False, True, True, False], [True, True, True, True, True]], device=device)
        actual = FullAttention()(q, k, v, q_mask, kv_mask)
        # Attention on the compact, valid token sets has no fully masked rows.
        for batch in range(2):
            qs, ks, vs = q[batch, q_mask[batch]], k[batch, kv_mask[batch]], v[batch, kv_mask[batch]]
            logits = qs.transpose(0, 1) @ ks.transpose(0, 1).transpose(-1, -2) / 2
            expected = (logits.softmax(-1) @ vs.transpose(0, 1)).transpose(0, 1)
            self.assert_close(actual[batch, q_mask[batch]], expected)
        self.assert_close(actual[0, ~q_mask[0]], torch.zeros_like(actual[0, ~q_mask[0]]))

    def test_gradcheck_7153(self, device):
        q, k, v = [torch.randn(1, n, 1, 2, device=device, dtype=torch.float64) for n in (3, 4, 4)]
        q_mask = torch.tensor([[True, False, True]], device=device)
        kv_mask = torch.tensor([[True, True, False, True]], device=device)
        self.gradcheck(lambda q, k, v: FullAttention()(q, k, v, q_mask, kv_mask), (q, k, v))

    @requires_torchscript
    def test_jit_7153(self, device, dtype):
        q = torch.ones(1, 3, 1, 2, device=device, dtype=dtype)
        mask = torch.tensor([[True, False, True]], device=device)
        actual = torch.jit.script(FullAttention())(q, q, q, mask, mask)
        self.assert_close(actual, mask[:, :, None, None].expand_as(q).to(dtype))

    def test_dynamo_7153(self, device, dtype, torch_optimizer):
        q = torch.ones(1, 3, 1, 2, device=device, dtype=dtype, requires_grad=True)
        mask = torch.tensor([[True, False, True]], device=device)
        actual = torch_optimizer(FullAttention(), fullgraph=True)(q, q, q, mask, mask)
        self.assert_close(actual, mask[:, :, None, None].expand_as(q).to(dtype))
        self.assert_close(torch.autograd.grad(actual.sum(), q)[0], mask[:, :, None, None].expand_as(q).to(dtype))

    @pytest.mark.parametrize("attention", ["full", "linear"])
    def test_public_matcher_partial_padding_7153(self, device, attention):
        torch.manual_seed(7)
        cfg = copy.deepcopy(default_cfg)
        cfg["coarse"]["attention"] = attention
        cfg["match_coarse"]["thr"] = 0.0
        cfg["match_coarse"]["border_rm"] = 0
        matcher = LoFTR(pretrained=None, config=cfg).to(device).eval()
        image = torch.rand(1, 1, 64, 64, device=device).expand(2, -1, -1, -1)
        mask = torch.ones(2, 64, 64, device=device, dtype=torch.bool)
        mask[0, :, 48:] = False
        features = []
        handle = matcher.loftr_coarse.register_forward_hook(lambda module, args, output: features.extend(output))
        try:
            with torch.no_grad():
                result = matcher({"image0": image, "image1": image, "mask0": mask, "mask1": mask})
        finally:
            handle.remove()
        assert features
        assert all(bool(feature.isfinite().all()) for feature in features)
        assert bool((result["batch_indexes"] == 0).any())
        assert bool((result["batch_indexes"] == 1).any())
