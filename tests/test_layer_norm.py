"""Inference LayerNorm over the last dimension, including audio features."""

import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_layer_norm(dtype, with_bias, device, implementation_index):
    options = {"device": device, "dtype": dtype}
    x = torch.randn(2, 17, 512, **options)
    weight = torch.randn(512, **options)
    bias = torch.randn(512, **options) if with_bias else None
    out = torch.empty_like(x)
    infini.ops.layer_norm(
        x,
        weight,
        bias,
        1e-5,
        out,
        implementation_index=implementation_index,
        stream=get_stream(x.device),
    )
    reference = torch.nn.functional.layer_norm(
        x.float(), (512,), weight.float(), bias.float() if with_bias else None, 1e-5
    )
    torch.testing.assert_close(out, reference.to(dtype))
