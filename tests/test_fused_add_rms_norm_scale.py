import infini.ops
import pytest
import torch

from tests.utils import get_stream


def _norm(x, weight, epsilon):
    inverse = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + epsilon)
    values = x.float() if weight is None else x.float() * weight.float()
    return (values * inverse).to(x.dtype)


@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [
        (torch.float32, 3e-6, 3e-6),
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 0.016, 0.016),
    ],
)
@pytest.mark.parametrize(
    "shape,pad,weighted", [((1, 64), 0, False), ((2, 3, 135), 5, True)]
)
def test_fused_add_rms_norm_scale(
    dtype, rtol, atol, shape, pad, weighted, device, implementation_index
):
    d = shape[-1]
    storage = torch.randn((*shape[:-1], d + pad), device=device, dtype=dtype)
    x = storage[..., :d]
    residual_storage = torch.randn_like(storage)
    residual = residual_storage[..., :d]
    weight = torch.randn(d, device=device, dtype=dtype) if weighted else None
    before = storage.clone()
    padding = residual_storage[..., d:].clone()
    expected_residual = (x + residual) * 0.5
    expected = _norm(expected_residual, weight, 1e-6)
    infini.ops.fused_add_rms_norm_scale(
        x,
        residual,
        weight,
        1e-6,
        0.5,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(x, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(residual, expected_residual, rtol=rtol, atol=atol)
    torch.testing.assert_close(storage[..., d:], before[..., d:], rtol=0, atol=0)
    torch.testing.assert_close(residual_storage[..., d:], padding, rtol=0, atol=0)
