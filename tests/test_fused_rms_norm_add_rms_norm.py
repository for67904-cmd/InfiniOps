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
    "shape,pad,alias", [((1, 64), 0, False), ((2, 3, 135), 5, True)]
)
def test_fused_rms_norm_add_rms_norm(
    dtype, rtol, atol, shape, pad, alias, device, implementation_index
):
    d = shape[-1]
    storage = torch.randn((*shape[:-1], d + pad), device=device, dtype=dtype)
    x = storage[..., :d]
    residual_storage = torch.randn_like(storage)
    residual = residual_storage[..., :d]
    weight = torch.randn(d, device=device, dtype=dtype)
    before = storage.clone()
    padding = residual_storage[..., d:].clone()
    other = torch.randn_like(weight)
    y = x if alias else torch.empty_like(x)
    expected_residual = (residual + _norm(x, weight, 1e-6)) * 0.5
    expected = _norm(expected_residual, other, 1e-5)
    infini.ops.fused_rms_norm_add_rms_norm(
        x,
        residual,
        weight,
        other,
        1e-6,
        1e-5,
        0.5,
        y,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(y, expected, rtol=rtol, atol=atol)
    if not alias:
        torch.testing.assert_close(storage, before, rtol=0, atol=0)
    torch.testing.assert_close(residual, expected_residual, rtol=rtol, atol=atol)
    torch.testing.assert_close(storage[..., d:], before[..., d:], rtol=0, atol=0)
    torch.testing.assert_close(residual_storage[..., d:], padding, rtol=0, atol=0)
