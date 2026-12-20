import math

import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize(
    "rows,width,pad",
    [(1, 2816, 0), (1, 2816, 3), (8, 256, 0), (3, 1025, 2), (13, 2816, 1)],
)
@pytest.mark.parametrize("epsilon", [1e-6, 1e-4])
def test_fused_router_expert_norm(
    device, implementation_index, rows, width, pad, epsilon
):
    """Check both BF16 rounding boundaries and strided output guards."""
    kw = {"device": device, "dtype": torch.bfloat16}
    x = torch.randn(rows, width + pad, **kw)[:, pad:]
    scale = torch.randn(width, **kw)
    weight = torch.randn(width, **kw)
    scale_factor = 1.0 / math.sqrt(width)

    if rows > 1:
        x[-1].zero_()

    stream = get_stream(device)
    buf = torch.full((2, rows, width + 2), 77.0, **kw)
    r, y = buf[:, :, 1:-1].unbind()
    infini.ops.fused_router_expert_norm(
        x,
        scale,
        weight,
        epsilon,
        scale_factor,
        r,
        y,
        stream=stream,
        implementation_index=implementation_index,
    )
    normalized = torch.empty((rows, width), **kw)
    expert = torch.empty_like(normalized)
    infini.ops.rms_norm(x, torch.ones_like(scale), epsilon, normalized, stream=stream)
    infini.ops.rms_norm(x, weight, epsilon, expert, stream=stream)
    expected = ((normalized * scale).float() * scale_factor).bfloat16()
    torch.testing.assert_close(r, expected, atol=0, rtol=0)
    torch.testing.assert_close(y, expert, atol=0, rtol=0)
    assert (buf[:, :, [0, -1]] == 77).all().item()
    # Check the reference convention independently of the backend's reduction.
    inv = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + epsilon)
    torch.testing.assert_close(
        y, (x.float() * weight.float() * inv).bfloat16(), rtol=0.01, atol=1e-4
    )
