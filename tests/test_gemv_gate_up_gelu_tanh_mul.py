import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [
        (torch.float32, 2e-5, 2e-5),
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 0.016, 0.016),
    ],
)
@pytest.mark.parametrize("n,k", [(17, 31), (65, 256)])
def test_gemv_gate_up_gelu_tanh_mul(
    dtype, rtol, atol, n, k, device, implementation_index
):
    x = torch.randn((1, 1, k), dtype=dtype, device=device)
    w = (torch.randn((n, k + 4), dtype=dtype, device=device) * k**-0.5)[:, :k]
    gate = (x.float() * w.float()).sum(dim=-1).to(dtype)
    w_up = torch.randn((n, k + 4), dtype=dtype, device=device)[:, :k]
    w_up.mul_(k**-0.5)
    up = (x.float() * w_up.float()).sum(dim=-1).to(dtype)
    expected = torch.nn.functional.gelu(gate.float(), approximate="tanh").to(dtype) * up
    y = torch.empty_like(expected)
    infini.ops.gemv_gate_up_gelu_tanh_mul(
        x,
        w,
        w_up,
        y,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(y, expected, rtol=rtol, atol=atol)
