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
def test_gemv_gelu_tanh_mul(dtype, rtol, atol, n, k, device, implementation_index):
    x = torch.randn((1, 1, k), dtype=dtype, device=device)
    w = (torch.randn((n, k + 4), dtype=dtype, device=device) * k**-0.5)[:, :k]
    gate = (x.float() * w.float()).sum(dim=-1).to(dtype)
    up = torch.randn((1, 1, n), dtype=dtype, device=device)
    expected = torch.nn.functional.gelu(gate.float(), approximate="tanh").to(dtype) * up
    y = torch.empty_like(expected)
    infini.ops.gemv_gelu_tanh_mul(
        x,
        w,
        up,
        y,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(y, expected, rtol=rtol, atol=atol)
