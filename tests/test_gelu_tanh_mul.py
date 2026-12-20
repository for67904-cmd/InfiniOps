import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [
        (torch.float64, 2e-12, 2e-12),
        (torch.float32, 3e-6, 3e-6),
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 0.016, 0.016),
    ],
)
@pytest.mark.parametrize(
    "shape,step",
    [((2, 3, 135), 1), ((5, 47), 2), ((2, 1, 1, 1, 2, 1, 1, 3, 17), 3), ((2, 0, 7), 1)],
)
def test_gelu_tanh_mul(dtype, rtol, atol, shape, step, device, implementation_index):
    width = shape[-1]
    x = torch.randn((*shape[:-1], width * step), dtype=dtype, device=device)[
        ..., ::step
    ]
    gate = x
    up = torch.randn((*shape[:-1], width * step), dtype=dtype, device=device)[
        ..., ::step
    ]
    storage = torch.full((*shape[:-1], width * step), -7, dtype=dtype, device=device)
    out = storage[..., ::step]
    reference_input = gate if dtype == torch.float64 else gate.float()
    expected = (
        torch.nn.functional.gelu(reference_input, approximate="tanh").to(dtype) * up
    )
    infini.ops.gelu_tanh_mul(
        x, up, out, stream=get_stream(device), implementation_index=implementation_index
    )
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)
    if step > 1:
        assert (storage.view(*shape, step)[..., 1:] == -7).all()
