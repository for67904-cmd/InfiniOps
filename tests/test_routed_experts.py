import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream


@pytest.mark.parametrize("tokens", [1, 2, 17, 33])
def test_routed_experts(tokens, device, implementation_index):
    """Exercise decode, partial tiles and skewed routing."""
    hidden, intermediate, experts, k = 64, 32, 8, 3
    options = dict(dtype=torch.bfloat16, device=device)
    x = torch.randn(tokens, hidden, **options)
    gu = torch.randn(experts, 2 * intermediate, hidden, **options) / 8
    down = torch.randn(experts, hidden, intermediate, **options) / 8
    ids = torch.tensor([[5, 0, 3]] * tokens, device=device, dtype=torch.int32)
    ids[1::2, 2] = 6
    scores = torch.rand(tokens, k, device=device, dtype=torch.float32)
    out = torch.empty_like(x)
    infini.ops.routed_experts(
        x,
        gu,
        down,
        scores,
        ids,
        "gelu_tanh",
        out,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    expected = torch.zeros_like(x, dtype=torch.float32)

    for expert in range(experts):
        gate, up = F.linear(x, gu[expert]).chunk(2, dim=-1)
        y = F.linear(F.gelu(gate, approximate="tanh") * up, down[expert])
        weight = (scores * (ids == expert)).sum(dim=-1, keepdim=True)
        expected += y.float() * weight

    torch.testing.assert_close(out, expected.bfloat16(), atol=0.02, rtol=0.02)
