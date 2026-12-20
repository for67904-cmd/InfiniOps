import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream


@pytest.mark.parametrize("tokens", [1, 2, 3, 16, 17, 33, 257])
def test_routed_experts(tokens, device, implementation_index):
    """Exercise direct and packed dispatch, partial tiles and skewed routing."""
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


@pytest.mark.parametrize("tokens", [16, 17, 2048])
def test_gemma_routing_boundary(tokens, device, implementation_index):
    """Use distinguishable token and expert values across the direct cutoff."""
    experts, k, hidden = 128, 8, 32
    options = dict(device=device, dtype=torch.bfloat16)
    x = torch.zeros(tokens, hidden, **options)
    x[:, 0] = 1
    x[:, 1] = torch.arange(tokens, device=device) % 31 + 1
    gu = torch.zeros(experts, 2 * hidden, hidden, **options)
    gu[:, 0, 0] = 8
    gu[:, hidden, 1] = 1
    down = torch.zeros(experts, hidden, hidden, **options)
    down[:, 0, 0] = torch.arange(experts, device=device) + 1
    ids = (
        torch.arange(tokens * k, device=device, dtype=torch.int32).view(tokens, k)
        % experts
    )
    scores = (
        torch.arange(1, k + 1, device=device, dtype=torch.float32).repeat(tokens, 1)
        / 64
    )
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
    expected = torch.zeros_like(x)
    projected = (8 * x[:, 1:2].float() * (ids.float() + 1)).bfloat16()
    expected[:, 0] = (projected.float() * scores).sum(dim=1).bfloat16()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
