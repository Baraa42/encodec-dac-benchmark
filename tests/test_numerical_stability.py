"""CPU regressions using exactly representable inputs and a direct FP64 oracle."""

import pytest
import torch
from torch.testing import assert_close

from audio_codec_research import (
    VectorQuantizer,
    pairwise_squared_distances,
    vector_quantize,
)


def _direct_distances(z, book, chunk_size=2):
    """Bound temporary differences to (..., chunk_size, D) for validation."""
    z = z.double().unsqueeze(-2)
    return torch.cat(
        [(z - chunk.double()).square().sum(-1) for chunk in book.split(chunk_size)],
        dim=-1,
    )


def test_large_offset_can_hide_nearest_code():
    z = torch.tensor([[4096.0]])
    book = torch.tensor([[4097.0], [4096.0]])
    reference = _direct_distances(z, book)
    assert reference.tolist() == [[1.0, 0.0]]
    # The unit term in 4097**2 rounds away in FP32, creating a false tie.
    expanded = pairwise_squared_distances(z, book)
    assert expanded.tolist() == [[0.0, 0.0]]
    assert expanded.argmin().item() != reference.argmin().item()
    assert_close(pairwise_squared_distances(z.double(), book.double()), reference)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("autocast", [False, True])
def test_distance_precision_and_lookup_dtype(dtype, autocast):
    # 256**2 overflows FP16. BF16 can represent 128 and 129 but loses
    # the unit difference in their squared norm expansion.
    z = torch.tensor([[[128.0], [129.0], [256.0]]], dtype=dtype)
    book = torch.tensor([[129.0], [128.0], [258.0], [256.0], [0.0]], dtype=dtype)
    reference = _direct_distances(z, book)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        distances = pairwise_squared_distances(z, book)
        q, indices = vector_quantize(z, book)
    assert_close(distances, reference.float(), atol=0, rtol=0)
    assert_close(indices, reference.argmin(-1))
    assert_close(q, z)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_promotion_precedes_squaring_and_retains_gradients(dtype):
    z = torch.tensor([512.0], dtype=dtype, requires_grad=True)
    book = torch.zeros(1, 1, dtype=dtype, requires_grad=True)
    distances = pairwise_squared_distances(z, book)
    assert_close(distances, torch.tensor([512.0**2]))
    distances.sum().backward()
    assert_close(z.grad, torch.tensor([1024.0], dtype=dtype))
    assert_close(book.grad, torch.tensor([[-1024.0]], dtype=dtype))


def test_ste_preserves_small_code_and_matches_original_backward():
    model = VectorQuantizer(1, 1)
    with torch.no_grad():
        model.codebook.fill_(1.0)
    z = torch.tensor([[2.0**26]], requires_grad=True)
    ste, indices, _, _ = model(z)
    selected = model.codebook[indices]
    original = z + (selected - z).detach()
    assert original.item() == 0.0
    assert_close(ste, selected, atol=0, rtol=0)
    upstream = torch.tensor([[-3.5]])
    for output in (original, ste):
        dz, dc = torch.autograd.grad(
            output, (z, model.codebook), upstream, allow_unused=True
        )
        assert_close(dz, upstream)
        assert dc is None
