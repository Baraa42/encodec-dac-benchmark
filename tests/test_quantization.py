import pytest
import torch
from torch.testing import assert_close

from audio_codec_research import (
    VectorQuantizer,
    codebook_metrics,
    pairwise_squared_distances,
    residual_vector_quantize,
    rvq_decode,
    vector_quantize,
)


@pytest.fixture
def example():
    z = torch.tensor([[2.8, 3.4], [0.9, 1.2], [4.7, 1.3]])
    books = torch.tensor(
        [
            [[1.0, 1.0], [3.0, 3.0], [1.0, 4.0], [5.0, 1.0]],
            [[0.0, 0.0], [-0.25, 0.5], [0.0, 0.25], [-0.25, 0.25]],
        ]
    )
    return z, books


def test_notebook_example(example):
    z, books = example
    q, idx = vector_quantize(z, books[0])
    assert_close(idx, torch.tensor([1, 0, 3]))
    assert_close(q, torch.tensor([[3.0, 3.0], [1.0, 1.0], [5.0, 1.0]]))
    assert_close((z - q).square().sum(-1), torch.tensor([0.2, 0.05, 0.18]))
    rq, ids = residual_vector_quantize(z, books)
    assert_close(ids, torch.tensor([[1, 1], [0, 2], [3, 3]]))
    assert_close(rq, torch.tensor([[2.75, 3.5], [1.0, 1.25], [4.75, 1.25]]))
    assert_close((z - rq).square().sum(-1), torch.tensor([0.0125, 0.0125, 0.005]))
    assert_close(rvq_decode(ids.int(), books), rq)


@pytest.mark.parametrize("batch", [(), (7,), (2, 3), (2, 1, 3, 4)])
def test_feature_last(batch):
    rng = torch.Generator().manual_seed(42)
    z = torch.randn(*batch, 5, generator=rng, dtype=torch.float64)
    books = torch.randn(3, 8, 5, generator=rng, dtype=z.dtype)
    original = z.clone()
    direct = (z.unsqueeze(-2) - books[0]).square().sum(-1)
    assert_close(pairwise_squared_distances(z, books[0]), direct)
    q, idx = vector_quantize(z, books[0])
    assert idx.shape == batch
    assert_close(idx, direct.argmin(-1))
    assert_close(q, books[0][idx])
    rq, ids = residual_vector_quantize(z, books)
    assert ids.shape == (*batch, 3)
    assert rq.shape == z.shape
    assert_close(ids[..., 0], idx)
    assert_close(rvq_decode(ids, books), rq, atol=0, rtol=0)
    assert_close(rvq_decode(ids[..., :1], books[:1]), q)
    assert_close(z, original)
    ste, learned_ids, cb, commit = VectorQuantizer(8, 5).double()(z)
    assert ste.shape == z.shape
    assert learned_ids.shape == batch
    assert cb.ndim == commit.ndim == 0


def test_tie_and_lookup_gradients():
    z = torch.zeros(2, 1, requires_grad=True)
    book = torch.tensor([[-1.0], [1.0]], requires_grad=True)
    q, idx = vector_quantize(z, book)
    assert_close(idx, torch.tensor([0, 0]))
    q.sum().backward()
    assert z.grad is None
    assert_close(book.grad, torch.tensor([[2.0], [0.0]]))


@pytest.fixture
def trainable(example):
    z, books = example
    model = VectorQuantizer(4, 2)
    with torch.no_grad():
        model.codebook.copy_(books[0])
    return z.requires_grad_(), model


def test_ste(trainable):
    z, model = trainable
    ste, idx, _, _ = model(z)
    assert_close(idx, torch.tensor([1, 0, 3]))
    assert_close(ste, model.codebook[idx])
    upstream = torch.arange(6.0).reshape_as(z) - 2
    ste.backward(upstream)
    assert_close(z.grad, upstream)
    assert model.codebook.grad is None


def test_codebook_loss(trainable):
    z, model = trainable
    _, idx, loss, _ = model(z)
    delta = model.codebook.detach()[idx] - z.detach()
    assert_close(loss, delta.square().mean())
    loss.backward()
    assert z.grad is None
    expected = torch.zeros_like(model.codebook)
    expected.index_add_(0, idx, 2 * delta / z.numel())
    assert_close(model.codebook.grad, expected)


def test_commitment_loss(trainable):
    z, model = trainable
    _, idx, _, loss = model(z)
    delta = z.detach() - model.codebook.detach()[idx]
    assert_close(loss, delta.square().mean())
    loss.backward()
    assert model.codebook.grad is None
    assert_close(z.grad, 2 * delta / z.numel())


@pytest.mark.parametrize(
    "ids, used, bits",
    [
        ([[2, 2], [2, 2]], 1, 0.0),
        ([[0, 1], [2, 3]], 4, 2.0),
        ([[0, 0], [1, 3]], 3, 1.5),
    ],
)
def test_usage(ids, used, bits):
    assert codebook_metrics(torch.tensor(ids), 4) == pytest.approx(
        {
            "used_codes": used,
            "utilization": used / 4,
            "entropy_bits": bits,
            "perplexity": 2**bits,
        }
    )


@pytest.mark.parametrize("shape", [(2,), (1, 4, 2), (0, 2), (4, 3), (1, 0)])
def test_invalid_book(shape):
    with pytest.raises(ValueError):
        vector_quantize(torch.ones(3, 2), torch.ones(shape))


@pytest.mark.parametrize("shape", [(4, 2), (0, 4, 2), (2, 0, 2), (2, 4, 0)])
def test_invalid_books(shape):
    with pytest.raises(ValueError):
        residual_vector_quantize(torch.ones(3, 2), torch.ones(shape))
    with pytest.raises(ValueError):
        rvq_decode(torch.tensor([0, 0]), torch.ones(shape))


@pytest.mark.parametrize(
    "ids", [torch.tensor(1), torch.tensor([0]), torch.zeros(3, 3, dtype=torch.long)]
)
def test_stage_count(ids, example):
    with pytest.raises(ValueError):
        rvq_decode(ids, example[1])


@pytest.mark.parametrize(
    "ids,error",
    [
        ([-1, 0], ValueError),
        ([0, 4], ValueError),
        ([0.0, 1.0], TypeError),
        ([True, False], TypeError),
    ],
)
def test_invalid_indices(ids, error, example):
    with pytest.raises(error):
        rvq_decode(torch.tensor(ids), example[1])
    with pytest.raises(error):
        codebook_metrics(torch.tensor(ids), 4)


def test_invalid_inputs(example):
    z, books = example
    with pytest.raises(ValueError):
        vector_quantize(torch.tensor(0.0), books[0])
    with pytest.raises(TypeError):
        vector_quantize(z.double(), books[0])
    with pytest.raises(TypeError):
        vector_quantize(z.long(), books[0].long())
    with pytest.raises(ValueError):
        VectorQuantizer(0, 2)
    with pytest.raises(ValueError):
        VectorQuantizer(4, 2)(z[:0])
    with pytest.raises(ValueError):
        codebook_metrics(torch.tensor([], dtype=torch.long), 4)
    with pytest.raises(ValueError):
        codebook_metrics(torch.tensor([0]), 0)
