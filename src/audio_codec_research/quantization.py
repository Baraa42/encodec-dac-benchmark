"""Feature-last VQ and RVQ. K codes, D features, Q stages, arbitrary batch axes."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _check_books(books: Tensor, rank: int) -> None:
    if books.ndim != rank or books.numel() == 0:
        shape = "(K, D)" if rank == 2 else "(Q, K, D)"
        raise ValueError(f"Expected nonempty codebook tensor of shape {shape}")
    if not books.is_floating_point():
        raise TypeError("Codebooks must be floating point")


def _check_indices(indices: Tensor, size: int) -> None:
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("Indices must be int32 or int64")
    if ((indices < 0) | (indices >= size)).any():
        raise ValueError(f"Indices must be in [0, {size})")


def pairwise_squared_distances(z: Tensor, codebook: Tensor) -> Tensor:
    """Return (..., K) squared distances for (..., D) latents and (K, D) codes.

    Inputs must share floating dtype and device. FP16 and BF16 inputs are
    promoted before squaring and matrix multiplication and return FP32
    distances, even under autocast. FP32 and FP64 retain their dtype.
    Code lookup still uses the original codebook dtype.

    The norm expansion avoids an (..., K, D) difference tensor. For large,
    nearby vectors, cancellation can produce negative values or false ties
    and change the nearest code even in FP32. Clamping cannot recover lost
    precision. Validate sensitive assignments by subtracting in FP64 before
    squaring, in codebook chunks if needed. Promotion cannot undo rounding
    already present in the inputs.
    """
    _check_books(codebook, 2)
    if z.ndim == 0 or z.shape[-1] != codebook.shape[-1]:
        raise ValueError("Expected z shaped (..., D) matching codebook features")
    if z.dtype != codebook.dtype:
        raise TypeError("Latents and codebook must share a dtype")
    if z.device != codebook.device:
        raise ValueError("Latents and codebook must share a device")
    # Autocast could otherwise downcast the matrix product independently.
    with torch.autocast(device_type=z.device.type, enabled=False):
        if z.dtype in (torch.float16, torch.bfloat16):
            z, codebook = z.float(), codebook.float()
        z_norm = z.square().sum(dim=-1, keepdim=True)
        c_norm = codebook.square().sum(dim=-1)
        return z_norm + c_norm - 2 * (z @ codebook.T)


def vector_quantize(z: Tensor, codebook: Tensor) -> tuple[Tensor, Tensor]:
    """Map (..., D) to nearest (K, D) entries and (...) indices, first tie wins.

    Lookup gradients reach selected codebook rows only. No codebook updates
    are performed here.
    """
    with torch.no_grad():
        indices = pairwise_squared_distances(z, codebook).argmin(dim=-1)
    return codebook[indices], indices


def residual_vector_quantize(z: Tensor, codebooks: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize (..., D) residuals with successive (Q, K, D) codebooks.

    Return the sum of selected vectors (..., D) and indices (..., Q).
    As in ordinary VQ, the discrete assignments have no gradient.
    """
    _check_books(codebooks, 3)
    residual = z
    z_q = torch.zeros_like(z)
    stages = []
    for book in codebooks:
        selected, indices = vector_quantize(residual, book)
        residual = residual - selected
        z_q = z_q + selected
        stages.append(indices)
    return z_q, torch.stack(stages, dim=-1)


def rvq_decode(indices: Tensor, codebooks: Tensor) -> Tensor:
    """Sum (Q, K, D) entries indexed by (..., Q) integers to recover (..., D).

    Supply one index in [0, K) per stage, on the codebooks' device.
    """
    _check_books(codebooks, 3)
    if indices.ndim == 0 or indices.shape[-1] != len(codebooks):
        raise ValueError("Expected one index per stage on the last axis")
    if indices.device != codebooks.device:
        raise ValueError("Indices and codebooks must share a device")
    _check_indices(indices, codebooks.shape[1])
    result = codebooks[0][indices[..., 0]]
    for i, book in enumerate(codebooks[1:], start=1):
        result = result + book[indices[..., i]]
    return result


class VectorQuantizer(nn.Module):
    """Trainable (codebook_size, dim) codebook with standard normal initialization."""

    def __init__(self, codebook_size: int, dim: int):
        super().__init__()
        if codebook_size <= 0 or dim <= 0:
            raise ValueError("Codebook size and feature dimension must be positive")
        self.codebook = nn.Parameter(torch.randn(codebook_size, dim))

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return STE output (..., D), indices (...), and two scalar mean losses.

        The forward value is the nearest code. Its backward pass is identity
        for z and blocked for the codebook. Codebook MSE trains selected rows
        only, commitment MSE trains z only. Apply beta to commitment externally.
        """
        if z.numel() == 0:
            raise ValueError("Mean losses require nonempty latents")
        z_q, indices = vector_quantize(z, self.codebook)
        codebook_loss = F.mse_loss(z_q, z.detach())
        commitment_loss = F.mse_loss(z, z_q.detach())
        # Cancel finite latents first so a large z cannot round away a small code.
        z_ste = z_q.detach() + (z - z.detach())
        return z_ste, indices, codebook_loss, commitment_loss


def codebook_metrics(indices: Tensor, codebook_size: int) -> dict[str, float | int]:
    """Summarize nonempty integer assignments to one codebook across all axes.

    For RVQ pass indices[..., stage] separately. Utilization is the fraction
    of codes used. Entropy is in bits and perplexity is 2**entropy_bits.
    Reporting runs on CPU without gradients.
    """
    if codebook_size <= 0 or indices.numel() == 0:
        raise ValueError("Expected positive codebook size and nonempty indices")
    flat = indices.flatten().cpu()
    _check_indices(flat, codebook_size)
    counts = torch.bincount(flat, minlength=codebook_size)
    probabilities = counts[counts > 0].double() / flat.numel()
    used = probabilities.numel()
    entropy = -(probabilities * probabilities.log2()).sum().item()
    return {
        "used_codes": used,
        "utilization": used / codebook_size,
        "entropy_bits": entropy,
        "perplexity": 2**entropy,
    }
