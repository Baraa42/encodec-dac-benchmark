"""A4 metrics for finite mono recordings shaped (T,) or with singleton leading axes.

Waveform and spectral scores use the input precision. Undefined ratios propagate
NaN or infinity. Speech library warnings and exceptions propagate to the caller.
"""

import torch
import torchaudio
from pesq import pesq
from pystoi import stoi
from torch import Tensor

METRICS = ("MSE", "SNR", "SI-SDR", "MR-STFT", "STOI", "PESQ")
LOWER_BETTER = {"MSE", "MR-STFT"}
RESOLUTIONS = ((512, 120, 480), (1024, 240, 960), (2048, 480, 1920))
EPS = 1e-7


def mono(x: Tensor) -> Tensor:
    if not x.ndim or not x.numel() or x.numel() != x.shape[-1]:
        raise ValueError("Expected a nonempty mono waveform")
    if x.dtype not in (torch.float32, torch.float64) or not torch.isfinite(x).all():
        raise ValueError("Expected finite float32 or float64 audio")
    return x.flatten()


def _pair(x, y):
    x, y = mono(x), mono(y)
    if x.shape != y.shape or x.device != y.device or x.dtype != y.dtype:
        raise ValueError("Waveforms must share length, device and dtype")
    return x, y


def mse(x: Tensor, x_hat: Tensor) -> Tensor:
    """Mean squared sample error, lower is better."""
    x, y = _pair(x, x_hat)
    return (x - y).square().mean()


def snr(x: Tensor, x_hat: Tensor) -> Tensor:
    """Signal to error energy ratio in dB, higher is better."""
    x, y = _pair(x, x_hat)
    return 10 * torch.log10(x.square().sum() / (x - y).square().sum())


def si_sdr(x: Tensor, x_hat: Tensor) -> Tensor:
    """Zero-mean scale-invariant SDR in dB, higher is better."""
    x, y = _pair(x, x_hat)
    x, y = x - x.mean(), y - y.mean()
    target = ((y * x).sum() / x.square().sum()) * x
    return 10 * torch.log10(target.square().sum() / (y - target).square().sum())


def mr_stft_distance(x: Tensor, x_hat: Tensor) -> Tensor:
    """Mean spectral convergence plus log magnitude L1. Lower is better."""
    x, y = _pair(x, x_hat)
    if x.numel() <= 1024:
        raise ValueError("Centered reflect padding requires more than 1024 samples")
    scores = []
    for fft, hop, win in RESOLUTIONS:
        window = torch.hann_window(win, device=x.device, dtype=x.dtype)
        a, b = (
            torch.stft(t, fft, hop, win, window, return_complex=True).abs()
            for t in (x, y)
        )
        convergence = torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(
            a
        ).clamp_min(EPS)
        log_error = (a.clamp_min(EPS).log() - b.clamp_min(EPS).log()).abs().mean()
        scores.append(convergence + log_error)
    return torch.stack(scores).mean()


def speech_metrics(x: Tensor, x_hat: Tensor, sr: int = 24000) -> dict[str, float]:
    """Standard STOI and wideband PESQ, higher is better. Intended for speech."""
    if type(sr) is not int or sr <= 0:
        raise ValueError("Expected a positive integer sample rate")

    def prepare(t):
        t = t.detach().cpu()
        if sr != 16000:
            t = torchaudio.functional.resample(t, sr, 16000)
        return t.numpy()

    a, b = map(prepare, _pair(x, x_hat))
    return {
        "STOI": float(stoi(a, b, 16000, extended=False)),
        "PESQ": float(pesq(16000, a, b, "wb")),
    }


def evaluate_reconstruction(
    x: Tensor, x_hat: Tensor, sr: int = 24000
) -> dict[str, float]:
    """Evaluate one aligned pair on CPU without gradients or level normalization."""
    a, b = x.detach().cpu(), x_hat.detach().cpu()
    return {
        "MSE": mse(a, b).item(),
        "SNR": snr(a, b).item(),
        "SI-SDR": si_sdr(a, b).item(),
        "MR-STFT": mr_stft_distance(a, b).item(),
        **speech_metrics(a, b, sr),
    }
