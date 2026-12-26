import math

import pytest
import torch

from audio_codec_research import metrics as m


def test_analytical():
    x = torch.tensor([1.0, -1.0, 1.0, -1.0])
    y = x + torch.tensor([0.5, 0.5, -0.5, -0.5])
    assert m.mse(x, y) == 0.25
    assert m.snr(x, y) == pytest.approx(10 * math.log10(4))
    assert m.si_sdr(x, y) == pytest.approx(10 * math.log10(4))
    assert m.si_sdr(x, -2 * y + 5) == m.si_sdr(x, y)
    assert m.snr(x, x) == math.inf
    assert m.si_sdr(x, x) == math.inf
    assert m.si_sdr(x, y - x) == -math.inf
    assert torch.isnan(m.si_sdr(x, x * 0))
    assert torch.isnan(m.si_sdr(x * 0, y))
    assert torch.isnan(m.snr(x * 0, x * 0))


@pytest.mark.parametrize(
    "bad",
    [
        torch.ones(2, 3),
        torch.empty(0),
        torch.ones(4),
        torch.tensor([float("nan")]),
        torch.tensor([float("inf")]),
        torch.tensor([1]),
    ],
)
def test_invalid(bad):
    with pytest.raises(ValueError):
        m.mse(torch.ones(1), bad)


def test_spectrum():
    x = torch.randn(
        4800, generator=torch.Generator().manual_seed(7), dtype=torch.float64
    )
    assert m.mr_stft_distance(x, x) == 0
    assert m.mr_stft_distance(x, x * 0.5) == pytest.approx(0.5 + math.log(2))
    assert m.mr_stft_distance(x, x.roll(1)) > 0
    assert m.mr_stft_distance(x * 0, x * 0) == 0
    with pytest.raises(ValueError):
        m.mr_stft_distance(x[:1024], x[:1024])


def test_speech_preprocessing(monkeypatch):
    x = torch.linspace(-1, 1, 24000)

    def check(a, b):
        assert a.shape == b.shape == (16000,)
        assert (a == b).all()

    def intelligibility(a, b, sr, extended):
        check(a, b)
        assert sr == 16000 and not extended
        return 1.0

    def quality(sr, a, b, mode):
        check(a, b)
        assert sr == 16000 and mode == "wb"
        return 4.5

    monkeypatch.setattr(m, "stoi", intelligibility)
    monkeypatch.setattr(m, "pesq", quality)
    result = m.evaluate_reconstruction(x[None, None], x)
    assert tuple(result) == m.METRICS
    assert result["STOI"] == 1 and result["PESQ"] == 4.5
    assert result["MSE"] == result["MR-STFT"] == 0
    assert result["SNR"] == math.inf


def test_perfect_synthetic_speech_metrics():
    x = torch.randn(32000, generator=torch.Generator().manual_seed(42)) * 0.05
    scores = m.speech_metrics(x, x, 16000)
    assert scores["STOI"] == pytest.approx(1.0)
    assert 4.5 < scores["PESQ"] < 4.7


def test_spectral_resolutions_and_floor():
    # Very low energy makes both the log floor and the norm floor observable.
    x = (
        torch.randn(
            4096, dtype=torch.float64, generator=torch.Generator().manual_seed(1)
        )
        * 1e-11
    )
    y = x.roll(1) * 1000
    expected = 0.0
    for n, h, w in [(512, 120, 480), (1024, 240, 960), (2048, 480, 1920)]:
        a, b = torch.stft(
            torch.stack([x, y]),
            n,
            h,
            w,
            torch.hann_window(w, dtype=x.dtype),
            return_complex=True,
        ).abs()
        sc = (a - b).norm() / max(a.norm(), 1e-7)
        log = (a.clamp_min(1e-7).log() - b.clamp_min(1e-7).log()).abs().mean()
        expected += (sc + log) / 3
    torch.testing.assert_close(m.mr_stft_distance(x, y), expected)
