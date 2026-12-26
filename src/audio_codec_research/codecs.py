"""Single-utterance 24 kHz adapters and fixed alignment for A4 checkpoints."""

from dataclasses import dataclass

import torch
from scipy.signal import correlate, correlation_lags
from torch import Tensor

from .metrics import mono

RATE = 24000
HOP_SAMPLES = 320
BITS_PER_TOKEN = 10
BITRATES = (1.5, 3.0, 6.0, 12.0, 24.0)
CHECKPOINTS = {
    "EnCodec": "encodec_24khz-d7cc33bc.th",
    "DAC": "weights_24khz_8kbps_0.0.4.pth",
}


@dataclass(frozen=True)
class Alignment:
    """Start samples for reference and each decoder. Keep fixed across examples."""

    reference: int = 8
    encodec: int = 8
    dac: int = 0

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in vars(self).values()):
            raise ValueError("Offsets must be nonnegative integers")

    def apply(
        self, original: Tensor, decoded: Tensor, codec: str
    ) -> tuple[Tensor, Tensor]:
        x, y = mono(original), mono(decoded)
        start = {"EnCodec": self.encodec, "DAC": self.dac}[codec]
        length = x.numel() - self.reference
        if length <= 0 or y.numel() < start + length:
            raise ValueError("Insufficient audio for fixed alignment")
        return x[self.reference :], y[start : start + length]


def estimate_lag(original: Tensor, decoded: Tensor) -> int:
    """Peak full FFT correlation lag in samples. Positive means decoder delay."""
    x, y = (mono(t).detach().cpu().numpy() for t in (original, decoded))
    corr = correlate(y, x, mode="full", method="fft")
    return int(correlation_lags(len(y), len(x))[corr.argmax()])


def codebooks(bitrate: float) -> int:
    if bitrate not in BITRATES:
        raise ValueError(f"Unsupported nominal rate {bitrate}")
    return int(bitrate * 1000 / ((RATE // HOP_SAMPLES) * BITS_PER_TOKEN))


@dataclass(frozen=True)
class Reconstruction:
    """Raw mono decoder output and discrete (1, Q, frames) indices."""

    audio: Tensor
    tokens: Tensor
    bitrate: float

    def accounting(self, samples: int) -> dict:
        """Use original duration, including any final partial hop in token count."""
        q = codebooks(self.bitrate)
        count = self.tokens.numel()
        if (
            self.tokens.shape[:2] != (1, q)
            or self.tokens.ndim != 3
            or not count
            or samples <= 0
            or self.tokens.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Invalid token layout or sample count")
        return {
            "Bitrate": self.bitrate,
            "Codebooks": q,
            "Tokens": count,
            "Payload_kbps": count * BITS_PER_TOKEN / (samples / RATE) / 1000,
        }


class Codec:
    """Load once per device and reuse serially. EnCodec mutates target bandwidth."""

    def __init__(self, name: str, device: str):
        self.name = name
        self.device = device
        if name == "EnCodec":
            from encodec import EncodecModel

            model = EncodecModel.encodec_model_24khz()
        elif name == "DAC":
            import dac

            model = dac.DAC.load(dac.utils.download(model_type="24khz", tag="0.0.4"))
        else:
            raise ValueError(f"Unknown codec {name}")
        self.model = model.to(device).eval()

    @torch.inference_mode()
    def reconstruct(self, audio: Tensor, bitrate: float) -> Reconstruction:
        q = codebooks(bitrate)
        x = mono(audio)[None, None, :].to(self.device, dtype=torch.float32)
        model = self.model
        if self.name == "EnCodec":
            model.set_target_bandwidth(bitrate)
            (frame,) = model.encode(x)
            tokens, _ = frame
            raw = model.decode([frame])
        else:
            padded = model.preprocess(x, RATE)
            _, tokens, _, _, _ = model.encode(padded, n_quantizers=q)
            latent, _, _ = model.quantizer.from_codes(tokens)
            raw = model.decode(latent)
        return Reconstruction(raw[0, 0].cpu(), tokens.cpu(), bitrate)
