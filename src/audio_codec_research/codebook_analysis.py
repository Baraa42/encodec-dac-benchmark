"""Descriptive RVQ usage on the A4 or explicitly selected A6 manifest."""

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import torch
from torch import Tensor

from .benchmark import Config, _atomic, _device, _metadata, _pin
from .codecs import BITS_PER_TOKEN, CHECKPOINTS, HOP_SAMPLES, Codec, codebooks
from .dataset import DEV_MANIFEST, Sampling, load_dev, load_test, validate_test_manifest
from .quantization import codebook_metrics

BITRATE = 24.0
STAGES = codebooks(BITRATE)
SIZE = 1 << BITS_PER_TOKEN
COLORS = {"EnCodec": "#2563EB", "DAC": "#DC6B2F"}


def stage_usage(codec: str, utterances: Iterable[Tensor]) -> pd.DataFrame:
    """Pool (1, 32, frames) integer tokens along time, reporting one-based stages."""
    chunks = []
    for tokens in utterances:
        if tokens.ndim != 3 or tokens.shape[:2] != (1, STAGES) or not tokens.numel():
            raise ValueError(f"Expected (1, {STAGES}, frames) with nonempty frames")
        if tokens.dtype not in (torch.int32, torch.int64):
            raise TypeError("Expected int32 or int64 tokens")
        chunks.append(tokens[0].cpu())
    if not chunks:
        raise ValueError("Expected at least one utterance")

    # codebook_metrics validates every index against the stage vocabulary.
    pooled = torch.cat(chunks, dim=1)
    return pd.DataFrame(
        [
            {
                "Codec": codec,
                "Stage": i,
                **codebook_metrics(indices, SIZE),
                "observed_tokens": indices.numel(),
            }
            for i, indices in enumerate(pooled, start=1)
        ]
    )


def summarize(usage: pd.DataFrame) -> pd.DataFrame:
    """Weight stages equally, including when averaging per-stage perplexity."""
    metrics = ["utilization", "entropy_bits", "perplexity"]
    stats = usage.groupby("Codec")[metrics].agg(["mean", "min", "max"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    return stats.reset_index()


def analyze(
    dataset: Path, device: str, *, split="dev-clean", manifest_path: Path | None = None
) -> pd.DataFrame:
    if split == "test-clean":
        if manifest_path is None:
            raise ValueError("A6 requires a frozen test-clean manifest")
        expected = json.loads(manifest_path.read_text())
        validate_test_manifest(expected)
        manifest, audio = load_test(dataset)
    elif split == "dev-clean" and manifest_path is None:
        expected = json.loads(DEV_MANIFEST.read_text())
        manifest, audio = load_dev(dataset, Sampling(**expected["sampling"]))
    else:
        raise ValueError("Invalid split or manifest selection")
    if manifest != expected:
        raise ValueError(f"{split} shard or sample differs from the frozen manifest")

    def extract(codec, x):
        tokens = codec.reconstruct(x, bitrate=BITRATE).tokens
        if split == "test-clean" and tokens.shape != (
            1,
            STAGES,
            (x.numel() + HOP_SAMPLES - 1) // HOP_SAMPLES,
        ):
            raise ValueError("Incomplete test-clean token grid")
        return tokens

    tables = []
    for name in CHECKPOINTS:
        codec = Codec(name, device)
        tokens = (extract(codec, x) for x in audio.values())
        tables.append(stage_usage(name, tokens))
    usage = pd.concat(tables, ignore_index=True)
    if split == "test-clean":
        frames = sum(
            (x.numel() + HOP_SAMPLES - 1) // HOP_SAMPLES for x in audio.values()
        )
        if len(usage) != 64 or not usage.observed_tokens.eq(frames).all():
            raise ValueError("Incomplete test-clean token grid")
    return usage


def export(usage: pd.DataFrame, output: Path, *, split="dev-clean") -> None:
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    usage.to_csv(output / "codebook_usage.csv", index=False)
    summarize(usage).to_csv(output / "codebook_summary.csv", index=False)
    panels = [
        ("utilization", "Codebook utilization (%)", 100, 100),
        ("entropy_bits", "Entropy (bits)", 1, BITS_PER_TOKEN),
        ("perplexity", "Perplexity", 1, SIZE),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
    for ax, (metric, title, scale, maximum) in zip(axes, panels, strict=True):
        for name, color in COLORS.items():
            data = usage[usage.Codec == name].sort_values("Stage")
            ax.plot(
                data.Stage,
                data[metric] * scale,
                "o-",
                ms=4,
                lw=2,
                color=color,
                label=name,
            )
        ax.axhline(maximum, ls="--", color="gray", alpha=0.6, label="Maximum")
        ax.set(title=title, xlabel="RVQ stage", xticks=[1, *range(4, STAGES + 1, 4)])
        ax.grid(alpha=0.25)
        ax.legend()
    speakers = 40 if split == "test-clean" else 20
    fig.suptitle(
        f"Codebook usage at 24 kbps · LibriSpeech {split} · "
        f"{speakers} speakers, {3 * speakers} utterances",
        fontsize=15,
    )
    for ext in ("pdf", "png"):
        fig.savefig(output / f"codebook_usage.{ext}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    args = parser.parse_args()
    config = Config.read(args.config, args.device)
    heldout = config.split == "test-clean"
    if heldout != (args.manifest is not None):
        parser.error("Pass --manifest only with the test-clean configuration")
    if heldout and args.output is None:
        parser.error("Specify a separate --output directory for test-clean")
    args.output = args.output or Path("results/a5-reproduction")
    if args.output.resolve() == Path("results/a5").resolve():
        parser.error("Choose a separate directory to preserve notebook outputs")
    device = _device(config.device) if heldout else args.device or "cpu"
    args.output.mkdir(parents=True, exist_ok=True)
    meta = args.output / "codebook.json"
    if meta.exists():
        if json.loads(meta.read_text()).get("split") != config.split:
            parser.error("Choose a separate output directory for each split")
    elif heldout and any(args.output.glob("codebook_*")):
        parser.error("Existing codebook outputs have no provenance")
    provenance = _metadata(config, device)
    selection = args.manifest or DEV_MANIFEST
    provenance["manifest_sha256"] = hashlib.sha256(selection.read_bytes()).hexdigest()
    if heldout and meta.exists():
        _pin(meta, provenance)
    usage = analyze(
        args.dataset, device, split=config.split, manifest_path=args.manifest
    )
    _atomic(meta, json.dumps(provenance, sort_keys=True, indent=2) + "\n")
    export(usage, args.output, split=config.split)


if __name__ == "__main__":
    main()
