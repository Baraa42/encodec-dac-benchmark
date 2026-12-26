"""Run or analyze the development benchmark or opt into frozen A6."""

import argparse
import hashlib
import json
import math
import platform
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .analysis import KEY, bootstrap
from .codecs import (
    BITRATES,
    BITS_PER_TOKEN,
    CHECKPOINTS,
    HOP_SAMPLES,
    RATE,
    Alignment,
    Codec,
    codebooks,
    estimate_lag,
)
from .dataset import (
    TEST_DIGEST,
    TEST_SAMPLING,
    Sampling,
    load_dev,
    load_test,
    validate_test_manifest,
)
from .metrics import METRICS, evaluate_reconstruction

A6_PROTOCOL = {
    "dataset": "LibriSpeech",
    "shard_sha256": TEST_DIGEST,
    "expected_utterances": 120,
    "expected_reconstructions": 1200,
    "sample_rate": RATE,
    "checkpoints": CHECKPOINTS,
    "metrics": list(METRICS),
    "bootstrap": {
        "unit": "speaker",
        "paired": True,
        "replicates": 10000,
        "seed": 42,
        "confidence": 0.95,
        "interval": "pointwise percentile",
        "difference": "DAC minus EnCodec",
        "multiplicity_adjustment": False,
    },
    "codebook": {"kbps": 24, "stages": 32, "entries": 1024, "pooling": "frames"},
}


@dataclass(frozen=True)
class Config:
    sampling: Sampling = Sampling()
    alignment: Alignment = Alignment()
    bitrates: tuple[float, ...] = BITRATES
    device: str = "auto"
    split: str = "dev-clean"

    def __post_init__(self):
        if self.split not in ("dev-clean", "test-clean"):
            raise ValueError("Unknown LibriSpeech split")
        if self.split == "test-clean" and (
            self.sampling != TEST_SAMPLING
            or self.alignment != Alignment()
            or self.bitrates != BITRATES
        ):
            raise ValueError("A6 sampling, alignment and rates are frozen")
        if self.device not in ("auto", "cpu", "mps", "cuda"):
            raise ValueError("Invalid device")
        if not self.bitrates or tuple(sorted(set(self.bitrates))) != self.bitrates:
            raise ValueError("Rates must be unique and increasing")
        for rate in self.bitrates:
            codebooks(rate)

    @classmethod
    def read(cls, path: Path | None, device: str | None):
        data = json.loads(path.read_text()) if path else {}
        if (
            data.get("split") == "test-clean"
            and data.pop("protocol", None) != A6_PROTOCOL
        ):
            raise ValueError("Expected the frozen A6 protocol")
        if device:
            data["device"] = device
        return cls(
            sampling=Sampling(**data.pop("sampling", {})),
            alignment=Alignment(**data.pop("alignment", {})),
            bitrates=tuple(data.pop("bitrates", BITRATES)),
            **data,
        )


def _device(device):
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if device == "auto":
        return next(k for k, v in available.items() if v)
    if not available[device]:
        raise ValueError(f"Unavailable device: {device}")
    return device


def _metadata(config, device):
    root = Path(__file__).resolve().parent
    revision = None
    if shutil.which("git"):
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True
        )
        if git.returncode == 0:
            revision = git.stdout.strip()
    packages = [
        "torch",
        "torchaudio",
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "soundfile",
        "encodec",
        "descript-audio-codec",
        "pystoi",
        "pesq",
        "matplotlib",
    ]
    return {
        "config": asdict(config),
        "split": config.split,
        **({"protocol": A6_PROTOCOL} if config.split == "test-clean" else {}),
        "device": device,
        "checkpoints": CHECKPOINTS,
        "git": revision,
        "python": platform.python_version(),
        "versions": {p: version(p) for p in packages},
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.glob("*.py"))
        },
    }


def _atomic(path: Path, text: str):
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)


def _pin(path, data):
    text = json.dumps(data, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"Incompatible {path.name}. Choose a new output directory")
    else:
        _atomic(path, text)


def _read_observations(path: Path) -> pd.DataFrame:
    """Round-trip to_csv decimals without pandas' deprecated float_precision flag."""
    floating = ("duration", "Bitrate", "Payload_kbps", *METRICS)
    integers = ("speaker_id", "Codebooks", "Tokens", "Estimated_lag")
    return pd.read_csv(
        path,
        dtype={"id": str, "Codec": str},
        keep_default_na=False,
        converters={**dict.fromkeys(floating, float), **dict.fromkeys(integers, int)},
    )


def _validate_scores(scores):
    if (
        scores["MSE"] < 0
        or scores["MR-STFT"] < 0
        or not -1 <= scores["STOI"] <= 1
        or not 0 < scores["PESQ"] <= 5
    ):
        raise ValueError("Invalid test-clean reconstruction scores")


def _resume(path, manifest, rates):
    df = _read_observations(path)
    records = {r["id"]: r for r in manifest["records"]}
    required = set(
        KEY
        + [
            "speaker_id",
            "duration",
            "Codebooks",
            "Tokens",
            "Payload_kbps",
            "Estimated_lag",
            *METRICS,
        ]
    )
    if (
        set(df) != required
        or df.duplicated(KEY).any()
        or not np.isfinite(df.drop(columns=["id", "Codec"]).to_numpy()).all()
    ):
        raise ValueError("Invalid or duplicate checkpoint records")
    rows = df.to_dict("records")
    for row in rows:
        if manifest.get("split") == "test-clean":
            _validate_scores(row)
        item = records.get(row["id"])
        if (
            item is None
            or row["speaker_id"] != item["speaker_id"]
            or row["Codec"] not in CHECKPOINTS
            or row["Bitrate"] not in rates
        ):
            raise ValueError("Checkpoint inconsistent with manifest or rates")

        # Recover integer samples before ceiling to avoid an extra frame at a
        # hop boundary. Both A4 checkpoints emit one frame per 320 samples.
        duration = item["duration"]
        samples = round(duration * RATE)
        q = codebooks(row["Bitrate"])
        tokens = q * ((samples + HOP_SAMPLES - 1) // HOP_SAMPLES)
        payload = tokens * BITS_PER_TOKEN / duration / 1000
        # Allow one binary64 rounding step in legacy CSV values only. Always
        # derive accounting from the pinned manifest, never the parsed duration.
        if (
            abs(row["duration"] - duration) > math.ulp(duration)
            or row["Codebooks"] != q
            or row["Tokens"] != tokens
            or abs(row["Payload_kbps"] - payload) > math.ulp(payload)
        ):
            raise ValueError(
                "Checkpoint inconsistent with duration or token accounting"
            )
    return rows


def run(dataset: Path, output: Path, config: Config = Config(), *, manifest_only=False):
    """Resume matching runs only. Use one writer per output directory."""
    heldout = config.split == "test-clean"
    if heldout and not manifest_only and not (output / "manifest.json").is_file():
        raise ValueError("Generate the test-clean manifest with --manifest-only first")
    manifest, audio = (
        load_test(dataset) if heldout else load_dev(dataset, config.sampling)
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "observations.csv"
    meta = output / "run.json"
    selection = output / "manifest.json"
    if path.exists() and not (meta.exists() and selection.exists()):
        raise ValueError("Checkpoint lacks provenance")
    _pin(selection, manifest)
    if manifest_only:
        return selection
    device = _device(config.device)
    provenance = _metadata(config, device)
    if heldout:
        provenance["manifest_sha256"] = hashlib.sha256(
            selection.read_bytes()
        ).hexdigest()
    _pin(meta, provenance)
    torch.manual_seed(config.sampling.seed)
    rows = _resume(path, manifest, config.bitrates) if path.exists() else []
    done = {tuple(row[k] for k in KEY) for row in rows}
    models = {}
    for i, item in enumerate(manifest["records"], 1):
        uid = item["id"]
        x = audio[uid]
        for rate in config.bitrates:
            for name in CHECKPOINTS:
                if (uid, name, rate) in done:
                    continue
                if name not in models:
                    models[name] = Codec(name, device)
                result = models[name].reconstruct(x, rate)
                if heldout:
                    expected_frames = (len(x) + HOP_SAMPLES - 1) // HOP_SAMPLES
                    if (
                        result.bitrate != rate
                        or result.tokens.shape != (1, codebooks(rate), expected_frames)
                        or (
                            (result.tokens < 0) | (result.tokens >= 1 << BITS_PER_TOKEN)
                        ).any()
                    ):
                        raise ValueError(f"Invalid tokens for {uid} {name} {rate}")
                ref, y = config.alignment.apply(x, result.audio, name)
                with warnings.catch_warnings():
                    if heldout:
                        # Reject pystoi’s insufficient-speech sentinel.
                        warnings.simplefilter("error", RuntimeWarning)
                    metrics = evaluate_reconstruction(ref, y)
                if not np.isfinite(list(metrics.values())).all():
                    raise ValueError(
                        f"Nonfinite scores for {uid} {name} {rate}: {metrics}"
                    )
                if heldout:
                    _validate_scores(metrics)
                rows.append(
                    {
                        **item,
                        "Codec": name,
                        **result.accounting(len(x)),
                        "Estimated_lag": estimate_lag(x, result.audio),
                        **metrics,
                    }
                )
                _atomic(path, pd.DataFrame(rows).to_csv(index=False))
        print(f"{i}/{len(audio)} utterances | {len(rows)} observations", flush=True)
    if heldout:
        _complete_test_grid(path, config)
    return path


def _complete_test_grid(path: Path, config: Config) -> pd.DataFrame:
    """Check the saved selection, accounting and every expected key before reporting."""
    selection = path.with_name("manifest.json")
    manifest = json.loads(selection.read_text())
    validate_test_manifest(manifest)
    meta = json.loads(path.with_name("run.json").read_text())
    if (
        meta.get("manifest_sha256")
        != hashlib.sha256(selection.read_bytes()).hexdigest()
        or meta.get("split") != "test-clean"
        or meta.get("protocol") != A6_PROTOCOL
        or meta.get("checkpoints") != CHECKPOINTS
        or meta.get("config", {}).get("split") != config.split
        or meta.get("config", {}).get("alignment") != asdict(config.alignment)
        or meta.get("config", {}).get("sampling") != asdict(config.sampling)
        or meta.get("config", {}).get("bitrates") != list(config.bitrates)
    ):
        raise ValueError("Incompatible test-clean run or manifest")
    rows = _resume(path, manifest, config.bitrates)
    # _resume rejects duplicates and all out-of-grid keys, so count implies coverage.
    if len(rows) != A6_PROTOCOL["expected_reconstructions"]:
        raise ValueError("Incomplete test-clean grid: expected 1200 observations")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--analyze", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    config = Config.read(args.config, args.device)
    if args.dataset:
        run(args.dataset, args.output, config, manifest_only=args.manifest_only)
        return
    if args.manifest_only:
        parser.error("--manifest-only requires --dataset")
    from .plots import export_figures

    if config.split == "test-clean":
        df = _complete_test_grid(args.analyze, config)
    else:
        selection = args.analyze.with_name("manifest.json")
        if (
            selection.exists()
            and json.loads(selection.read_text()).get("split") != "dev-clean"
        ):
            parser.error("Manifest differs from the selected development split")
        df = _read_observations(args.analyze)
    counts = df.groupby("speaker_id").id.nunique()
    if (
        len(counts) != config.sampling.speakers
        or not counts.eq(config.sampling.utterances).all()
    ):
        parser.error("Observed speaker or utterance counts differ from configuration")
    curves, paired = bootstrap(df, config.bitrates, seed=config.sampling.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = _metadata(config, "analysis-only")
    provenance.update(
        {
            "input_sha256": hashlib.sha256(args.analyze.read_bytes()).hexdigest(),
            "replicates": 10000,
            "confidence": 0.95,
            "interval": "pointwise percentile, paired speakers, unadjusted",
        }
    )
    if config.split == "test-clean":
        provenance["manifest_sha256"] = hashlib.sha256(
            args.analyze.with_name("manifest.json").read_bytes()
        ).hexdigest()
    _pin(args.output / "analysis.json", provenance)
    for name, table in [("curves", curves), ("paired", paired)]:
        target = args.output / f"{name}.csv"
        if target.resolve() == args.analyze.resolve():
            parser.error("Output would overwrite input")
        _atomic(target, table.to_csv(index=False))
    export_figures(curves, paired, args.output, split=config.split)


if __name__ == "__main__":
    main()
