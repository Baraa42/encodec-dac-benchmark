"""Read one explicit LibriSpeech shard with development and test isolation."""

import hashlib
import io
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio

from .codecs import RATE

DEV_MANIFEST = Path("docs/a4_manifest.json")
DEV_DIGEST = "20e4ba875f8885d77a7f564560693a62a7ccd68bf6ef08159d07e8574028d034"
TEST_DIGEST = "7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0"


@dataclass(frozen=True)
class Sampling:
    speakers: int = 20
    utterances: int = 3
    seed: int = 42

    def __post_init__(self):
        if any(type(v) is not int for v in vars(self).values()) or not (
            self.speakers > 0 and self.utterances > 0 and 0 <= self.seed < 2**32
        ):
            raise ValueError("Expected positive sample counts and a uint32 seed")


TEST_SAMPLING = Sampling(40, 3, 42)


def validate_test_manifest(manifest: dict) -> None:
    """Validate held-out identity, counts and disjointness before either codec."""
    expected = {
        "split": "test-clean",
        "shard": "0000.parquet",
        "sha256": TEST_DIGEST,
        "sampling": asdict(TEST_SAMPLING),
        "source_rate": 16000,
        "rate": RATE,
    }
    records = manifest.get("records")
    if not isinstance(records, list) or manifest != {**expected, "records": records}:
        raise ValueError("Invalid test-clean manifest metadata")
    speakers = Counter()
    ids = set()
    for row in records:
        if (
            not isinstance(row, dict)
            or set(row) != {"id", "speaker_id", "duration"}
            or not isinstance(row["id"], str)
            or not row["id"].strip()
            or row["id"] in ids
            or type(row["speaker_id"]) is not int
            or type(row["duration"]) not in (int, float)
            or not math.isfinite(row["duration"])
            or row["duration"] <= 0
        ):
            raise ValueError("Invalid or duplicate test-clean record")
        ids.add(row["id"])
        speakers[row["speaker_id"]] += 1
    if len(speakers) != 40 or set(speakers.values()) != {3}:
        raise ValueError("Expected 40 speakers and three recordings per speaker")
    raw = DEV_MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DEV_DIGEST:
        raise ValueError("A4 development manifest changed")
    dev = json.loads(raw)["records"]
    if ids.intersection(r["id"] for r in dev):
        raise ValueError("Utterance overlap with A4")
    if speakers.keys() & {r["speaker_id"] for r in dev}:
        raise ValueError("Speaker overlap with A4")


def load_dev(
    path: Path, sampling: Sampling = Sampling()
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Development-only entry point retained for A4 and A5."""
    return _load(path, sampling, "dev-clean")


def load_test(path: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """Only the explicitly chosen, fingerprinted A6 shard can enter this path."""
    manifest, audio = _load(path, TEST_SAMPLING, "test-clean")
    validate_test_manifest(manifest)
    return manifest, audio


def _load(path: Path, sampling: Sampling, split: str):
    partition = "validation" if split == "dev-clean" else "test"
    path = Path(path).resolve()
    if path.is_dir():
        if path.parts[-2:] != ("clean", partition):
            raise ValueError(f"Expected clean/{partition} directory")
        shards = sorted(path.rglob("*.parquet"))
        if len(shards) != 1 or shards[0].parent != path:
            raise ValueError("Expected a single unmixed shard directory")
        path = shards[0].resolve()
    if path.parts[-3:-1] != ("clean", partition) or path.suffix != ".parquet":
        raise ValueError(f"Only clean/{partition}/*.parquet is accepted")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if split == "dev-clean" and digest == TEST_DIGEST:
            raise ValueError("Test-clean shard supplied as development data")
        if split == "test-clean" and (
            path.name != "0000.parquet" or digest != TEST_DIGEST
        ):
            raise ValueError("Wrong test-clean shard fingerprint or filename")
        f.seek(0)
        table = pq.ParquetFile(f).read(columns=["id", "speaker_id", "audio"])
    meta = table.select(["id", "speaker_id"]).to_pandas()
    if meta.isna().any().any() or meta.id.duplicated().any():
        raise ValueError("Missing metadata or duplicate utterance IDs")
    if split == "test-clean" and meta.speaker_id.nunique() != sampling.speakers:
        raise ValueError("Expected exactly 40 test-clean speakers")
    speakers = np.random.default_rng(sampling.seed).choice(
        np.sort(meta.speaker_id.unique()), size=sampling.speakers, replace=False
    )
    selected = (
        meta[meta.speaker_id.isin(speakers)]
        .groupby("speaker_id")
        .sample(n=sampling.utterances, random_state=sampling.seed)
    )
    records = []
    audio = {}
    for row in selected.itertuples():
        data = table["audio"][row.Index].as_py()["bytes"]
        samples, sr = sf.read(io.BytesIO(data), dtype="float32")
        if (
            sr != 16000
            or samples.ndim != 1
            or not samples.size
            or not np.isfinite(samples).all()
        ):
            raise ValueError(f"Expected mono 16 kHz {split} audio for {row.id}")
        uid = str(row.id)
        audio[uid] = torchaudio.functional.resample(torch.from_numpy(samples), sr, RATE)
        records.append(
            {
                "id": uid,
                "speaker_id": int(row.speaker_id),
                "duration": audio[uid].numel() / RATE,
            }
        )
    manifest = {
        "split": split,
        "shard": path.name,
        "sha256": digest,
        "sampling": asdict(sampling),
        "source_rate": 16000,
        "rate": RATE,
        "records": records,
    }
    return manifest, audio
