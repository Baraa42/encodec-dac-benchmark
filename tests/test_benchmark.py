import io
import json
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf
import torch

from audio_codec_research import benchmark as b
from audio_codec_research.codecs import (
    Alignment,
    Codec,
    Reconstruction,
    codebooks,
    estimate_lag,
)
from audio_codec_research.dataset import Sampling, load_dev


@pytest.fixture
def shard(tmp_path):
    path = tmp_path / "clean" / "validation" / "0000.parquet"
    path.parent.mkdir(parents=True)
    rows = []
    for speaker in [4, 1, 3, 2]:
        for i in range(4):
            buf = io.BytesIO()
            x = np.sin(np.arange(1600 + i) * 0.1)
            sf.write(buf, x, 16000, format="FLAC")
            rows.append(
                {
                    "speaker_id": speaker,
                    "id": f"{speaker}-{i}",
                    "audio": {"bytes": buf.getvalue()},
                }
            )
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_sampling(shard):
    sample = Sampling(2, 2)
    manifest, audio = load_dev(shard, sample)
    assert manifest == load_dev(shard.parent, sample)[0]
    assert list(audio) == ["1-1", "1-3", "4-1", "4-3"]
    assert [len(x) for x in audio.values()] == [2402, 2405] * 2
    assert manifest["sampling"] == {"speakers": 2, "utterances": 2, "seed": 42}
    assert manifest != load_dev(shard, Sampling(2, 2, 43))[0]


def test_split_guard(shard, tmp_path):
    for other in ("clean/train.100", "other/validation", "clean/test", "clean"):
        with pytest.raises(ValueError):
            load_dev(tmp_path / other / "0000.parquet")
    with pytest.raises(ValueError):
        load_dev(tmp_path)
    (shard.parent / "0001.parquet").touch()
    with pytest.raises(ValueError):
        load_dev(shard.parent)
    assert len(load_dev(shard, Sampling(1, 1))[1]) == 1


@pytest.mark.parametrize("n", [3200, 3201, 3519])
@pytest.mark.parametrize("name", ["DAC", "EnCodec"])
def test_fixed_alignment(n, name):
    x = torch.zeros(n)
    x[50] = 1
    padded = torch.nn.functional.pad(x, (0, -n % 320))
    raw = padded[8:] if name == "DAC" else padded
    lag = -8 if name == "DAC" else 0
    assert estimate_lag(x, raw) == lag
    a, y = Alignment().apply(x, raw, name)
    assert torch.equal(a, y) and torch.equal(a, x[8:])
    shifted = raw.roll(2)
    assert estimate_lag(x, shifted) == lag + 2
    assert not torch.equal(a, Alignment().apply(x, shifted, name)[1])
    with pytest.raises(ValueError):
        Alignment().apply(x, raw[: n + lag - 1], name)
    assert len(Alignment(reference=12).apply(x, raw, name)[0]) == n - 12


@pytest.mark.parametrize("rate,q", [(1.5, 2), (3, 4), (6, 8), (12, 16), (24, 32)])
def test_payload(rate, q):
    tokens = torch.zeros((1, q, 11), dtype=torch.long)
    stats = Reconstruction(torch.zeros(3520), tokens, rate).accounting(3201)
    assert stats["Tokens"] == 11 * q and stats["Codebooks"] == q
    assert stats["Payload_kbps"] == pytest.approx(11 * q * 10 * 24 / 3201)
    assert stats["Payload_kbps"] > rate
    with pytest.raises(ValueError):
        Reconstruction(torch.zeros(10), tokens[:, :1], rate).accounting(3201)


def test_resume(shard, tmp_path, monkeypatch):
    out = tmp_path / "run"
    cfg = b.Config(Sampling(2, 1), bitrates=(6,), device="cpu")
    calls = []

    class MockCodec:
        def __init__(self, name, device):
            self.name = name
            assert device == "cpu"

        def reconstruct(self, x, rate):
            calls.append(self.name)
            if len(calls) == 2:
                raise RuntimeError("interrupted")
            tokens = torch.zeros(
                1, codebooks(rate), (len(x) + 319) // 320, dtype=torch.long
            )
            return Reconstruction(x, tokens, rate)

    monkeypatch.setattr(b, "Codec", MockCodec)
    monkeypatch.setattr(
        b, "evaluate_reconstruction", lambda x, y: dict.fromkeys(b.METRICS, 1.0)
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        b.run(shard, out, cfg)
    assert len(pd.read_csv(out / "observations.csv")) == 1
    assert json.loads((out / "run.json").read_text())["device"] == "cpu"
    path = b.run(shard, out, cfg)
    assert calls == ["EnCodec", "DAC", "DAC", "EnCodec", "DAC"]
    df = pd.read_csv(path)
    assert len(df) == 4 and not df.duplicated(b.KEY).any()
    b.run(shard, out, cfg)
    assert len(calls) == 5
    with pytest.raises(ValueError, match="Incompatible"):
        b.run(shard, out, b.Config(Sampling(2, 1), bitrates=(3,), device="cpu"))
    pd.concat([df, df]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        b.run(shard, out, cfg)


@pytest.mark.skipif(
    os.getenv("A4_PRETRAINED") != "1", reason="Explicit opt-in for weights"
)
@pytest.mark.parametrize("name", ["EnCodec", "DAC"])
def test_real_codec(name):
    codec = Codec(name, "cpu")
    for n in (3200, 3201):
        x = torch.sin(torch.arange(n) * 0.06)
        result = codec.reconstruct(x, 6)
        assert result.accounting(n)["Codebooks"] == 8
        assert Alignment().apply(x, result.audio, name)[1].shape == (n - 8,)


@pytest.mark.parametrize(
    "kwargs",
    [{"bitrates": ()}, {"bitrates": (6, 6)}, {"bitrates": (2,)}, {"device": "tpu"}],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        b.Config(**kwargs)


def test_atomic_failure_preserves_previous_result(tmp_path, monkeypatch):
    path = tmp_path / "observations.csv"
    path.write_text("prior results")

    def fail(*args):
        raise OSError("failed replace")

    monkeypatch.setattr(type(path), "replace", fail)
    with pytest.raises(OSError):
        b._atomic(path, "new results")
    assert path.read_text() == "prior results"
    assert not list(tmp_path.glob("*.tmp"))


def test_manifest_only(shard, tmp_path):
    cfg = b.Config(Sampling(2, 1))
    output = tmp_path / "run"
    selection = b.run(shard, output, cfg, manifest_only=True)
    doc = json.loads(selection.read_text())
    assert doc["split"] == "dev-clean"
    assert len(doc["records"]) == 2
    assert str(tmp_path) not in selection.read_text()
    assert list(output.iterdir()) == [selection]


@pytest.fixture
def checkpoint(tmp_path):
    # A non-hop-aligned observation with 72,242 original samples.
    item = {"id": "174-84280-0014", "speaker_id": 174, "duration": 72242 / 24000}
    row = {
        **item,
        "Codec": "EnCodec",
        "Bitrate": 6.0,
        "Codebooks": 8,
        "Tokens": 1808,
        "Payload_kbps": 6.006478225962736,
        "Estimated_lag": 0,
        "MSE": 0.0008198715513572097,
        "SNR": 6.457943439483643,
        "SI-SDR": 5.488884449005127,
        "MR-STFT": 1.6075196266174316,
        "STOI": 0.9537160559539752,
        "PESQ": 2.138505697250366,
    }
    return tmp_path / "observations.csv", {"records": [item]}, row


def test_checkpoint_round_trip(checkpoint):
    path, manifest, row = checkpoint
    pd.DataFrame([row]).to_csv(path, index=False)
    assert b._read_observations(path).to_dict("records") == [row]
    assert b._resume(path, manifest, (6,)) == [row]


@pytest.mark.parametrize("field", ["duration", "Payload_kbps"])
def test_checkpoint_rounding_boundary(checkpoint, field):
    path, manifest, row = checkpoint
    row[field] = np.nextafter(row[field], np.inf)
    pd.DataFrame([row]).to_csv(path, index=False)
    assert b._resume(path, manifest, (6,)) == [row]
    row[field] = np.nextafter(row[field], np.inf)
    pd.DataFrame([row]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="accounting"):
        b._resume(path, manifest, (6,))


@pytest.mark.parametrize(
    "corruption",
    [
        {"id": "174-84280-0015"},
        {"speaker_id": 175},
        {"Codec": "encodec"},
        {"Bitrate": 6.000000000000001},
        {"Codebooks": 4},
        {"Tokens": 1807},
        {"duration": 3.01},
        {"Payload_kbps": 6.007},
        {"Payload_kbps": float("inf")},
    ],
)
def test_checkpoint_corruption(checkpoint, corruption):
    path, manifest, row = checkpoint
    pd.DataFrame([{**row, **corruption}]).to_csv(path, index=False)
    with pytest.raises(ValueError):
        b._resume(path, manifest, (6,))


def test_hop_boundary_and_extra_frame(checkpoint):
    path, manifest, row = checkpoint
    # ceil(duration * 75) would incorrectly infer 156 frames here.
    row["duration"] = manifest["records"][0]["duration"] = 49600 / 24000
    for frames in (155, 156):
        row["Tokens"] = frames * 8
        row["Payload_kbps"] = row["Tokens"] * 10 / row["duration"] / 1000
        pd.DataFrame([row]).to_csv(path, index=False)
        if frames == 155:
            assert b._resume(path, manifest, (6,)) == [row]
        else:
            with pytest.raises(ValueError, match="accounting"):
                b._resume(path, manifest, (6,))


def test_partial_then_complete_checkpoint(checkpoint, monkeypatch):
    path, manifest, row = checkpoint
    cfg = b.Config(Sampling(1, 1), bitrates=(6.0,), device="cpu")
    audio = {row["id"]: torch.linspace(-0.1, 0.1, 72242)}
    monkeypatch.setattr(b, "load_dev", lambda *_: (manifest, audio))
    b._pin(path.parent / "manifest.json", manifest)
    b._pin(path.parent / "run.json", b._metadata(cfg, "cpu"))
    pd.DataFrame([row]).to_csv(path, index=False)
    calls = []

    class MockDAC:
        def __init__(self, name, device):
            calls.append(name)

        def reconstruct(self, x, rate):
            return Reconstruction(x[8:], torch.zeros(1, 8, 226, dtype=torch.long), rate)

    monkeypatch.setattr(b, "Codec", MockDAC)
    monkeypatch.setattr(
        b, "evaluate_reconstruction", lambda *_: {k: row[k] for k in b.METRICS}
    )
    b.run(path.parent, path.parent, cfg)
    saved = path.read_bytes()
    rows = b._resume(path, manifest, cfg.bitrates)
    assert rows[0] == row and len(rows) == 2 and rows[1]["Codec"] == "DAC"
    b.run(path.parent, path.parent, cfg)
    assert calls == ["DAC"] and path.read_bytes() == saved
    meta_path = path.parent / "run.json"
    meta = json.loads(meta_path.read_text())
    meta["git"] = "older-revision"
    meta_path.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    with pytest.raises(ValueError, match="Incompatible run.json"):
        b.run(path.parent, path.parent, cfg)
    assert path.read_bytes() == saved
