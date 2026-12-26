"""Synthetic A6 fixtures only. No external audio or model weights."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from audio_codec_research import benchmark as b
from audio_codec_research import codebook_analysis as usage
from audio_codec_research import dataset as ds

A6 = Path("configs/a6.json")


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    path = tmp_path / "clean/test/0000.parquet"
    path.parent.mkdir(parents=True)
    buffer = io.BytesIO()
    sf.write(buffer, np.sin(np.arange(1600) * 0.07), 16000, format="FLAC")
    rows = [
        {"speaker_id": s, "id": f"{s}-1-{i}", "audio": {"bytes": buffer.getvalue()}}
        for s in range(10040, 10000, -1)
        for i in range(4)
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(ds, "TEST_DIGEST", digest)
    return path


def test_explicit_selection_and_frozen_config(tmp_path):
    assert b.Config.read(None, None).split == "dev-clean"
    assert b.Config.read(Path("configs/a4.json"), None) == b.Config()
    cfg = b.Config.read(A6, None)
    assert cfg.split == "test-clean" and cfg.sampling == ds.Sampling(40, 3, 42)
    assert cfg.alignment == b.Alignment() and cfg.bitrates == b.BITRATES
    data = json.loads(A6.read_text())
    data["protocol"]["bootstrap"]["seed"] = 43
    altered = tmp_path / "altered.json"
    altered.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="protocol"):
        b.Config.read(altered, None)
    with pytest.raises(ValueError, match="frozen"):
        b.Config(split="test-clean", sampling=ds.Sampling(40, 3, 43))


def test_deterministic_test_selection(synthetic):
    manifest, audio = ds.load_test(synthetic)
    assert manifest == ds.load_test(synthetic.parent)[0]
    assert list(audio) == [r["id"] for r in manifest["records"]]
    assert len(audio) == 120 and list(audio)[:3] == [
        "10001-1-1",
        "10001-1-3",
        "10001-1-0",
    ]
    assert all(x.shape == (2400,) for x in audio.values())
    assert manifest["split"] == "test-clean"
    assert manifest["sampling"] == {"speakers": 40, "utterances": 3, "seed": 42}


def test_isolation_and_ambiguity(synthetic, tmp_path):
    dev = tmp_path / "clean/validation/0000.parquet"
    dev.parent.mkdir()
    dev.write_bytes(synthetic.read_bytes())
    for loader, path in [
        (ds.load_dev, synthetic),
        (ds.load_dev, dev),
        (ds.load_test, dev),
        (ds.load_test, dev.parent.parent),
    ]:
        with pytest.raises(ValueError):
            loader(path)
    (synthetic.parent / "extra.parquet").touch()
    with pytest.raises(ValueError, match="unmixed"):
        ds.load_test(synthetic.parent)
    synthetic.write_bytes(b"wrong shard")
    with pytest.raises(ValueError, match="fingerprint"):
        ds.load_test(synthetic)


@pytest.mark.parametrize(
    "change",
    ["speaker", "utterance", "duplicate", "missing", "split", "duration", "seed"],
)
def test_manifest_rejections(synthetic, change):
    manifest, _ = ds.load_test(synthetic)
    dev = json.loads(ds.DEV_MANIFEST.read_text())["records"][0]
    rows = manifest["records"]
    match = None
    if change == "speaker":
        for row in rows[:3]:
            row["speaker_id"] = dev["speaker_id"]
        match = "Speaker overlap"
    elif change == "utterance":
        rows[0]["id"] = dev["id"]
        match = "Utterance overlap"
    elif change == "duplicate":
        rows[0] = rows[1]
    elif change == "missing":
        rows.pop()
    elif change == "split":
        manifest["split"] = "dev-clean"
    elif change == "duration":
        rows[0]["duration"] = np.nan
    else:
        manifest["sampling"]["seed"] = 43
    with pytest.raises(ValueError, match=match):
        ds.validate_test_manifest(manifest)


def test_both_experiments_require_same_selection(synthetic, tmp_path, monkeypatch):
    cfg = b.Config.read(A6, "cpu")
    output = tmp_path / "run"

    def forbidden(*args):
        pytest.fail("Unexpected model construction")

    monkeypatch.setattr(b, "Codec", forbidden)
    monkeypatch.setattr(usage, "Codec", forbidden)
    with pytest.raises(ValueError, match="manifest-only"):
        b.run(synthetic, output, cfg)
    selection = b.run(synthetic, output, cfg, manifest_only=True)
    doc = json.loads(selection.read_text())
    doc["records"].reverse()
    selection.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="manifest"):
        b.run(synthetic, output, cfg)
    with pytest.raises(ValueError, match="manifest"):
        usage.analyze(synthetic, "cpu", split=cfg.split, manifest_path=selection)
    with pytest.raises(ValueError):
        usage.analyze(synthetic, "cpu")


@pytest.fixture
def grid(synthetic, tmp_path):
    cfg = b.Config.read(A6, "cpu")
    manifest, _ = ds.load_test(synthetic)
    selection = tmp_path / "manifest.json"
    b._pin(selection, manifest)
    meta = b._metadata(cfg, "cpu")
    meta["manifest_sha256"] = hashlib.sha256(selection.read_bytes()).hexdigest()
    b._pin(tmp_path / "run.json", meta)
    rows = []
    for record in manifest["records"]:
        for rate in cfg.bitrates:
            q = b.codebooks(rate)
            for name in b.CHECKPOINTS:
                rows.append(
                    {
                        **record,
                        "Codec": name,
                        "Bitrate": rate,
                        "Codebooks": q,
                        "Tokens": q * 8,
                        "Payload_kbps": q * 8 * 10 / record["duration"] / 1000,
                        "Estimated_lag": 0,
                        **dict.fromkeys(b.METRICS, 0.5),
                    }
                )
    return cfg, tmp_path / "observations.csv", pd.DataFrame(rows)


def test_complete_grid_and_corruptions(grid):
    cfg, path, frame = grid
    frame.to_csv(path, index=False)
    assert len(b._complete_test_grid(path, cfg)) == 1200
    for broken in (
        frame.iloc[1:],
        frame.iloc[10:],
        pd.concat([frame[1:], frame[1:2]]),
        frame.assign(STOI=np.inf),
        frame.assign(MSE=-1),
        frame.assign(id="alien"),
    ):
        broken.to_csv(path, index=False)
        with pytest.raises(ValueError):
            b._complete_test_grid(path, cfg)
    frame.to_csv(path, index=False)
    selection = path.with_name("manifest.json")
    selection.write_text(selection.read_text() + " ")
    with pytest.raises(ValueError, match="manifest"):
        b._complete_test_grid(path, cfg)


def test_split_labels_and_exports(grid, synthetic, monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    import torch
    from matplotlib.figure import Figure

    cfg, path, frame = grid
    frame.to_csv(path, index=False)
    titles = []
    monkeypatch.setattr(
        Figure,
        "savefig",
        lambda self, *args, **kwargs: titles.append(self.get_suptitle()),
    )
    output = tmp_path / "analysis"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--config",
            str(A6),
            "--analyze",
            str(path),
            "--output",
            str(output),
        ],
    )
    b.main()
    assert len(pd.read_csv(output / "curves.csv")) == 60
    assert len(pd.read_csv(output / "paired.csv")) == 30
    assert json.loads((output / "analysis.json").read_text())["split"] == cfg.split
    assert len(titles) == 6 and all("test-clean" in t for t in titles)
    # Precomputed synthetic tokens only, with no model loading.
    fake = SimpleNamespace(
        reconstruct=lambda x, bitrate: SimpleNamespace(
            tokens=torch.zeros(1, 32, 8, dtype=torch.long)
        )
    )
    monkeypatch.setattr(usage, "Codec", lambda *args: fake)
    output = tmp_path / "usage"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "codebook_analysis",
            "--config",
            str(A6),
            "--dataset",
            str(synthetic),
            "--device",
            "cpu",
            "--manifest",
            str(path.with_name("manifest.json")),
            "--output",
            str(output),
        ],
    )
    usage.main()
    table = pd.read_csv(output / "codebook_usage.csv")
    assert len(table) == 64 and table.observed_tokens.eq(120 * 8).all()
    assert json.loads((output / "codebook.json").read_text())["split"] == "test-clean"
    assert "test-clean" in titles[-1] and "40 speakers, 120 utterances" in titles[-1]
    usage.export(table, tmp_path / "dev")
    assert "dev-clean" in titles[-1] and "20 speakers, 60 utterances" in titles[-1]


def test_insufficient_speaker_pool_is_not_resampled(synthetic, monkeypatch):
    table = pq.read_table(synthetic)
    pq.write_table(table.slice(4), synthetic)
    monkeypatch.setattr(
        ds, "TEST_DIGEST", hashlib.sha256(synthetic.read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError, match="exactly 40"):
        ds.load_test(synthetic)


def test_no_replacement_for_invalid_selected_recording(synthetic, monkeypatch):
    rows = pq.read_table(synthetic).to_pylist()
    buf = io.BytesIO()
    sf.write(buf, np.zeros(1600), 8000, format="FLAC")
    next(r for r in rows if r["id"] == "10001-1-1")["audio"]["bytes"] = buf.getvalue()
    pq.write_table(pa.Table.from_pylist(rows), synthetic)
    monkeypatch.setattr(
        ds, "TEST_DIGEST", hashlib.sha256(synthetic.read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError, match="10001-1-1"):
        ds.load_test(synthetic)
