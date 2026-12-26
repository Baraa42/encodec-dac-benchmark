"""Audit the archived comparison with pandas and NumPy, without model inference."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path("results/publication")
REVISION = "83104b31352749355034e151b8f3d1801fe1e1c4"
METRICS = ["MSE", "SNR", "SI-SDR", "MR-STFT", "STOI", "PESQ"]
RATES = [1.5, 3, 6, 12, 24]
CODECS = ["EnCodec", "DAC"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_publication_integrity():
    paths = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, filename = line.split("  ", 1)
        assert filename not in paths
        paths.add(filename)
        assert digest(Path(filename)) == expected, filename
    assert {"docs/experimental_protocol.md", "configs/a6.json"} <= paths
    for stem in ("rates_ci", "differences", "codebook_usage"):
        for ext in ("pdf", "png"):
            assert f"docs/figures/final/{stem}.{ext}" in paths
    held = ROOT / "test-clean"
    for filename in ("run.json", "analysis.json", "codebook.json"):
        meta = json.loads((held / filename).read_text())
        assert meta["git"] == REVISION
        assert meta["manifest_sha256"] == digest(held / "manifest.json")
    dev = pd.read_csv(ROOT / "dev-clean/observations.csv")
    test = pd.read_csv(held / "observations.csv")
    for key in ("speaker_id", "id"):
        assert set(dev[key]).isdisjoint(test[key])


@pytest.mark.parametrize("split,n", [("dev-clean", 20), ("test-clean", 40)])
def test_publication_statistics(split, n):
    folder = ROOT / split
    analysis = json.loads((folder / "analysis.json").read_text())
    assert analysis["input_sha256"] == digest(folder / "observations.csv")
    df = pd.read_csv(folder / "observations.csv")
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["split"] == split
    items = df[["id", "speaker_id", "duration"]].drop_duplicates()
    assert items.to_dict("records") == manifest["records"]
    assert len(items) == items.id.nunique() == n * 3
    assert items.speaker_id.value_counts().eq(3).all()
    grid = pd.MultiIndex.from_product([items.id, CODECS, RATES])
    assert (
        df.set_index(["id", "Codec", "Bitrate"])
        .index.sort_values()
        .equals(grid.sort_values())
    )
    assert np.isfinite(df[METRICS].to_numpy()).all()

    # Independent calculation: reduce by speaker, then resample paired rows.
    means = df.groupby(["speaker_id", "Codec", "Bitrate"])[METRICS].mean()
    draws = np.random.default_rng(42).integers(n, size=(10000, n))
    curves = (
        pd.read_csv(folder / "curves.csv")
        .set_index(["Metric", "Codec", "Bitrate"])
        .sort_index()
    )
    paired = pd.read_csv(folder / "paired.csv").set_index(["Metric", "Bitrate"])
    assert len(curves) == 60 and len(paired) == 30
    for metric in METRICS:
        points, samples = [], []
        for codec in CODECS:
            values = means[metric].xs(codec, level="Codec").unstack()[RATES].to_numpy()
            points.append(values.mean(axis=0))
            samples.append(values[draws].mean(axis=1))
            expected = np.column_stack(
                [points[-1], np.quantile(samples[-1], [0.025, 0.975], axis=0).T]
            )
            np.testing.assert_array_equal(
                curves.loc[(metric, codec), :].loc[RATES].to_numpy(), expected
            )
        bounds = np.quantile(samples[1] - samples[0], [0.025, 0.975], axis=0)
        expected = np.column_stack([points[1] - points[0], bounds.T])
        actual = paired.loc[metric].loc[RATES]
        np.testing.assert_array_equal(
            actual[["Delta", "CI_lower", "CI_upper"]], expected
        )
        positive, negative = (
            ("EnCodec", "DAC") if metric in ("MSE", "MR-STFT") else ("DAC", "EnCodec")
        )
        favored = np.where(
            bounds[0] > 0, positive, np.where(bounds[1] < 0, negative, "Inconclusive")
        )
        np.testing.assert_array_equal(actual.Favored, favored)

    stages = pd.read_csv(folder / "codebook_usage.csv")
    expected_grid = pd.MultiIndex.from_product([CODECS, range(1, 33)])
    assert (
        stages.set_index(["Codec", "Stage"])
        .index.sort_values()
        .equals(expected_grid.sort_values())
    )
    frames = ((items.duration * 24000).round().astype(int) + 319) // 320
    assert stages.observed_tokens.eq(frames.sum()).all()
    assert stages.utilization.eq(stages.used_codes / 1024).all()
    summary = stages.groupby("Codec")[
        ["utilization", "entropy_bits", "perplexity"]
    ].agg(["mean", "min", "max"])
    summary.columns = ["_".join(col) for col in summary.columns]
    assert summary.to_csv().encode() == (folder / "codebook_summary.csv").read_bytes()


def test_heldout_diagnostics():
    folder = ROOT / "test-clean"
    df = pd.read_csv(folder / "observations.csv")
    frames = ((df.duration * 24000).round().astype(int) + 319) // 320
    assert df.Codebooks.eq(df.Bitrate * 1000 / 750).all()
    assert df.Tokens.eq(frames * df.Codebooks).all()
    assert df.Payload_kbps.eq(df.Tokens * 10 / df.duration / 1000).all()
    groups = df.groupby(["Codec", "Bitrate"])
    lags = groups.Estimated_lag.value_counts().unstack(fill_value=0)
    assert lags.to_csv().encode() == (folder / "lags.csv").read_bytes()
    payload = groups.agg(
        codebooks=("Codebooks", "first"),
        tokens=("Tokens", "sum"),
        mean_kbps=("Payload_kbps", "mean"),
        min_kbps=("Payload_kbps", "min"),
        max_kbps=("Payload_kbps", "max"),
    )
    payload["pooled_kbps"] = payload.tokens * 10 / groups.duration.sum() / 1000
    assert payload.to_csv().encode() == (folder / "payload.csv").read_bytes()
