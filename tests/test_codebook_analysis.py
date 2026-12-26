import json
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from audio_codec_research import codebook_analysis as a5


def test_pooling_and_stage_independence():
    first = torch.zeros(1, 32, 1, dtype=torch.int32)
    second = torch.zeros(1, 32, 3, dtype=torch.long)
    second[0, 0] = torch.tensor([0, 1, 1023])
    second[0, 1] = torch.tensor([1, 2, 3])
    usage = a5.stage_usage("DAC", [first, second])
    assert usage.Stage.tolist() == list(range(1, 33))
    assert usage.observed_tokens.eq(4).all()
    assert usage.used_codes.tolist() == [3, 4] + [1] * 30
    assert usage.utilization.tolist() == [3 / 1024, 4 / 1024] + [1 / 1024] * 30
    assert usage.entropy_bits.tolist() == [1.5, 2.0] + [0.0] * 30
    assert usage.perplexity.tolist() == pytest.approx([2**1.5, 4.0] + [1.0] * 30)
    pd.testing.assert_frame_equal(
        usage, a5.stage_usage("DAC", [second, first]), check_exact=True
    )


def test_aggregate_across_stages():
    tokens = torch.zeros(1, 32, 2, dtype=torch.long)
    enc = a5.stage_usage("EnCodec", [tokens])
    tokens[:, :16, 1] = 1
    dac = a5.stage_usage("DAC", [tokens])
    summary = a5.summarize(pd.concat([enc, dac])).set_index("Codec")
    assert summary.loc["DAC"].to_dict() == {
        "utilization_mean": 1.5 / 1024,
        "utilization_min": 1 / 1024,
        "utilization_max": 2 / 1024,
        "entropy_bits_mean": 0.5,
        "entropy_bits_min": 0.0,
        "entropy_bits_max": 1.0,
        "perplexity_mean": 1.5,
        "perplexity_min": 1.0,
        "perplexity_max": 2.0,
    }
    assert summary.loc["EnCodec", "perplexity_mean"] == 1.0


@pytest.mark.parametrize(
    "shape", [(32, 1), (1, 31, 3), (1, 33, 3), (2, 32, 1), (1, 32, 0), (1, 3, 32)]
)
def test_invalid_shape(shape):
    with pytest.raises(ValueError):
        a5.stage_usage("DAC", [torch.zeros(shape, dtype=torch.long)])


@pytest.mark.parametrize("index", [-1, 1024])
def test_invalid_index(index):
    tokens = torch.zeros(1, 32, 2, dtype=torch.long)
    tokens[0, -1, -1] = index
    with pytest.raises(ValueError, match="Indices"):
        a5.stage_usage("EnCodec", [tokens])


def test_invalid_sequence():
    with pytest.raises(ValueError):
        a5.stage_usage("DAC", [])
    with pytest.raises(TypeError):
        a5.stage_usage("DAC", [torch.zeros(1, 32, 1)])


def test_manifest_and_codec_selection(tmp_path, monkeypatch):
    expected = json.loads(a5.Path("docs/a4_manifest.json").read_text())
    actual = {**expected, "sha256": "wrong"}
    audio = {r["id"]: torch.zeros(1) for r in expected["records"]}

    def load(path, sampling):
        assert vars(sampling) == expected["sampling"]
        return actual, audio

    calls = []

    class MockCodec:
        def __init__(self, name, device):
            calls.append(name)
            self.name = name

        def reconstruct(self, x, bitrate):
            assert bitrate == 24.0
            tokens = torch.zeros(1, 32, 2, dtype=torch.long)
            if self.name == "DAC":
                tokens[:, :, 1] = 1
            return SimpleNamespace(tokens=tokens)

    monkeypatch.setattr(a5, "load_dev", load)
    monkeypatch.setattr(a5, "Codec", MockCodec)
    with pytest.raises(ValueError, match="manifest"):
        a5.analyze(tmp_path, "cpu")
    assert not calls
    actual.update(expected)
    usage = a5.analyze(tmp_path, "cpu")
    assert calls == ["EnCodec", "DAC"]
    assert len(usage) == 64 and usage.observed_tokens.eq(120).all()
    assert usage.groupby("Codec").used_codes.mean().to_dict() == {
        "EnCodec": 1,
        "DAC": 2,
    }
