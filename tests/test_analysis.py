import numpy as np
import pandas as pd
import pytest

from audio_codec_research.analysis import bootstrap, speaker_means
from audio_codec_research.metrics import METRICS


@pytest.fixture
def observations():
    rows = []
    for uid, speaker, value in [("a", 1, 0.0), ("b", 1, 2.0), ("c", 2, 7.0)]:
        for rate in (3, 6):
            for codec in ("DAC", "EnCodec"):
                score = value + rate + (speaker if codec == "DAC" else 0)
                rows.append(
                    dict(
                        id=uid,
                        speaker_id=speaker,
                        Codec=codec,
                        Bitrate=rate,
                        **dict.fromkeys(METRICS, score),
                    )
                )
    return pd.DataFrame(rows)


def test_paired(observations):
    curves, paired = bootstrap(observations, (3, 6))
    assert curves.query("Codec=='EnCodec' and Bitrate==3").Mean.eq(7).all()
    assert paired.Delta.eq(1.5).all()
    assert paired.CI_lower.eq(1).all() and paired.CI_upper.eq(2).all()
    assert paired[paired.Metric.isin(["MSE", "MR-STFT"])].Favored.eq("EnCodec").all()
    assert paired[paired.Metric == "SNR"].Favored.eq("DAC").all()
    for table, repeat in zip(
        (curves, paired), bootstrap(observations.iloc[::-1], (3, 6))
    ):
        pd.testing.assert_frame_equal(table, repeat)


def test_shared_seed(observations):
    curves, paired = bootstrap(observations, (3, 6), replicates=7, seed=11)
    draws = np.random.default_rng(11).integers(0, 2, (7, 2))
    expected = np.percentile((draws + 1).mean(axis=1), [2.5, 97.5])
    np.testing.assert_allclose(paired.CI_lower, expected[0])
    np.testing.assert_allclose(paired.CI_upper, expected[1])
    enc = curves[curves.Codec == "EnCodec"]
    np.testing.assert_allclose(enc.CI_lower - enc.Bitrate, 1 + 6 * (expected[0] - 1))


def test_invalid_grids(observations):
    for frame in (
        observations.iloc[1:],
        pd.concat([observations, observations[:1]]),
        observations.assign(MSE=np.inf),
        observations.assign(speaker_id=range(12)),
    ):
        with pytest.raises(ValueError):
            speaker_means(frame, (3, 6))


def test_zero_difference_is_inconclusive(observations):
    _, paired = bootstrap(observations.assign(PESQ=1.0), (3, 6))
    assert paired[paired.Metric == "PESQ"].Favored.eq("Inconclusive").all()
