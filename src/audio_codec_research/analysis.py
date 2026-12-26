"""Exploratory pointwise speaker-bootstrap intervals, no multiplicity adjustment."""

import numpy as np
import pandas as pd

from .codecs import BITRATES, CHECKPOINTS
from .metrics import LOWER_BETTER, METRICS

KEY = ["id", "Codec", "Bitrate"]


def speaker_means(df: pd.DataFrame, bitrates=BITRATES) -> pd.DataFrame:
    """Require a complete codec × rate grid for every observed utterance."""
    cols = list(METRICS)
    if (
        df.empty
        or df[KEY + ["speaker_id"]].isna().any().any()
        or df.duplicated(KEY).any()
    ):
        raise ValueError("Empty, missing or duplicate observation keys")
    if not np.isfinite(df[cols].to_numpy()).all():
        raise ValueError("Cannot bootstrap nonfinite metrics")
    if (df.groupby("id").speaker_id.nunique() != 1).any():
        raise ValueError("Inconsistent speaker mapping")
    expected = pd.MultiIndex.from_product([df.id.unique(), CHECKPOINTS, bitrates])
    if not df.set_index(KEY).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Incomplete or unexpected codec and bitrate grid")
    return df.groupby(["speaker_id", "Codec", "Bitrate"])[cols].mean().reset_index()


def bootstrap(
    df: pd.DataFrame, bitrates=BITRATES, *, replicates: int = 10000, seed: int = 42
):
    """Return tidy speaker-balanced estimates and paired DAC minus EnCodec CIs."""
    means = speaker_means(df, bitrates)
    speakers = np.sort(means.speaker_id.unique())
    n = len(speakers)
    if n < 2 or replicates < 1:
        raise ValueError("Need multiple speakers and positive replicates")
    draws = np.random.default_rng(seed).integers(0, n, size=(replicates, n))
    curves = []
    paired = []
    for metric in METRICS:
        estimates = {}
        samples = {}
        for codec in CHECKPOINTS:
            values = (
                means[means.Codec == codec]
                .pivot(index="speaker_id", columns="Bitrate", values=metric)
                .reindex(index=speakers, columns=bitrates)
                .to_numpy()
            )
            estimates[codec] = values.mean(axis=0)
            samples[codec] = values[draws].mean(axis=1)
            lo, hi = np.percentile(samples[codec], [2.5, 97.5], axis=0)
            for i, rate in enumerate(bitrates):
                curves.append(
                    dict(
                        Metric=metric,
                        Codec=codec,
                        Bitrate=rate,
                        Mean=estimates[codec][i],
                        CI_lower=lo[i],
                        CI_upper=hi[i],
                    )
                )
        delta = estimates["DAC"] - estimates["EnCodec"]
        lo, hi = np.percentile(samples["DAC"] - samples["EnCodec"], [2.5, 97.5], axis=0)
        for i, rate in enumerate(bitrates):
            favored = "Inconclusive"
            if lo[i] > 0 or hi[i] < 0:
                favored = (
                    "DAC" if (lo[i] > 0) == (metric not in LOWER_BETTER) else "EnCodec"
                )
            paired.append(
                dict(
                    Metric=metric,
                    Bitrate=rate,
                    Delta=delta[i],
                    CI_lower=lo[i],
                    CI_upper=hi[i],
                    Favored=favored,
                )
            )
    return pd.DataFrame(curves), pd.DataFrame(paired)
