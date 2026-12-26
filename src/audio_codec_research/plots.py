"""Six-panel comparison plots from analysis.bootstrap outputs."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .metrics import LOWER_BETTER, METRICS

COLORS = {"EnCodec": "#2166AC", "DAC": "#C44E16"}
LABELS = (
    "MSE (amplitude²)",
    "SNR (dB)",
    "SI-SDR (dB)",
    "MR-STFT (distance)",
    "STOI (score)",
    "PESQ (wideband score)",
)
NOTE = (
    "Exploratory pointwise 95% speaker-bootstrap intervals · No multiplicity adjustment"
)


def _panels(table, paired, bands, split):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    ticks = sorted(table.Bitrate.unique())
    for ax, metric, label in zip(axes.flat, METRICS, LABELS, strict=True):
        data = table[table.Metric == metric]
        if paired:
            ax.axhline(0, color="#707070", lw=1, ls="--")
        for name, color in ({"DAC − EnCodec": "#623D91"} if paired else COLORS).items():
            rows = (data if paired else data[data.Codec == name]).sort_values("Bitrate")
            ax.plot(
                rows.Bitrate,
                rows.Delta if paired else rows.Mean,
                color=color,
                marker="o",
                lw=2,
                label=name,
            )
            if bands:
                ax.fill_between(
                    rows.Bitrate, rows.CI_lower, rows.CI_upper, alpha=0.17, color=color
                )
        arrow = "↓" if metric in LOWER_BETTER else "↑"
        ax.set_title(f"{label} {arrow}")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.set_xlabel("Nominal bitrate (kbps)")
        ax.grid(alpha=0.2)
    if not paired:
        axes[0, 0].legend(frameon=False)
    title = (
        "DAC − EnCodec · Arrows indicate direction favoring DAC"
        if paired
        else ("EnCodec and DAC · Speaker-balanced rate–distortion")
    )
    fig.suptitle(f"LibriSpeech {split} · {title}", fontsize=16)
    if bands:
        fig.supxlabel(NOTE, fontsize=10)
    return fig


def rate_distortion(curves: pd.DataFrame, *, intervals=True, split="dev-clean"):
    return _panels(curves, False, intervals, split)


def differences(paired: pd.DataFrame, *, split="dev-clean"):
    return _panels(paired, True, True, split)


def export_figures(
    curves: pd.DataFrame, paired: pd.DataFrame, output: Path, *, split="dev-clean"
):
    output.mkdir(parents=True, exist_ok=True)
    for stem, fig in [
        ("rates", rate_distortion(curves, intervals=False, split=split)),
        ("rates_ci", rate_distortion(curves, split=split)),
        ("differences", differences(paired, split=split)),
    ]:
        for ext in ("pdf", "png"):
            fig.savefig(output / f"{stem}.{ext}", dpi=300)
        plt.close(fig)
