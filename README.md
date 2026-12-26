# EnCodec and DAC at matched bitrates

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25655345.svg)](https://doi.org/10.5281/zenodo.25655345)

**[Read the published report on Zenodo](https://doi.org/10.5281/zenodo.25655345)** ·
[PDF](docs/report/codec-study.pdf) ·
[LaTeX source](docs/report/codec-study.tex) ·
[Experimental protocol](docs/experimental_protocol.md) ·
[Archived results](results/publication/README.md) ·
[Reproduce the tables](#reproduce-the-tables-without-inference)

This [public repository](https://github.com/Baraa42/encodec-dac-benchmark)
is a reproducible snapshot of the study. Historical commit identifiers in
the paper, protocol and run metadata refer to the private development archive.
The original provenance is preserved so you can trace each result to its run.

## Abstract

How closely do two pretrained neural codecs reconstruct speech at the same
token budget? We compared EnCodec and Descript Audio Codec (DAC) on 120
held-out LibriSpeech recordings at five rates from 1.5 to 24 kbps.
At 3 kbps and above, all six objective measures favored DAC. At 1.5 kbps,
DAC had lower spectral error while EnCodec scored higher on both speech
measures. At 24 kbps, DAC used a larger fraction of available codes.
These results describe the two tested checkpoints on clean read English speech.

## Dataset and design

We froze the [evaluation settings](configs/a6.json) before running the
held-out comparison. Both codecs produce 75 frames per second with 1,024
possible indices per stage. Activating 2, 4, 8, 16 or 32 stages matches
their nominal payloads at 1.5, 3, 6, 12 or 24 kbps using ten bits per index.
We applied the same eight-sample alignment rule at every rate.

We developed the comparison on **dev-clean** (20 speakers, 60 utterances).
For **test-clean**, we sampled three utterances per speaker from all 40
speakers with seed 42. No test speaker or utterance appeared in the development
selection. Both pretrained 24 kHz codecs processed each of the 120 recordings
at five matched nominal rates. All 1,200 reconstructions and 7,200 metric
values are included. The fixed eight-sample crop applies even to the single
EnCodec observation with a diagnostic lag of +130 samples at 1.5 kbps.

## Held-out results

At 3, 6, 12 and 24 kbps, DAC had better speaker-balanced point estimates
on all six objective metrics. At 1.5 kbps, the pointwise intervals favored
EnCodec for STOI and PESQ and DAC for SI-SDR and MR-STFT. The MSE and SNR
intervals included zero. The table shows paired differences at 6 kbps.

| Split | SI-SDR difference in dB [95% CI] | Wideband PESQ difference [95% CI] |
|---|---:|---:|
| Development | +2.841 [2.607, 3.115] | +0.619 [0.544, 0.698] |
| Held-out | +2.914 [2.682, 3.171] | +0.680 [0.632, 0.728] |

Differences are DAC minus EnCodec. Each speaker has equal weight. The 10,000
paired bootstrap draws use seed 42 and are shared across rates and metrics
within each split. All intervals are descriptive, pointwise percentiles
without multiplicity adjustment. See [all means and intervals](results/publication/test-clean/curves.csv)
and [all paired comparisons](results/publication/test-clean/paired.csv).

![Held-out reconstruction metrics by nominal bitrate](docs/figures/final/rates_ci.png)

![Paired differences between DAC and EnCodec with pointwise 95% intervals](docs/figures/final/differences.png)

### Codebook use

At 24 kbps, the [held-out codebook analysis](results/publication/test-clean/codebook_summary.csv)
pooled 72,830 frames per stage, compared with 35,838 in development. Across
32 equally weighted stages, mean utilization was 99.69% for DAC and 73.52%
for EnCodec. Mean entropy was 9.866 and 8.569 bits respectively. Longer
utterances contribute more frames, and sample size affects rare-code coverage.

![Utilization, entropy and perplexity by quantization stage at 24 kbps](docs/figures/final/codebook_usage.png)

Vector figures for download — [rate–distortion](docs/figures/final/rates_ci.pdf),
[paired differences](docs/figures/final/differences.pdf) and
[codebook use](docs/figures/final/codebook_usage.pdf).

## Limitations

These findings describe the tested checkpoints on clean read speech.
The recordings were originally sampled at 16 kHz. Upsampling does not
restore absent high frequencies. Objective scores do not establish listener
preference. Code usage alone cannot establish collapse, architectural causes
or compression efficiency. Payload rates exclude serialization overhead.
Overlap with codec pretraining data is unknown.

## Article and citation

[Elbaraa Elalami](https://orcid.org/0009-0006-9161-5837) published the report
on 26 December 2026. Cite version 1.0.0 for the findings in this repository.
The [concept DOI](https://doi.org/10.5281/zenodo.25655344) covers all versions
of the report.

```bibtex
@techreport{elalami2026codec,
  author      = {Elalami, Elbaraa},
  title       = {{EnCodec} and {DAC} at Matched Bitrates: Reconstruction Quality and Codebook Use on {LibriSpeech}},
  institution = {Zenodo},
  year        = {2026},
  month       = dec,
  date        = {2026-12-26},
  version     = {1.0.0},
  doi         = {10.5281/zenodo.25655345},
  url         = {https://doi.org/10.5281/zenodo.25655345}
}
```

For software reuse, cite the repository and the commit you used separately.

See [CITATION.cff](CITATION.cff) and [sources and reuse](docs/attribution.md)
for attribution, audio licensing and third-party restrictions. The article
uses the archived vector figures. To build a separate copy with Tectonic,
run these commands from the repository root.

```sh
mkdir -p build/report
tectonic -o build/report docs/report/codec-study.tex
```

The [held-out run](results/publication/test-clean/run.json) identifies inference
commit `83104b31352749355034e151b8f3d1801fe1e1c4`. The [numerical archive](results/publication/README.md)
was committed in that development repository at `c7cf160`.

## Reproduce the tables without inference

Run from the repository root with Python 3.12 and uv. These commands read
only the archived numerical inputs and metadata. No dataset, pretrained
weights, inference or accelerator is needed. The independent audit checks
both splits, including stage summaries, lag counts and payload accounting.

```sh
uv sync --locked
shasum -a 256 -c results/publication/SHA256SUMS
uv run --locked pytest -q tests/test_publication.py
```

To regenerate the bootstrap tables and plots with the original analysis
CLI, use fresh output directories. Leave the tracked exports unchanged.

```sh
set -eu
OUT=$(mktemp -d)
echo "$OUT"
for split in dev-clean test-clean; do
  cfg=a4
  if [ "$split" = test-clean ]; then cfg=a6; fi
  uv run --locked python -m audio_codec_research.benchmark \
    --config "configs/$cfg.json" \
    --analyze "results/publication/$split/observations.csv" \
    --output "$OUT/$split"
  cmp "$OUT/$split/curves.csv" "results/publication/$split/curves.csv"
  cmp "$OUT/$split/paired.csv" "results/publication/$split/paired.csv"
done
```

The tables match byte for byte in the locked evaluation environment.
Regenerated figure metadata and analysis provenance can differ from the
originals. The [protocol](docs/experimental_protocol.md) separately documents
the original data acquisition and inference procedure.

## Reproduce the development benchmark

After `uv sync --locked`, set `DEV_SHARD` to the original local
`clean/validation/0000.parquet` file. The loader accepts a single explicit
validation shard or a `clean/validation` directory containing exactly one
shard. It trusts the split layout, reads embedded bytes only and never fetches
data. Keep local paths outside the tracked [configuration](configs/a4.json).

```sh
# Verify selection without loading codec weights.
uv run python -m audio_codec_research.benchmark --config configs/a4.json \
  --dataset "$DEV_SHARD" --output results/a4 --manifest-only
diff docs/a4_manifest.json results/a4/manifest.json

# Run or resume. Optionally pass --device cpu, mps or cuda.
uv run python -m audio_codec_research.benchmark --config configs/a4.json \
  --dataset "$DEV_SHARD" --output results/a4

# Reproduce tables and figures directly from the original notebook CSV.
# Substitute results/a4/observations.csv to analyze a fresh run.
uv run python -m audio_codec_research.benchmark --config configs/a4.json \
  --analyze results/dev_codec_benchmark.csv --output results/a4-analysis
```

The reference [manifest](docs/a4_manifest.json) records the shard SHA-256,
sampling settings, ordered IDs, speakers and original durations. NumPy selects
20 speakers without replacement from sorted IDs. Pandas samples three rows
per speaker in shard order. Both random generators start at 42. The source
was **16 kHz mono**. Resampling to 24 kHz with torchaudio does not restore
missing high frequencies. These results do not establish full-band performance
or generalization to held-out data.

The first inference run can download model weights. Auto device selection
prefers CUDA, then MPS, then CPU. Each adapter loads once per run and decodes
discrete indices under inference mode. Results may vary across backends.
Use one writer per output directory. The runner atomically replaces
`observations.csv` after each successful reconstruction. It checks the manifest,
run metadata, unique keys and accounting before resuming. Use a new directory
if the configuration, software, source hashes, device, Git revision or shard
changes. `run.json` records those run settings alongside checkpoint names.
[Notebook 03](notebooks/03_rate_distortion.ipynb) preserves the original development
exploration and outputs. Shard labels show only the subset, split and filename.
The original benchmark CSV stays local. Use the
CLI above for a development-only run with an explicit shard.

### Evaluation conventions

- Supply one finite float32 or float64 recording per tensor, shaped `(T,)`
  with optional singleton leading axes. The models use float32. Metrics run
  on equal-length signals on CPU without level normalization.
- With EnCodec `encodec_24khz-d7cc33bc.th` and DAC 24 kHz tag `0.0.4`,
  compare `original[8:N]`, `encodec[8:N]` and `dac[:N-8]`. This fixed
  empirical crop discards trailing padding and rejects short reconstructions.
  Revalidate the three start offsets for different checkpoints. Full FFT
  cross-correlation on raw signals reports lag in samples (positive means
  delayed reconstruction). It never changes the crop.
- Nominal rates use 75 frames/s and 10 bits/index with 2, 4, 8, 16 or 32
  codebooks. Effective token payload in kbps is `Tokens * 10 / duration / 1000`
  using the uncropped duration and all indices including partial final hops.
  This excludes serialization, metadata and entropy coding. No file size is
  inferred.
- Lower MSE and MR-STFT are better. Higher SNR and zero-mean SI-SDR (dB),
  standard STOI and wideband PESQ are better. SI-SDR projects the centered
  reconstruction onto the centered reference. Perfect nonzero matches can
  yield positive infinity. Silent or constant inputs can yield NaN or negative
  infinity. No epsilon is added to these ratios.
- Following the multi-resolution loss in [Parallel WaveGAN](https://arxiv.org/abs/1910.11480),
  The benchmark uses periodic Hann windows and centered, reflect-padded STFTs with
  (FFT, hop, window) in samples of (512, 120, 480), (1024, 240, 960) and
  (2048, 480, 1920). For reference and estimate magnitudes X and Y, add
  `norm(X-Y) / max(norm(X), 1e-7)` (Frobenius norms) to the mean absolute
  difference of natural logs after flooring each magnitude at 1e-7.
  Average the three sums equally. Reflect padding requires over 1024 samples.
- STOI and wideband PESQ both receive signals resampled to 16 kHz. These are
  speech proxies, not listening tests. Short or silent signals can trigger
  library warnings, sentinel scores or exceptions. The metrics preserve library
  behavior. The runner stops on exceptions or nonfinite scores and retains
  earlier successful rows. Analysis rejects nonfinite and incomplete pairs.

### Statistical interpretation

Average utterances within speaker, then weight speakers equally. Resample
speakers with replacement 10,000 times using one shared index matrix for
all codecs, metrics and rates (default seed 42). Take 2.5th and 97.5th
percentiles for each mean and each paired DAC minus EnCodec difference.
Negative differences favor DAC for MSE and MR-STFT. Positive differences
favor DAC otherwise. Intervals touching zero are inconclusive. All intervals
are exploratory and pointwise, without multiplicity adjustment.

Analysis records the input hash and settings in `analysis.json`. Use a fresh
output directory for a different input. It writes `curves.csv`, `paired.csv` and three six-panel figures
(`rates`, `rates_ci`, `differences`) as PDF and 300 dpi PNG. Ordinary tests
use no model downloads. To include the two optional CPU checkpoint tests,
run `A4_PRETRAINED=1 uv run pytest`.

## Reproduce the development codebook analysis

Run from the repository root with the same `DEV_SHARD` as the development benchmark. The CLI uses
the sampling settings from [the development manifest](docs/a4_manifest.json) and checks
the entire manifest, including the shard digest and ordered records, before
loading either codec. Use `--device mps` to match the notebook run. CPU is
the default and CUDA is also supported.

```sh
uv run python -m audio_codec_research.codebook_analysis \
  --dataset "$DEV_SHARD" --device mps --output results/a5-reproduction
```

At 24 kbps, each adapter emits 32 stages of indices from 1,024 entries per
stage. For each codec and stage we pool the emitted frames across all 60
utterances, including partial final hops. These **frame-weighted** distributions
give longer utterances more influence. Each stage has 35,838 observations.

The per-stage CSV (`codebook_usage.csv`) reports the number of observed
tokens, distinct codes, utilization fraction, empirical entropy in bits and
perplexity. The summary (`codebook_summary.csv`) gives mean, minimum and
maximum across stages for the last three metrics. Each stage has equal
weight in these means. Perplexity is computed before averaging. The CLI
also exports `codebook_usage.pdf` and a 300 dpi PNG.

| Codec | Mean utilization | Mean entropy (bits) | Mean perplexity |
|---|---:|---:|---:|
| DAC | 0.9942 | 9.8579 | 952.5970 |
| EnCodec | 0.7208 | 8.4256 | 346.1729 |

DAC used a larger fraction of entries on average in this sample. Finite
samples can miss rare entries and underestimate entropy. Unobserved entries
do not establish codebook collapse. Higher entropy does not establish superior
reconstruction quality. This descriptive comparison cannot identify an
architectural cause for the differences.

## Quantization API

Import the following from `audio_codec_research`. Latents have shape
`(..., D)` with arbitrary leading dimensions. Use floating tensors of the
same dtype and device. K is the number of codes and Q the number of stages.

- `pairwise_squared_distances(z, codebook)` uses the squared norm expansion
  with a `(K, D)` codebook to return `(..., K)` distances.
- `vector_quantize(z, codebook)` returns nearest vectors and `(...)` indices.
- `residual_vector_quantize(z, codebooks)` uses `(Q, K, D)` codebooks and
  returns summed vectors and `(..., Q)` indices. Pass those indices and the
  same codebooks to `rvq_decode` to recover the sum.
- `VectorQuantizer(K, D)(z)` returns straight-through vectors, indices,
  codebook MSE, and commitment MSE. Reconstruction gradients pass unchanged
  to the encoder. The two losses train only the codebook and only the encoder,
  respectively. The notebook uses `reconstruction + codebook + 0.25 * commitment`.
- `codebook_metrics(indices, K)` reports used codes, utilization fraction,
  entropy in bits, and perplexity. For RVQ use `indices[..., stage]` per stage.

## Educational notebooks

1. [Codec exploration](notebooks/01_codec_exploration.ipynb) — waveforms, audio playback, tokens and decoding.
2. [Vector quantization](notebooks/02_vector_quantization.ipynb) — residual quantization and straight-through gradients.
3. [Rate–distortion](notebooks/03_rate_distortion.ipynb) — alignment diagnostics and development estimates.
4. [Codebook analysis](notebooks/04_codebook_analysis.ipynb) — development token distributions.

Notebook 01 downloads a single VOiCES example that notebook 03 reuses.
For notebooks 03 and 04, set `SPEECH_DATA_ROOT` to the directory containing
`librispeech/train-clean-100/` (default `data/`). The exploratory directory
inventory in notebook 03 used a larger local collection. For reproducible
development results with only the validation shard, use the CLI above.

## Setup

Install uv and run these commands from the repository root with Python 3.12.

```sh
uv sync --locked
uv run jupyter lab notebooks/01_codec_exploration.ipynb
```

Run the first cell to check Python, PyTorch, and device availability. It prefers
MPS on Apple Silicon, then CUDA when available, and falls back to CPU.
The pretrained sections require the additional packages `encodec` and
`descript-audio-codec`. The quantization API requires only PyTorch.

Keep downloaded datasets in `data/` and generated files in `results/`.
Git ignores local data and run outputs. Only the reviewed publication files
are allowlisted under `results/publication/`.

## Verification

```sh
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

## Licensing

The original software is [MIT licensed](LICENSE). The published report is
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Third-party materials retain their own terms. See
[third-party terms](docs/attribution.md) before using the pretrained models
or PESQ.
