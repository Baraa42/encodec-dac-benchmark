# A6 frozen experimental protocol

This protocol fixes the comparison before access to held-out recordings.
The baseline is A4/A5 at Git revision `0adedd2750555956c794dc02800cad1e379aac82`.
Use [a6.json](../configs/a6.json) and the locked environment. The A4/A5
development experiments stay separate. No choices will be tuned on test-clean.

## Research questions

1. How do the six reconstruction metrics vary with nominal bitrate for each
   pretrained codec on unseen speakers?
2. At each matched rate, how large are the paired DAC minus EnCodec differences
   and how uncertain are they across speakers?
3. At 24 kbps, how do empirical utilization, entropy and perplexity vary across
   the 32 stages of each codec?

## Population and sampling

Use the single LibriSpeech test-clean Parquet shard `clean/test/0000.parquet`
at [openslr/librispeech_asr revision 71cacbfb](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test).
Check its SHA-256 against the configuration before reading the table. Require
exactly 40 speakers. As in A4, call NumPy default_rng(42).choice without
replacement on sorted speaker IDs, taking all 40. Filter in original row
order and use pandas groupby("speaker_id").sample(n=3, random_state=42)
without replacement. Freeze all 120 ordered IDs, speakers and durations.
Read embedded mono 16 kHz audio as float32 and resample to 24 kHz using
torchaudio. Abort on invalid input. No exclusion or replacement sampling.

Before either experiment, verify the full regenerated manifest against the
saved test manifest and reject any speaker or utterance ID shared with
[the development manifest](a4_manifest.json). Keep manifests, CSVs and runs
separate. Record the device, versions, Git revision, source fingerprints and
checkpoint identifiers. Do not resume across provenance changes.

## Paired reconstruction

Use EnCodec 24 kHz (encodec_24khz-d7cc33bc.th) and DAC 24 kHz
(weights_24khz_8kbps_0.0.4.pth) in evaluation and inference mode. Decode
discrete tokens at 1.5, 3, 6, 12 and 24 kbps (2, 4, 8, 16 and 32 stages).
For original length N compare original[8:N], EnCodec[8:N] and DAC[:N-8].
Require sufficient lengths. Full cross-correlation lag is diagnostic only.
Count all frames, including final partial hops. Report ten bits per index
over the original duration as payload kbps. This excludes serialization.

Use the [unchanged A4 definitions](../README.md#evaluation-conventions).
Lower MSE and MR-STFT are better. Higher SNR and zero-mean SI-SDR in dB,
standard STOI and wideband PESQ are better. Preserve all three Hann STFT
resolutions, equal weights and 1e-7 floors. Resample both aligned signals to
16 kHz for speech scores. Stop on invalid scores, nonfinite observations,
invalid token accounting or library errors. Partial checkpoints are for
resume only. Require exactly one row per manifest ID, codec and rate (1,200)
before analysis. Never impute, drop or substitute a row.

## Analysis

Average the three utterances for each speaker, codec and rate. Weight the
40 speakers equally. Draw 10,000 samples of 40 speakers with replacement
using NumPy default_rng(42) and sorted speaker IDs. Share draws across all
rates, codecs and metrics. Take the 2.5th and 97.5th percentiles of bootstrap
means and paired DAC minus EnCodec differences. A negative difference favors
DAC for lower-is-better metrics and a positive one otherwise. Intervals
including zero are inconclusive. These are descriptive pointwise 95%
intervals without multiplicity correction. Make no adjusted significance claims.

Separately pool all 24 kbps indices over utterances by codec and one-based
stage. Require 64 stage rows, each with the full expected frame count. Report
observed tokens, distinct entries, fraction of 1,024 entries observed,
empirical Shannon entropy in bits and 2 raised to that entropy. Summarize
utilization, entropy and perplexity by mean, minimum and maximum across
equally weighted stages.

## Limitations

Three recordings per speaker sample clean read speech. This does not establish
performance on noisy speech, music or other populations. Upsampling cannot
recover missing high frequencies. Objective speech scores are proxies for
perception. Fixed offsets are checkpoint-specific. Code usage weights longer
recordings more heavily. Finite samples miss rare codes and can underestimate
entropy. Unobserved codes do not establish collapse. High entropy does not
establish better quality, compression efficiency or an architectural cause.

## Commands for the future execution phase

These commands are for use **only after approval to access held-out audio**.
From the repository root, run the following in one shell. The download
selects only the pinned test-clean shard. The checksum comes from the
[public file listing](https://huggingface.co/api/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test).

```sh
set -eu
uv sync --locked
REV=71cacbfb7e2354c4226d01e70d77d5fca3d04ba1
SHA=7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0
SHARD=data/a6/clean/test/0000.parquet
RUN=results/a6/benchmark
mkdir -p data/a6/clean/test
curl -fL --retry 3 -o "$SHARD.tmp" \
  "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/$REV/clean/test/0000.parquet"
printf '%s  %s\n' "$SHA" "$SHARD.tmp" | shasum -a 256 -c -
mv "$SHARD.tmp" "$SHARD"

# Select and pin records. Reads audio to compute durations, loads no model.
uv run python -m audio_codec_research.benchmark --config configs/a6.json \
  --dataset "$SHARD" --output "$RUN" --manifest-only

# Experiment 1. Repeat this invocation to resume an identical interrupted run.
uv run python -m audio_codec_research.benchmark --config configs/a6.json \
  --dataset "$SHARD" --output "$RUN" --device mps
uv run python -m audio_codec_research.benchmark --config configs/a6.json \
  --analyze "$RUN/observations.csv" --output results/a6/analysis

# Experiment 2. Use exactly the same selection.
uv run python -m audio_codec_research.codebook_analysis --config configs/a6.json \
  --dataset "$SHARD" --manifest "$RUN/manifest.json" \
  --output results/a6/codebooks --device mps
```

Keep the benchmark manifest and run metadata beside observations.csv.
Inspect all failed checks before resuming. Do not regenerate the sample or
change the protocol in response to results. The output directories are local
and ignored by Git. Existing development commands remain development-only.
