# A6 publication artifacts

The [frozen protocol](../../docs/experimental_protocol.md) and [A6 configuration](../../configs/a6.json)
govern the held-out experiment. The inference commit was
`83104b31352749355034e151b8f3d1801fe1e1c4`. The later commit packaging these
files does not identify the inference run.

| File | Contents |
|---|---|
| `manifest.json` | Ordered recording IDs, speakers, durations, sampling settings and shard digest |
| `observations.csv` | One record per utterance, codec and nominal rate, with six scores and token accounting |
| `curves.csv` | Speaker-balanced means and pointwise percentile bounds |
| `paired.csv` | DAC minus EnCodec differences, bounds and descriptive direction |
| `codebook_usage.csv` | Counts and empirical statistics by codec and one-based stage |
| `codebook_summary.csv` | Mean, minimum and maximum over 32 stages per codec |
| `run.json`, `analysis.json` | Benchmark and statistical provenance, including source and input hashes |
| `test-clean/codebook.json` | Held-out codebook provenance tied to the same manifest |
| `test-clean/lags.csv` | Counts by diagnostic lag in samples, with positive values indicating decoder delay |
| `test-clean/payload.csv` | Token counts and per-utterance mean, minimum, maximum and pooled payload kbps |

## Provenance and sanitization

The test-clean files are byte-preserving copies of the accepted A6 benchmark,
analysis, codebook and diagnostic exports. The [final figures](../../docs/figures/final/)
are original PDF and PNG exports. The review checked provenance fields for
local paths and credentials. None required redaction. We retained software
versions, checkpoint filenames, Git revisions and hashes unchanged. The
manifest contains public LibriSpeech identifiers and durations. No recordings,
Parquet shards, token streams, model weights or local execution logs are included.

The dev-clean files come from the A4 MPS reproduction and A5 stage analysis.
The A4 run recorded the then-current Git HEAD while the implementation was
still uncommitted. Its source hashes identify the files used. Its manifest
matches [the A4 selection](../../docs/a4_manifest.json). A5 did not export a
separate codebook provenance JSON. The two splits have disjoint speakers
and utterances and must be analyzed separately.

## Verification

From the repository root, run `shasum -a 256 -c results/publication/SHA256SUMS`.
The list covers this index, both splits, six final figures, the frozen protocol,
A4 and A6 configurations and the A4 reference manifest. It excludes itself.

Run `uv run --locked pytest -q tests/test_publication.py` for a separate
pandas and NumPy recomputation from the stored tables. See the
[reproduction commands](../../README.md#reproduce-the-tables-without-inference)
to write fresh statistical exports. No audio or model weights are required.
The codebook summaries can be recomputed from the stage rows. Individual
stage distributions cannot be reconstructed from waveform scores.
