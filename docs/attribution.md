# Sources and reuse

The [MIT license](../LICENSE) covers the project's original software and
software documentation. The [published report](https://doi.org/10.5281/zenodo.25655345)
by Elbaraa Elalami is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Third-party audio, dependencies and pretrained weights retain
their own terms. The repository provides numerical tables and figures.
It does not bundle a corpus, model checkpoints or dependency source code.

## Speech

- V. Panayotov, G. Chen, D. Povey and S. Khudanpur, [LibriSpeech](https://www.openslr.org/12/),
  2015, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The study sampled dev-clean and test-clean, resampled the recordings and
  published derived scores, token counts and selection metadata. See the
  [protocol](experimental_protocol.md) for the Parquet source and sampling rules.
- Lab41 and SRI International, [VOiCES](https://arxiv.org/abs/1804.05053),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  [Notebook 01](../notebooks/01_codec_exploration.ipynb) contains 17 playback
  examples from a single [PyTorch tutorial clip](https://pytorch-tutorial-assets.s3.amazonaws.com/VOiCES_devkit/source-16k/train/sp0307/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav).
  These include the source, resampled or gain-adjusted versions and lossy
  EnCodec and DAC reconstructions. Notebook 03 also uses this clip for diagnostics.
  Retain the attribution, license and description of changes when sharing examples.
  Source SHA-256 is `c65fcd726d6b08c82c1e5dc7558f863cd8d483e3ed2f4a7bcf271dc1865ada14`.

## Codecs and speech metrics

- A. Défossez et al., [High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438).
  The locked [EnCodec 0.1.1 distribution](https://pypi.org/project/encodec/0.1.1/)
  declares [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
  Check the specific distribution and checkpoint terms before commercial use.
- R. Kumar et al., [High-Fidelity Audio Compression with Improved RVQGAN](https://arxiv.org/abs/2306.06546).
  The [DAC software](https://github.com/descriptinc/descript-audio-codec)
  is MIT licensed. Review the applicable weight terms separately.
- C. H. Taal et al., short-time objective intelligibility, implemented by
  [pystoi](https://github.com/mpariente/pystoi) (MIT).
- ITU-T P.862 series, wideband PESQ. The [Python wrapper](https://github.com/ludlows/PESQ/blob/master/LICENSE)
  has an MIT license. The [PESQ reference code notice](https://github.com/ludlows/PESQ/blob/master/pesq/pesq.h)
  separately describes permitted uses and restrictions. Confirm the applicable
  permissions for codec evaluation and reuse of its results before publication
  or redistribution. The offline statistical audit does not run PESQ.

See [the project dependencies](../pyproject.toml) and [lockfile](../uv.lock)
for the environment. Check individual notices before distributing a bundled
environment. No endorsement by the source authors is implied.
