# Third-party model code

The root [MIT license](../LICENSE) covers LiverVision-authored code. It does not relicense third-party code, model weights or dataset assets.

`siamese/` and `adc/` contain the native model definitions, samplers and YAML configurations required to load and train Si-Diff and ADC checkpoints. The two implementations are kept separate because their architectures differ. SD-CN and nnU-Net are installed dependencies.

| Source | Attribution and license |
|---|---|
| [Siamese Diffusion](https://github.com/Qiukunpeng/Siamese-Diffusion) | Original [MIT license](siamese/LICENSE) retained |
| ADC: [original repository](https://github.com/Qiukunpeng/ADC); [LiverVision fork, revision `36a9c8c`](https://github.com/juliensauter/ADC/commit/36a9c8c924fd660500ae69fb3d61039419d01e61) | No upstream license or separate redistribution permission has been verified. ADC-specific code is not covered by LiverVision's MIT license; contact the ADC authors for permission. |
| [ControlNet](https://github.com/lllyasviel/ControlNet), [latent diffusion](https://github.com/CompVis/latent-diffusion) and credited source components | Applicable upstream notices are collected in [LICENSES.txt](LICENSES.txt); source credits remain in the code |

The bundled ADC model and sampler code comes from the adapted fork above. The reproduction workflow uses these files together with [LiverVision's generator training and evaluation code](../livervision/generators/); the fork revision alone does not identify a complete experiment configuration.

Model weights are downloaded separately and retain their own license conditions. No new license is assigned here to upstream code.

## DSAD inputs

[docs/DSAD_SPLITS.md](../docs/DSAD_SPLITS.md) lists the patient assignments for the five DSAD folds. The repository does not bundle photographs, mask images or dataset archives. The source is [Carstens et al., The Dresden Surgical Anatomy Dataset](https://doi.org/10.6084/m9.figshare.21702600.v1), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and [Anindya Majumder's prepared dataset, version 5](https://www.kaggle.com/datasets/anindyamajumder/the-dresden-surgical-anatomy-dataset/versions/5). The original conditioning masks were binarized, resized and deformed; dataset assets retain their separate terms.
