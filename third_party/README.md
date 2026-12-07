# Third-party model code

`siamese/` and `adc/` contain the native model definitions, samplers and YAML configurations required to load and train Si-Diff and ADC checkpoints. The two implementations are kept separate because their architectures differ. SD-CN and nnU-Net are installed dependencies.

| Source | Attribution and license |
|---|---|
| [Siamese Diffusion](https://github.com/Qiukunpeng/Siamese-Diffusion) | Original [MIT license](siamese/LICENSE) retained |
| [ADC](https://github.com/Qiukunpeng/ADC), revision `36a9c8c924fd660500ae69fb3d61039419d01e61` | No upstream license was found; redistribution requires the authors' permission |
| [ControlNet](https://github.com/lllyasviel/ControlNet), [latent diffusion](https://github.com/CompVis/latent-diffusion) and credited source components | Applicable upstream notices are collected in [LICENSES.txt](LICENSES.txt); source credits remain in the code |

Model weights are downloaded separately and retain their own license conditions. No new license is assigned here to upstream code.
