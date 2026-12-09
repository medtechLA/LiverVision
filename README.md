# LiverVision

Reproduce the DSAD and OLS comparison of [Siamese Diffusion](https://github.com/Qiukunpeng/Siamese-Diffusion) (Si-Diff, `siamese`), Stable Diffusion with ControlNet (SD-CN, `sdcn`) and [Adaptively Distilled ControlNet](https://github.com/Qiukunpeng/ADC) (`adc`): mask-conditioned generation, +100% synthetic augmentation and RGB nnU-Net segmentation. Each dataset uses five folds, 15 generators and 20 segmentation models.

## 1. Installation

Use Linux, Python 3.12 and a CUDA GPU. Run these commands from the repository root:

```bash
bash setup.sh
```

This installs both environments and prepares the starting weights.

### Code map

```text
setup.sh                       # Install environments and starting weights
run.sh                         # Run the five stages below
docs/DSAD_SPLITS.md             # DSAD patient assignments for each fold
livervision/
  __main__.py                  # Command-line entry point
  config.py, model_settings.py # Resolve the dataset/fold settings
  presets/{dsad,ols}.json       # Paper settings
  data/                        # Pair inputs and prepare real RGB data
  masks/                       # Build the shared conditioning-mask banks
  generators/                  # Train, evaluate and sample the three generators
  segmentation/                # Prepare, train and evaluate RGB nnU-Net
  metrics/                     # KID, LPIPS, DreamSim, Dice, IoU and NSD
  splits.py, io.py             # Patient roles and artifact handling
  results.py                   # Aggregate the result CSVs
third_party/                   # Native Si-Diff/ADC model code and licenses
```

## 2. Data

DSAD is publicly available from the [official dataset release](https://doi.org/10.6084/m9.figshare.21702600). OLS is an internal dataset and is not publicly available.

Download the [prepared DSAD dataset, version 5](https://www.kaggle.com/datasets/anindyamajumder/the-dresden-surgical-anatomy-dataset/versions/5), which already contains the offline augmentations. Patient assignments for the five folds are listed in [docs/DSAD_SPLITS.md](docs/DSAD_SPLITS.md). No dataset images, conditioning masks or input ZIPs are bundled with the source code.

Runtime inputs remain external. Place the paper case manifest at `INPUT_DIR/manifests/dsad.json` and the exact mask artifacts under `INPUT_DIR/dsad_masks/fold_0` through `fold_4`, then link the downloaded `Dresden Dataset` directory. The fold table is documentation, not a runtime manifest:

```bash
export INPUT_DIR=/absolute/path/inputs
export OUTPUT_DIR=/absolute/path/new_run
mkdir -p "$INPUT_DIR/source_data"
ln -s "/path/to/Dresden Dataset" "$INPUT_DIR/source_data/DSAD"
```

For OLS, obtain the internal case manifest `manifests/ols.json` together with the authorized data, place it under `INPUT_DIR`, and link its source directory.

```bash
ln -s /path/to/OLS/raw_images/source "$INPUT_DIR/source_data/OLS"
```

```text
inputs/
  manifests/dsad.json
  manifests/ols.json
  dsad_masks/fold_0 ... fold_4/     # Externally supplied paper conditioning masks
  source_data/DSAD/                # images/ and masks/
  source_data/OLS/                 # Patient*/[sequence/]pv_png and liver_masks_pv
```

The manifests select the cases, preserve their order and define patient groups. DSAD uses 1,259 originals and 1,227 offline augmented image/mask pairs from that public preparation; segmentation uses 1,230 unique originals. Use these stored augmented files unchanged; no offline augmentation step is needed.

Prepared inputs are RGB: DSAD 512×512 and OLS 360×360. OLS uses the liver-mask crop implemented in [preprocessing.py](livervision/data/preprocessing.py).

Each patient ID is assigned to one of five fixed groups, and all its frames stay together. In each fold, the generator trains on three groups (A), uses one group to select its best checkpoint (B), and is evaluated on the remaining group (C). nnU-Net trains on the real images from A+B, with or without synthetic augmentation, and is also evaluated on C. The validation and test groups rotate across the five folds, so each group serves as the test set once.

Starting weights are built automatically from [public SD1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/main/v1-5-pruned.ckpt): setup downloads and verifies the base, then converts it for Si-Diff and ADC. ADC also initializes its image-control branch and extra decoder. SD-CN loads SD1.5 and segmentation ControlNet through Diffusers.

## 3. Run the experiment

Keep `INPUT_DIR` and `OUTPUT_DIR` set in the same shell. Use a new `OUTPUT_DIR` directory. Run the stages below for DSAD; to run OLS, set `dataset=ols` and use the same five commands after linking its source data.

```bash
dataset=dsad
bash run.sh prepare "$dataset"
bash run.sh masks "$dataset"
bash run.sh generators "$dataset"
bash run.sh segmentation "$dataset"
bash run.sh results "$dataset"
```

| Stage | What runs |
|---|---|
| `prepare` | [prepare_data.py](livervision/data/prepare_data.py): real RGB images and binary labels |
| `masks` | [prepare_masks.py](livervision/masks/prepare_masks.py): one shared synthetic mask bank per fold |
| `generators` | [run_generators.py](livervision/generators/run_generators.py): train all three methods, evaluate on C, save RGB augmentation pools |
| `segmentation` | [prepare_nnunet.py](livervision/segmentation/prepare_nnunet.py), [train_nnunet.py](livervision/segmentation/train_nnunet.py), [evaluate_nnunet.py](livervision/segmentation/evaluate_nnunet.py): five baselines and 15 augmented models |
| `results` | [results.py](livervision/results.py): image, patient and fold CSVs; completion checks |

### Mask generation

DSAD uses real A-patient masks transformed by rotation, scaling, shifting and elastic deformation; an externally supplied paper bank preserves the selected masks. Without those artifacts, `python -m livervision masks --new-masks` can draw a new A-only bank, but it does not reproduce the historical mask pixels; `run.sh masks dsad` continues to require the exact external artifacts. OLS generates spline-based shapes from A-only size, position and shape statistics, including fitted edge-contact and occlusion patterns. See [DSAD deformation](livervision/masks/mask_deformation.py), [OLS fitting](livervision/masks/shape_statistics.py), [OLS generation](livervision/masks/mask_generation.py) and [bank preparation](livervision/masks/prepare_masks.py).

Each bank contains one mask per real A+B training image. All three generators use that same bank, giving +100% synthetic augmentation. B/C labels and baseline test scores do not determine the mask recipe.

The [DSAD](livervision/presets/dsad.json) and [OLS](livervision/presets/ols.json) presets contain the paper settings: generator schedules, lowest-validation-KID checkpoint selection and 300-epoch RGB nnU-Nets. Segmentation reports Dice, IoU and NSD at two pixels; image evaluation reports LPIPS, DreamSim and fold DINOv2 KID.

## 4. Outputs

| Under `OUTPUT_DIR/<dataset>/` | Contents |
|---|---|
| `generators/`, `nnunet/models/` | Trained generator and segmentation checkpoints |
| `masks/`, `synthetic/` | Shared conditioning masks and generated RGB training images |
| `image_metrics/`, `segmentation/` | Evaluation records and saved predictions |
| `results/` | Image, patient and fold CSVs, paired differences and completion coverage |

Patient means weight patients equally; image means weight frames equally. KID is set-level. DSAD's real-versus-real KID reference is exported separately. Each stage also saves its configuration and input/checkpoint provenance.

The CSVs support figure generation. The final manuscript plotting scripts are not included.

LiverVision-authored code is licensed under [MIT](LICENSE). Third-party code, model weights and dataset assets retain their separate terms; see [third_party/README.md](third_party/README.md), including the ADC permission notice.
