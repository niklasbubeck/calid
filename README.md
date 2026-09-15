# CaLID: Latent Interpolation Learning Using Diffusion Models for Cardiac Volume Reconstruction

[![arXiv](https://img.shields.io/badge/arXiv-2508.13826-b31b1b.svg)](https://arxiv.org/abs/2508.13826)
[![Project page](https://img.shields.io/badge/Project-Page-blue)](https://niklasbubeck.github.io/calid/)

Official implementation of **CaLID** (**Ca**rdiac **L**atent **I**nterpolation **D**iffusion), a framework for reconstructing dense 3D cardiac volumes from sparse 2D short-axis (SAX) cardiac MR slices.

<p align="center"><img src="docs/assets/calid.png" width="90%" alt="CaLID overview"></p>

- **Data-driven latent interpolation.** A diffusion model learns to interpolate between neighbouring slices instead of relying on linear or spherical interpolation.
- **Efficient.** All generation happens in the latent space of a cardiac VAE, which speeds up generative whole-heart upsampling by a factor of 24 compared to previous methods.
- **Image-only input.** Only the sparse SAX slices are needed, with no segmentations or motion information as additional input.
- **2D+T.** The spatio-temporal variant processes the whole cardiac cycle jointly for temporally coherent reconstructions.

This repository also contains the baselines used in the paper (DiffAE, DMCVR, bilinear interpolation), the MedFormer segmentation network used for the downstream evaluation, and the ResNet phenotype regressors.

> **Note:** The experiments use data from the [UK Biobank](https://www.ukbiobank.ac.uk/). Due to the UK Biobank terms of use we cannot share data, subject lists, phenotype tables or trained model weights. Everything needed to reproduce the results given your own UK Biobank access is included.

## Repository structure

```
configs/            experiment configs (one YAML per experiment)
  aekl/             cardiac VAE (2D and 2D+T)
  calid/            CaLID (2D, 2D with VAE-space conditioning, 2D+T)
  diffae/ dmcvr/    diffusion baselines
  bilinear/         bilinear interpolation baseline (image and latent space)
  medformer/        segmentation network for the downstream evaluation
  resnets/          phenotype regression (LVEDV, LVESV, RVEDV, RVESV, LVEF, RVEF)
src/
  models/           CaLID, baselines, VAE wrapper, MedFormer, ResNets
  datasets/         UK Biobank CMR loaders
  trainers/         training loops
  evaluators/       interpolation, reconstruction, segmentation and phenotype evaluation
  samplers/ diffusions/ interpolators/ metrics/ losses/
scripts/            figure and result post-processing scripts
train.py test.py infer.py
```

## Installation

```bash
git clone https://github.com/niklasbubeck/calid.git
cd calid
conda create -n calid python=3.11 -y
conda activate calid
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Data

### Preprocessed CMR files

The loaders expect one folder per subject:

```
<data root>/<subject id>/processed_seg_allax.npz
```

Each `.npz` must contain

| key       | shape          | content                                                    |
|-----------|----------------|------------------------------------------------------------|
| `sax`     | `[H, W, S, T]` | SAX cine stack, cropped around the heart to 128 × 128      |
| `seg_sax` | `[H, W, S, T]` | SAX segmentation (0 = background, 1 = LV, 2 = myocardium, 3 = RV) |

Intensities are normalised in the loader so that the mean left-ventricular blood pool has a value of 0.5 (see `normalize_image_with_mean_lv_value` in `src/utils/affine.py`).

The phenotype regressors read NIfTI files instead:

```
<nifti root>/<subject id>/sa_ED_cropped.nii.gz   # end-diastole  [H, W, S]
<nifti root>/<subject id>/sa_ES_cropped.nii.gz   # end-systole   [H, W, S]
<nifti root>/<subject id>/sa_cropped.nii.gz      # full cycle    [H, W, S, T]
```

together with a CSV that has an `eid` column (the subject ID) and one column per phenotype, named as in the configs (e.g. `LVEDV (mL)`).

### Pointing the configs to your data

All data locations are read from environment variables:

| variable           | used by                                              | default                  |
|--------------------|------------------------------------------------------|--------------------------|
| `CALID_DATA_2D`    | 2D VAE, MedFormer, CaLID 2D, DiffAE, DMCVR, bilinear | `./data/ukbb_cmr_2d`     |
| `CALID_DATA_3D`    | 2D+T VAE, CaLID 2D+T, `scripts/generate_temporal.py` | `./data/ukbb_cmr_3d`     |
| `CALID_DATA_NIFTI` | phenotype ResNets, `infer.py`                        | `./data/ukbb_cmr_nifti`  |
| `CALID_PHENOTYPES` | phenotype ResNets                                    | `./data/phenotypes.csv`  |

By default, all subjects found in the data root are used and split 80/10/10 into train/validation/test. To restrict the subjects, set `dataset.params.sbj_file` (or `sbj_include` for the NIfTI loader) to a text file with one subject ID per line.

## Training

Checkpoints are written to `outputs/<group>/<config name>/train/models/ckpt.<N>.pt`, where `N` counts the training sessions (`1` for the first run; resuming increments it). Configs that depend on a previously trained model point to `ckpt.1.pt`; adjust the path if you resumed training.

Train the models in this order:

```bash
# 1) Cardiac VAE (the 2D+T VAE is only needed for CaLID 2D+T)
accelerate launch train.py --config configs/aekl/2d_aekl4.yaml --bs 32
accelerate launch train.py --config configs/aekl/3d_aekl4.yaml --bs 8

# 2) MedFormer (segmentation evaluation, conditioning of DMCVR)
accelerate launch train.py --config configs/medformer/2d_medformer.yaml --bs 32

# 3) CaLID
accelerate launch train.py --config configs/calid/2d_calid_w.yaml --bs 32
accelerate launch train.py --config configs/calid/2d_calid_w_vae.yaml --bs 32
accelerate launch train.py --config configs/calid/3d_calid_s.yaml --bs 8

#    Baselines
accelerate launch train.py --config configs/diffae/2d_diffae.yaml --bs 32
accelerate launch train.py --config configs/dmcvr/2d_dmcvr_fixed.yaml --bs 32

# 4) Phenotype regression
accelerate launch train.py --config configs/resnets/2d_resnet_ED.yaml --bs 32
accelerate launch train.py --config configs/resnets/2d_resnet_ES.yaml --bs 32
accelerate launch train.py --config configs/resnets/3d_resnet.yaml --bs 8
```

Useful flags: `--resume overwrite` starts from scratch instead of resuming, `--num_workers` sets the data loader workers. Training is logged to Weights & Biases (project set in `wandb.params`); set `WANDB_MODE=disabled` to turn it off.

## Evaluation

```bash
accelerate launch test.py --config configs/calid/2d_calid_w.yaml --ckpt 1 --bs 32
```

`--ckpt` accepts either the session index `N` of the config's own checkpoint or a path to a checkpoint file. The evaluators listed under `test_cfg` in the config are run on the test split; each writes `<evaluator name>_metrics.csv` and sample/reference GIFs to `outputs/<group>/<config name>/test/`.

The `*_wo*` configs evaluate an already trained model under a different setting (e.g. a larger slice offset, or the 2D+T model on a fixed slice) and load it via `model.params.ckpt_path`:

```bash
accelerate launch test.py --config configs/calid/2d_calid_wo.yaml --bs 32
accelerate launch test.py --config configs/calid/3d_calid_s_wo.yaml \
    --ckpt outputs/calid/3d_calid_s/train/models/ckpt.1.pt --bs 8
```

Summarise a metrics file with

```bash
python scripts/calculate_mean_variance.py outputs/calid/2d_calid_w/test/CaLID-Interpolation_metrics.csv
python scripts/phenotype_regression.py --csv outputs/resnets/2d_resnet_ED/test/<name>_results.csv
```

## Inference

`infer.py` upsamples the full SAX stacks of the test subjects (the evaluators under `infer_cfg`) and writes the upsampled volume and its MedFormer segmentation as NIfTI files to `outputs/<group>/<config name>/infer/`:

```bash
python infer.py --config configs/calid/2d_calid_w.yaml --ckpt 1 --bs 1
```

It reads the original NIfTI files from `CALID_DATA_NIFTI`:

```
<nifti root>/<subject id>/sa.nii.gz            # SAX cine stack [H, W, S, T]
<nifti root>/<subject id>/seg_sa_ED.nii.gz     # end-diastolic SAX segmentation (used for cropping)
<nifti root>/<subject id>/la_{2,3,4}ch.nii.gz  # LAX cines, used for the long-axis reformations
```

Subjects without all of these files are skipped.

## Figures

```bash
# 2D+T comparison: interpolate every frame with a 2D model ...
python scripts/generate_temporal.py run --config configs/diffae/2d_diffae.yaml \
    --ckpt outputs/diffae/2d_diffae/train/models/ckpt.1.pt --max-subjects 2
# ... or re-render the output of the CaLID 2D+T evaluation
python scripts/generate_temporal.py from-test --test-dir outputs/calid/3d_calid_s_wo/test/CaLID-Interpolation
```

## Citation

```bibtex
@misc{bubeck2026latentinterpolationlearningusing,
  title         = {Latent Interpolation Learning Using Diffusion Models for Cardiac Volume Reconstruction},
  author        = {Niklas Bubeck and Suprosanna Shit and Chen Chen and Can Zhao and Pengfei Guo and Dong Yang and Georg Zitzlsberger and Daguang Xu and Bernhard Kainz and Daniel Rueckert and Jiazhen Pan},
  year          = {2026},
  eprint        = {2508.13826},
  archivePrefix = {arXiv},
  primaryClass  = {eess.IV},
  url           = {https://arxiv.org/abs/2508.13826}
}
```

## Acknowledgements

This code builds on [DiffBIR](https://github.com/XPixelGroup/DiffBIR), [Diffusion Autoencoders](https://github.com/phizaz/diffae), [guided-diffusion](https://github.com/openai/guided-diffusion), [OpenCLIP](https://github.com/mlfoundations/open_clip), [MONAI Generative Models](https://github.com/Project-MONAI/GenerativeModels) and [MedFormer](https://github.com/yhygao/CBIM-Medical-Image-Segmentation). This research has been conducted using the UK Biobank Resource.

## License

This code is released under the [Apache License 2.0](LICENSE). Parts of it are adapted from other open-source projects; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for their licenses.
