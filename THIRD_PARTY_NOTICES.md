# Third-party code

Parts of this repository are adapted from the open-source projects listed below. The original copyright notices and licenses of these projects apply to the respective parts of the code.

| Code in this repository | Adapted from | License |
|---|---|---|
| `src/models/calid/` (ControlNet, latent diffusion U-Net, attention, VAE and diffusion utilities) | [DiffBIR](https://github.com/XPixelGroup/DiffBIR), which builds on [ControlNet](https://github.com/lllyasviel/ControlNet) and [Stable Diffusion](https://github.com/Stability-AI/stablediffusion) | Apache-2.0 |
| `src/models/calid/open_clip/` | [OpenCLIP](https://github.com/mlfoundations/open_clip) / [OpenAI CLIP](https://github.com/openai/CLIP), Copyright (c) 2021 OpenAI | MIT |
| `src/models/beatgans/` | [Diffusion Autoencoders](https://github.com/phizaz/diffae), Copyright (c) 2021 VISTEC - Vidyasirimedhi Institute of Science and Technology | MIT |
| `src/samplers/spaced_sampler.py`, `src/diffusions/gaussian_diffusion.py` | [guided-diffusion](https://github.com/openai/guided-diffusion) and [improved-diffusion](https://github.com/openai/improved-diffusion), Copyright (c) 2021 OpenAI | MIT |
| `src/samplers/guidance.py` | [GenerativeDiffusionPrior](https://github.com/Fayeben/GenerativeDiffusionPrior) | Apache-2.0 |
| `src/models/segmentation/dim2/` (MedFormer) | [CBIM-Medical-Image-Segmentation](https://github.com/yhygao/CBIM-Medical-Image-Segmentation) | Apache-2.0 |
| `src/losses/filters.py` | [BasicSR](https://github.com/victorca25/BasicSR) | Apache-2.0 |
| `docs/static/js/niivue/` (project website viewer) | [NiiVue](https://github.com/niivue/niivue) 0.69.0, Copyright (c) 2021, Niivue | BSD-2-Clause (see `docs/static/js/niivue/LICENSE`) |

The implementations of the variation penalty in `src/diffusions/gaussian_diffusion.py` and of the loss weightings in `src/diffusions/loss_weighting.py` follow [Smooth Diffusion](https://arxiv.org/abs/2312.04410) and [Min-SNR weighting](https://arxiv.org/abs/2303.09556).

The VAE, perceptual and adversarial losses are used from [MONAI Generative Models](https://github.com/Project-MONAI/GenerativeModels) (Apache-2.0) as a dependency.
