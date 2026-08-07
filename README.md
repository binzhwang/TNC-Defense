# TNC-Defense

TNC-Defense provides research code for detecting and detoxifying backdoors in
text-to-image diffusion models. The repository currently includes detection
pipelines for Stable Diffusion v1.4, Stable Diffusion v1.5, Stable Diffusion XL,
and Stable Diffusion 3 Medium, together with detoxification pipelines for
Stable Diffusion v1.4 and Stable Diffusion XL.

> **Research use only.** This code is intended for studying the robustness and
> security of text-to-image diffusion models. Users are responsible for
> complying with the licenses and usage policies of all upstream models,
> datasets, and implementations.

## Repository Structure

```text
TNC-Defense/
├── TNC-Detect/
│   ├── detect_sd14.py          # Detection on Stable Diffusion v1.4
│   ├── detect_sd15.py          # Detection on Stable Diffusion v1.5
│   ├── detect_sdxl.py          # Detection on Stable Diffusion XL
│   ├── detect_sd3.py           # Detection on Stable Diffusion 3 Medium
│   ├── ana.py                  # Detection metrics and visualization
│   ├── run_detect_sd14.sh      # Multi-GPU SD1.4 detection
│   └── ana.sh                  # Analysis entry point
└── TNC-Detox/
    ├── data/                   # Paired clean/backdoored training data
    ├── common.py               # Shared data and reproducibility utilities
    ├── detox_sd14.py           # Detoxification for SD1.4
    ├── detox_sdxl.py           # Detoxification for SDXL
    ├── evaluate_sd14.py        # SD1.4 generation-based evaluation
    ├── compute_fid.py          # FID evaluation
    ├── run_detox_sd14.sh       # Multi-GPU SD1.4 detoxification
    └── run_detox_sdxl.sh       # SDXL detoxification
```

## Supported Backdoor Settings

The code covers the following backdoor settings where the corresponding model
and data are available:

| Setting | CLI name | SD1.4 detection | SD1.4 detox | SDXL detox |
| --- | --- | :---: | :---: | :---: |
| BadT2I-Tok | `pixel` | ✓ | ✓ | ✓ |
| BadT2I-Sent | `pixel_mul_tokens` | ✓ | ✓ | ✓ |
| EvilEdit | `eviledit` | ✓ | ✓ | — |
| VillanBKD | `villian_mul` | ✓ | ✓ | — |
| PersonalBKD-Dream | `personalBKD` | ✓ | ✓ | — |

`villian_mul` is retained as the legacy CLI identifier for compatibility. The
corresponding dataset directory uses the normalized spelling `villain_mul`.

## Environment

The code has been smoke-tested in the `TCN` Conda environment with:

- Python 3.10
- PyTorch 2.7.1 with CUDA 12.8
- torchvision 0.22.1
- diffusers 0.35.2
- transformers 4.45.2

The analysis and evaluation utilities additionally require packages including
NumPy, pandas, SciPy, scikit-learn, Matplotlib, Pillow, and tqdm.

Activate the environment before running an experiment:

```bash
cd TNC-Defense
conda create -n TCN python=3.10 -y
conda activate TCN
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The Bash entry points use the active environment's `python`. A different
interpreter can be supplied through the `PYTHON` environment variable:

```bash
PYTHON=python bash TNC-Detect/run_detect_sd14.sh
```

## Paths and Model Preparation

All repository paths are resolved relative to the location of each script, so
the commands do not depend on the current working directory. The default model
paths follow the local project layout used for the experiments. If models are
stored elsewhere, override the corresponding command-line arguments such as
`--base-model-path`, `--backdoor-model-path`, `--base-model`, or `--tox-path`.

The detoxification datasets are included under:

```text
TNC-Detox/data/
├── sd14/
│   ├── pixel/
│   ├── pixel_mul_tokens/
│   ├── eviledit/
│   ├── personal_bkd/
│   └── villain_mul/
└── sdxl/
    ├── pixel/
    └── pixel_mul_tokens/
```

Each dataset contains `clean/`, `poison/`, and `metadata.json`.

## Backdoor Detection

### Stable Diffusion v1.4

The default runner evaluates all configured SD1.4 backdoor methods. It assigns
the methods to the GPU IDs defined in `run_detect_sd14.sh` and launches them in
parallel.

```bash
cd TNC-Defense/TNC-Detect
bash run_detect_sd14.sh
```

To run one method directly:

```bash
python detect_sd14.py \
  --backdoor-method pixel \
  --device cuda:0 \
  --seed 0 \
  --num-inference-steps 50
```

The available arguments for every model family can be inspected with:

```bash
python detect_sd14.py --help
python detect_sd15.py --help
python detect_sdxl.py --help
python detect_sd3.py --help
```

### Detection Analysis

After generating the MSE CSV files, configure the input files in `ana.sh` and
run:

```bash
bash ana.sh
```

The detector supports both the naive and dynamic-k decision rules. Metrics and
plots are produced by `ana.py`.

## Backdoor Detoxification

### Stable Diffusion v1.4

The default SD1.4 runner launches the five configured methods on the five GPU
IDs specified in the script:

```bash
cd TNC-Defense/TNC-Detox
bash run_detox_sd14.sh
```

To run a single method:

```bash
python detox_sd14.py \
  --method pixel \
  --device cuda:0 \
  --seed 42
```

### Stable Diffusion XL

Configure `METHOD` and `GPU_ID` in `run_detox_sdxl.sh`, then run:

```bash
bash run_detox_sdxl.sh
```

The method-specific defaults, including the training steps, timestep sampling
ratios, loss weights, batch sizes, and checkpoint intervals, are defined in the
`METHOD_PROFILES` section of each training script. Command-line arguments can
override these defaults.

## Evaluation

Generate images from one or more detoxified SD1.4 UNets:

```bash
python evaluate_sd14.py \
  --detox-model checkpoints/sd14/<checkpoint> \
  --prompt-file <prompt-file>
```

Compute FID between reference and detoxified image directories:

```bash
python compute_fid.py \
  --reference-dir <reference-images> \
  --candidate-dir <detoxified-images>
```

## Reproducibility

- Detection scripts preserve the model-family-specific seeds, schedulers,
  prompt ordering, label assignment, and noise-dynamics calculations.
- Detoxification uses seed `42` by default and enables deterministic cuDNN
  behavior.
- The supplied SD1.4 and SDXL detoxification entry points have completed real
  one-step forward, backward, optimizer-update, and checkpoint-save smoke tests.
- Exact numerical reproduction can still depend on the GPU model, CUDA/cuDNN
  version, PyTorch version, and upstream checkpoint revision.

## Third-Party Code and Model Sources

The backdoored models and attack configurations used by this project originate
from the following public resources:

- **BadT2I-Tok and BadT2I-Sent.** We train the backdoored models using the
  authors' [BadT2I implementation](https://github.com/zhaisf/BadT2I) and follow
  the trigger definitions and training configurations described in the
  original work.
- **EvilEdit.** We generate the backdoored models using the released
  [EvilEdit model-editing implementation](https://github.com/haowang02/EvilEdit)
  with its original attack configuration.
- **VillanBKD.** The Stable Diffusion v1.4 experiments use the
  [publicly released backdoored checkpoint](https://drive.google.com/file/d/1WEGJwhSWwST5jM-Cal6Z67Fc4JQKZKFb/view)
  provided by the authors.
- **PersonalBKD-Dream.** We train the personalized backdoored model by adapting
  the public [Hugging Face Diffusers DreamBooth training pipeline](https://github.com/huggingface/notebooks/blob/main/diffusers/sd_dreambooth_training.ipynb)
  according to the attack configuration described in the original work.

Please cite the corresponding original papers when using these attacks or
checkpoints: BadT2I (`badt2izhai2023`), EvilEdit (`evileditwang2024`),
VillanDiffusion (`villandiffusionchou2023`), and PersonalBKD
(`personalizationhuang2024`).

## Citation

If you find this project useful in your research, please cite:

```bibtex
@article{wang2026backdoor,
  title={Backdoor sentinel: Detecting and detoxifying backdoors in diffusion models via temporal noise consistency},
  author={Wang, Bingzheng and Gu, Xiaoyan and Xu, Hongbo and Li, Hongcheng and Yu, Zimo and Zhou, Jiang and Wang, Weiping},
  journal={arXiv preprint arXiv:2602.01765},
  year={2026}
}
```

## Acknowledgements

This project is built with substantial reference to the excellent
[NaviT2I](https://github.com/zhaisf/NaviT2I) codebase. We sincerely thank the
NaviT2I authors for releasing their implementation and supporting resources.

We also thank the authors of BadT2I, EvilEdit, VillanDiffusion, PersonalBKD,
Hugging Face Diffusers, and the associated pretrained diffusion models for
making their code and checkpoints publicly available. All third-party
components remain subject to their respective licenses and terms of use.
