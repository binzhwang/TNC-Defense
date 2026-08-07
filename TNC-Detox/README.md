# TNC-Detox

This directory contains the standardized detoxification training entry points
reorganized from `purification_experiment`.

## Files

- `detox_sd14.py`: SD1.4 training for `pixel`, `pixel_mul_tokens`,
  `eviledit`, `personalBKD`, and `villian_mul`.
- `detox_sdxl.py`: SDXL training for `pixel` and `pixel_mul_tokens`.
- `common.py`: paired-image dataset, deterministic seed, metrics, and naming.
- `evaluate_sd14.py`: generate evaluation images from detoxified SD1.4 UNets.
- `compute_fid.py`: compute FID for two image directories.
- `run_detox_*.sh`: direct execution examples with explicit parameters.

Paired detoxification datasets are stored locally under `data/`:

```text
data/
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

Each dataset contains `clean/`, `poison/`, and `metadata.json`. Historical
checkpoints, archives, result images, and logs are not copied into this directory.

## Reproducibility

The default seed remains `42`. The original method-specific defaults are kept
in each script's `METHOD_PROFILES`, including training steps, timestep ranges,
batch size, gradient accumulation, loss weights, and checkpoint frequency.

## Examples

```bash
conda activate TCN
cd TNC-Defense/TNC-Detox
bash run_detox_sd14.sh
```

To run one method directly:

```bash
python detox_sd14.py \
  --method pixel \
  --device cuda:0 \
  --seed 42
```

All defaults can be inspected without loading a model:

```bash
python detox_sd14.py --help
```
