<div align="center">

# BAP-MOS

**Bandit-Based Adaptive Prompting for Boundary-Sensitive Multi-Organ Segmentation**

Satvik Praveen, Shengji Jin, Ahmed Lamidi, Xin Qian, Yi Sheng

Accepted to the IEEE BIBM 2026 ML4BMI workshop.

[![arXiv](https://img.shields.io/badge/arXiv-2608.08191-b31b1b.svg)](https://arxiv.org/abs/2608.08191)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](requirements.txt)
[![PyTorch 2.13](https://img.shields.io/badge/PyTorch-2.13-ee4c2c.svg)](requirements.txt)

</div>

SAM can be prompted with a box, with points, or with both, and which of these works best is not the same for every organ. BAP-MOS lets a bandit decide. Each organ has its own UCB-Tuned bandit that picks a prompt type for a block of training batches and gets its reward from Dice, MSD and HD95 on a small validation set. Only the SAM (or MedSAM) mask decoder is trained.

We test it on prostate TRUS and on bladder PFUS ultrasound.

![BAP-MOS framework](assets/BAPMOS_Framework.png)

## Results

Mean ± std over three training seeds (42, 43, 44). Prostate distances (MSD, HD95) are in millimetres; PFUS1 distances are in pixel-equivalent units. [`docs/RESULTS.md`](docs/RESULTS.md) explains how the tables are built.

### Prostate TRUS (pooled test)

| Method               | Dice ↑            | HD95 (mm) ↓       | MSD (mm) ↓        |
| -------------------- | ----------------- | ----------------- | ----------------- |
| nnU-Net              | 0.962 ± 0.002     | 1.113 ± 0.131     | 0.432 ± 0.035     |
| U-Net                | 0.965 ± 0.004     | 0.932 ± 0.158     | 0.369 ± 0.045     |
| SAM                  | 0.981 ± 0.002     | 0.527 ± 0.062     | 0.221 ± 0.001     |
| MedSAM               | 0.941 ± 0.002     | 2.736 ± 0.725     | 0.868 ± 0.100     |
| **BAP-MOS (SAM)**    | **0.982 ± 0.001** | **0.482 ± 0.016** | **0.204 ± 0.023** |
| **BAP-MOS (MedSAM)** | **0.979 ± 0.006** | **0.577 ± 0.032** | **0.229 ± 0.013** |

### Bladder PFUS1

| Method               | Dice ↑            | HD95 (px) ↓       | MSD (px) ↓        |
| -------------------- | ----------------- | ----------------- | ----------------- |
| FPN                  | 0.710             | —                 | —                 |
| **BAP-MOS (MedSAM)** | **0.849 ± 0.007** | **10.062 ± 0.55** | **5.034 ± 0.015** |

The FPN row is quoted from García et al. (2024), we did not rerun it. All our runs are scored at the original size of the annotation, not on the 256x256 decoder output (see [Evaluation grid](docs/RESULTS.md#evaluation-grid)).

## Installation

Python 3.10 or 3.11. There is no package to install: run everything from the repository root with `src/` on `PYTHONPATH`.

```bash
git clone https://github.com/SatvikPraveen/BAP-MOS.git
cd BAP-MOS

pip install -r requirements.txt        # training, preprocessing, inference
pip install -r requirements-hpo.txt    # Optuna, for the outer TPE loop
pip install -r requirements_dev.txt    # optional: pytest and notebooks

export PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}"
```

On a GPU cluster, install `torch` and `torchvision` for your CUDA version first (see the header of [`requirements.txt`](requirements.txt)). The nnU-Net baseline uses a separate environment: [`requirements_nnunet.txt`](requirements_nnunet.txt).

## Pretrained checkpoints

| Model        | Source                                                                             | Place at                                 |
| ------------ | ---------------------------------------------------------------------------------- | ---------------------------------------- |
| SAM ViT-B    | [sam_vit_b_01ec64.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) | `models/sam_base/sam_vit_b_01ec64.pth`   |
| MedSAM ViT-B | [medsam_vit_b.pth](https://zenodo.org/records/10689643/files/medsam_vit_b.pth)     | `models/medsam/medsam_vit_b.pth`         |

```bash
mkdir -p models/sam_base models/medsam
curl -L -o models/sam_base/sam_vit_b_01ec64.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
curl -L -o models/medsam/medsam_vit_b.pth https://zenodo.org/records/10689643/files/medsam_vit_b.pth
```

More on the weights, including a check that MedSAM loaded properly, is in [`docs/WEIGHTS.md`](docs/WEIGHTS.md).

## Data

- Prostate TRUS: a phantom simulation and two clinical cohorts, pooled.
- Bladder PFUS1: [Solís-Martín et al., 2025](https://www.cs.us.es/~dsolis/en/pfus1.html).

The data is not in this repository. Put it (or a link to it) here:

```
data/prostate/pooled/
data/bladder/pfus1/
```

Preparation steps are in [`docs/PREPROCESS.md`](docs/PREPROCESS.md) and the README files under [`data/`](data/).

## Reproducing the results

These are the commands for prostate. All the others, including PFUS1, are in [`docs/RUNNING.md`](docs/RUNNING.md).

1\. Preprocess (`--dry-run` only prints the steps)

```bash
python -m bapmos.data.preprocess.prostate --dry-run
python -m bapmos.data.preprocess.bladder --dry-run
```

2\. Outer loop: search the hyperparameters with TPE. This can be skipped, since the values we selected are already in `experiments/`.

```bash
# init makes the study, then one trial to see that it works (the paper uses 100)
python -m bapmos.search.study_runner init --hpo-suite bapmos_bo --dataset pooled
python -m bapmos.search.study_runner run --hpo-suite bapmos_bo --dataset pooled --n-trials 1
```

3\. Inner loop: train BAP-MOS with the selected values, once per seed ([`docs/SEEDS.md`](docs/SEEDS.md))

```bash
python -m bapmos.method.bap_mos_trainer --version bapmos --dataset pooled --experiment pooled_seed42
```

Without `--version` and `--dataset` the selected values are not loaded ([`docs/INNER_OUTER_LOOP.md`](docs/INNER_OUTER_LOOP.md)).

4\. Baselines, also with three seeds (here U-Net)

```bash
python -m bapmos.baselines.unet.train --data_root data/prostate/pooled --seed 42 --run_name pooled_seed42
```

5\. Test metrics and tables

```bash
python -m bapmos.method.run_test_inference \
  --checkpoint runs/prostate/bapmos/inner_loop/tpe/pooled_seed42/best_checkpoint.pth \
  --output_dir inference_output/prostate/pooled/bapmos/pooled_seed42
python scripts/make_tables.py prostate
```

`runs/`, `inference_output/`, the W&B logs and the Optuna databases are git-ignored.

## Repository structure

```
configs/       shared protocol and dataset settings
experiments/   config of every experiment, with the selected hyperparameters
src/bapmos/
    method/             BAP-MOS: trainer, bandit, prompts, reward
    search/             outer loop (TPE, random, greedy, heuristic)
    prompt_schedules/   fixed prompt ratios, UCB1 and epsilon policies
    baselines/          U-Net, nnU-Net, SAM, MedSAM, single-organ SAM
    data/               datasets and preprocessing
    losses/
    evaluation/         Dice, MSD and HD95, test export, panels
    results/            tables over seeds
scripts/       result tables and the prompt-selection figure
tests/
docs/
```

## Docs

- [`RUNNING.md`](docs/RUNNING.md): all commands
- [`INNER_OUTER_LOOP.md`](docs/INNER_OUTER_LOOP.md): the method in code, schedules and losses
- [`EXPERIMENTS.md`](docs/EXPERIMENTS.md): which folder belongs to which table of the paper
- [`SEARCH_METHODS.md`](docs/SEARCH_METHODS.md): the four search methods
- [`ABLATIONS.md`](docs/ABLATIONS.md): controls and ablations of BAP-MOS
- [`RESULTS.md`](docs/RESULTS.md), [`RUNTIME_LAYOUT.md`](docs/RUNTIME_LAYOUT.md): where outputs go and how the tables are built

## Citation

```bibtex
@misc{praveen2026bapmosbanditbasedadaptiveprompting,
      title={BAP-MOS: Bandit-Based Adaptive Prompting for Boundary-Sensitive Multi-Organ Segmentation}, 
      author={Satvik Praveen and Shengji Jin and Ahmed Lamidi and Xin Qian and Yi Sheng},
      year={2026},
      eprint={2608.08191},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2608.08191}, 
}
```

If this was useful, a star helps others find it.

## License

MIT, see [LICENSE](LICENSE).
