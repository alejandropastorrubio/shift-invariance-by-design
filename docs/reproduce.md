# Files and how to repeat every experiment

To rerun only the analysis and the figures, without data or checkpoints, the three commands in the [README](../README.md#check-the-numbers-yourself) are enough. This page repeats the experiments themselves.

## What each file does

| Path | Content |
|---|---|
| `src/shiftinv.py` | Shared code: the small CNN, the metrics, the padding intervention |
| `src/e1_untrained_small.py` | E1: untrained CNNs, six down-sampling operators at identical weights |
| `src/e2_untrained_standard.py` | E2: untrained ResNet-50 and ViT-B/16 at 224 pixels |
| `src/e3_pretrained.py` | E3 (checkpoints as released) and E4 (circular padding at inference) |
| `src/e5_last_filter.py` | E5: the pooling-cancellation law (which last-stage filters make a shift of S/2 free) |
| `src/e6_all_positions.py` | E6: robustness check of E3 over every pair of window positions; tests H5 to H7 |
| `src/e7_nonlinearity.py`, `src/e8_after_subsampling.py`, `src/e9_architectures.py` | E7 to E9: the role of the nonlinearity, layers after the last sub-sampling, and the lattice law on 14 torchvision architectures (all untrained) |
| `src/e10_flatten_head.py` | E10: the operators with LeNet's kind of classifier (flatten, then a linear layer) |
| `src/e11_recipe_pairs.py` | E11: the E6 protocol on the original-recipe and new-recipe checkpoints of four more architectures; its docstring holds the rules P1 to P4, written before those checkpoints were loaded |
| `src/between_all_pairs.py` | Normaliser of r for the pretrained experiments: mean logit distance between an image and all others |
| `src/make_report_figures.py`, `src/make_paper_figures.py` | Figures 1 to 3 and Figure 4 of the paper |
| `paper/` | The paper: LaTeX source, bibliography, figures and the compiled PDF |
| `src/prepare_imagenetv2.py` | Builds the fixed 1,000-image sample (and a second, disjoint one with `--exclude-npz`) |
| `src/models.py` | The twelve public checkpoints and where they come from |
| `src/analyse.py` | Hypothesis tests; writes `results/summary.md` and `results/summary.json` |
| `src/make_readme_figure.py` | The figure at the top of the README |
| `src/make_figures.py` | Exploratory figures (PDF and PNG) |
| `results/` | Raw results (`e1.json` to `e11.json` and the matching `.npz` files), logs and the summary |
| `requirements.txt` | Exact package versions |

## Run the experiments again

Python 3.12. All commands are run from the root of the repository.

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
```

Data. CIFAR-10 test images as an `.npz` file with an array `x_test` of shape (10000, 3, 32, 32), uint8,
saved as `data/cifar10_test.npz` (https://www.cs.toronto.edu/~kriz/cifar.html). ImageNetV2
matched-frequency (Recht et al. 2019), 1.26 GB, no registration:

```bash
curl -L -o data/downloads/imagenetv2-matched-frequency.tar.gz https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz
```

```bash
.venv/bin/python -I src/prepare_imagenetv2.py --tar data/downloads/imagenetv2-matched-frequency.tar.gz --sample-dir data/imagenetv2_sample --npz data/imagenetv2_1000.npz
```

Checkpoints are downloaded on first use into `checkpoints/`: 654 MB for the four networks of E3 to E6
(first command) and 1.0 GB for the eight of E11 (downloaded when E11 runs).

```bash
TORCH_HOME=$PWD/checkpoints .venv/bin/python src/models.py
```

Experiments, analysis and figures:

```bash
.venv/bin/python src/e1_untrained_small.py --data data/cifar10_test.npz --out results/e1.json
```

```bash
.venv/bin/python -I src/e2_untrained_standard.py --images data/imagenetv2_1000.npz --out results/e2.json
```

```bash
TORCH_HOME=$PWD/checkpoints .venv/bin/python -I src/e3_pretrained.py --images data/imagenetv2_1000.npz --out results/e3 --device mps
```

```bash
.venv/bin/python src/e5_last_filter.py --data data/cifar10_test.npz --out results/e5.json
```

```bash
TORCH_HOME=$PWD/checkpoints .venv/bin/python -I src/e6_all_positions.py --images data/imagenetv2_1000.npz --out results/e6 --device mps
```

Replications of E6 (a second sample that shares no image with the first; vertical shifts), the normaliser,
and the three further untrained experiments:

```bash
.venv/bin/python -I src/prepare_imagenetv2.py --tar data/downloads/imagenetv2-matched-frequency.tar.gz --sample-dir data/imagenetv2_sample_b --npz data/imagenetv2_1000_b.npz --seed 1 --exclude-npz data/imagenetv2_1000.npz
```

```bash
TORCH_HOME=$PWD/checkpoints .venv/bin/python -I src/e6_all_positions.py --images data/imagenetv2_1000_b.npz --out results/e6b --device mps
```

```bash
TORCH_HOME=$PWD/checkpoints .venv/bin/python -I src/e6_all_positions.py --images data/imagenetv2_1000.npz --out results/e6v --device mps --axis vertical
```

```bash
TORCH_HOME=$PWD/checkpoints .venv/bin/python -I src/between_all_pairs.py --images data/imagenetv2_1000.npz --out results/between_a.npz --device mps --circular
```

```bash
TORCH_HOME=$PWD/checkpoints .venv/bin/python -I src/between_all_pairs.py --images data/imagenetv2_1000_b.npz --out results/between_b.npz --device mps
```

```bash
.venv/bin/python -I src/e7_nonlinearity.py --data data/cifar10_test.npz --out results/e7.json
```

```bash
.venv/bin/python -I src/e8_after_subsampling.py --data data/cifar10_test.npz --out results/e8.json
```

```bash
.venv/bin/python -I src/e9_architectures.py --images data/imagenetv2_1000.npz --out results/e9.json
```

```bash
.venv/bin/python src/e10_flatten_head.py --data data/cifar10_test.npz --out results/e10.json
```

E11, the recipe comparison on four more architectures (run from `src/`):

```bash
cd src && TORCH_HOME=../checkpoints ../.venv/bin/python -I e11_recipe_pairs.py --images ../data/imagenetv2_1000.npz --out ../results/e11 --device mps
```

Analysis and figures:

```bash
mkdir -p report/figures paper/figures && .venv/bin/python src/analyse.py --results results && .venv/bin/python src/make_report_figures.py --results results --out report/figures && .venv/bin/python src/make_paper_figures.py --results results --out paper/figures
```

Measured on an Apple laptop (December 2026): E1 581 s, E2 281 s, E5 55 s, E7 740 s, E8 217 s and E9 108 s
on the CPU; E3 with E4 1,476 s, E6 1,262 s, its two replications about 2,000 s and E11 1,817 s on the GPU. Use `--device cuda` or `--device cpu` on other machines. E1 and E2 run in float64 on the CPU and are
deterministic given the seeds in the scripts. E3 runs in float32; its numbers can differ in the last
digits between devices.
