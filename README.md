# How shift-invariant is a CNN by design?

**Slide 1,000 photos by 31 pixels and ResNet-50 changes its answer for one in ten. Slide them by 32 and it changes none.** It happens when the picture wraps around at its edges, and nobody trained the network to do it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/shift-dark.svg">
  <img src="docs/images/shift-light.svg" alt="Share of 1,000 photos that keep the same label when the photo is shifted. Between 86% and 91% at fourteen different shifts, and exactly 100% at 32 and 64 pixels.">
</picture>

<sub>Trained ResNet-50, 1,000 ImageNetV2 photos, with images and convolutions that wrap around at the border. As released, with zeros at the border, the network keeps 88% at 32 pixels: the edge alone breaks the pattern.</sub>

Convolutional networks (CNNs) are often described as indifferent to where an object is in the picture. In 1998 LeCun and his co-authors were more careful, and wrote that the design ensures "*some degree* of shift, scale, and distortion invariance". This project asks how much "some" is.

To separate the design from the training, the experiments start with networks that have **random weights**. Whatever those do right, the architecture does for free. Public trained networks then show what training adds. No model was trained for this.

**[Read the paper (PDF)](paper/shift_invariance_by_design.pdf)** · Alejandro Pastor Rubio, December 2026

## What it found

**1. The guarantee is exact, and it lives on a grid.** ResNet-50 halves its resolution five times, so it only looks at every 32nd position by the end. Shift the image by a multiple of 32 and everything inside moves along with it, and the output is the same up to rounding error. This holds with random weights in 10 of 13 standard architectures, and the other three each break a condition of the proof.

**2. Between the points of the grid, the way a network shrinks its image matters a lot.** With the same weights, average pooling changes the output 7.8 times less than max pooling.

**3. One number of the last filter decides if half a step is free.** It is the filter's response to the finest pattern it can see, a pixel-by-pixel alternation. If it is zero, as in average pooling, a shift of half the grid changes nothing, as long as that filter feeds the final average directly.

**4. Training can hide the problem without fixing it.** A newer training recipe makes ResNet-50 keep its answer about as often as a design built to resist shifts (3.1 points better, against 2.6). Inside, its output moves *more* than before. It keeps its answer because it wins by a wider margin. The same happened in three of four other architectures, under rules fixed before their weights were loaded.

The last result has limits: about half of the gain comes with better accuracy, and the margin overstates it. [Section 5.4 of the paper](paper/shift_invariance_by_design.pdf) measures both.

## Check the numbers yourself

Every number in the paper is printed by one script into [`results/summary.md`](results/summary.md). The raw results are in the repository, so this needs no data and no downloads beyond the Python packages ([uv](https://docs.astral.sh/uv/getting-started/installation/) installs them):

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/analyse.py --results results
.venv/bin/python src/make_readme_figure.py   # the figure above
```

To repeat the experiments, [this page](docs/reproduce.md) has each command and how long it takes. On a laptop the longest one takes about 30 minutes.

## Where to start reading

| If you are curious about | Look at |
|---|---|
| The idea in its smallest form | [`src/e1_untrained_small.py`](src/e1_untrained_small.py), a small CNN and six ways to shrink an image |
| How "the output changed" is measured | [`src/shiftinv.py`](src/shiftinv.py) |
| The rules written before seeing the results | The docstring of [`src/e11_recipe_pairs.py`](src/e11_recipe_pairs.py) |
| Everything that was tested, including what was rejected | [`results/summary.md`](results/summary.md) |

## How it was made

The work was carried out with Claude Code (Anthropic), from the hypotheses to the draft of the text, directed by the author, who is responsible for the content. The paper says exactly what the tool did in "Use of AI tools". The code is under the [MIT licence](LICENSE).
