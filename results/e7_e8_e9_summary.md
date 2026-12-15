# E7 to E9: nonlinearity, layers after the last sub-sampling, standard architectures

All three experiments use random weights only. They run in float64 on the CPU with 6 threads. "Exact" means r < 1e-10 in every initialisation. Exact cells sit at 1e-16 to 1e-15, and every non-exact cell is above 2e-3. The predictions are written in each script's docstring and were fixed before the full runs. A 2-seed smoke test of E7 and E9 was run first; it did not change any prediction.

## E7: does the nonlinearity re-create aliasing? (`src/e7_nonlinearity.py`, 740 s)

Three-stage small CNN (S = 8), circular padding, global average pooling, width 16, 500 CIFAR-10 images, 20 seeds, shifts 1 to 16. Each stage is conv, activation, filter, keep every second sample. The weights are identical in every cell.

| Filter | Activation | Predicted exact shifts | Found | Mean r(1) | Max r(1) over seeds | Mean r over d = 1, 2, 3, 5, 6, 7 |
|---|---|---|---|---|---|---|
| none | linear | 8, 16 | 8, 16 | 1.4e-01 | 2.2e-01 | 2.1e-01 |
| binomial | linear | all 1..16 | all 1..16 | 2.5e-16 | 3.6e-16 | 2.4e-16 |
| ideal | linear | all 1..16 | all 1..16 | 2.8e-16 | 4.1e-16 | 2.8e-16 |
| none | ReLU | 8, 16 | 8, 16 | 1.7e-01 | 2.6e-01 | 2.3e-01 |
| binomial | ReLU | 4, 8, 12, 16 | 4, 8, 12, 16 | 8.3e-03 | 1.2e-02 | 8.4e-03 |
| ideal | ReLU | 4, 8, 12, 16 | 4, 8, 12, 16 | 9.9e-03 | 1.5e-02 | 1.0e-02 |
| binomial | GELU | 4, 8, 12, 16 | 4, 8, 12, 16 | 4.7e-03 | 7.6e-03 | 4.7e-03 |
| ideal | GELU | 4, 8, 12, 16 | 4, 8, 12, 16 | 4.5e-03 | 8.7e-03 | 4.4e-03 |
| binomial | tanh | 4, 8, 12, 16 | 4, 8, 12, 16 | 5.4e-03 | 9.0e-03 | 5.3e-03 |
| ideal | tanh | 4, 8, 12, 16 | 4, 8, 12, 16 | 6.9e-03 | 1.2e-02 | 6.7e-03 |
| binomial / ideal | ReLU at stage 1 only | all 1..16 | all 1..16 | 3.7e-16 / 4.3e-16 | | |
| binomial / ideal | ReLU at stage 2 only | even shifts | even shifts | 6.0e-03 / 6.5e-03 | | |
| binomial / ideal | ReLU at stage 3 only | 4, 8, 12, 16 | 4, 8, 12, 16 | 8.4e-03 / 9.8e-03 | | |
| none | ReLU at stage 1, 2 or 3 only | 8, 16 | 8, 16 | 1.6e-01 | | |

GELU and tanh with no filter: exact at 8 and 16, as predicted. Every one of the 21 cells matched its prediction.

Verdicts:
- Linear + ideal low-pass is exact at every shift 1 to 16: **held**.
- ReLU + ideal low-pass is exact only at multiples of S/2 = 4: **held**. Odd shifts reach the ReLU of stage 2 as half-sample shifts, and shifts of 2 mod 4 reach the ReLU of stage 3 the same way. A pointwise nonlinearity does not commute with a fractional shift. At 4 mod 8, the last sub-sampling produces a band-limited half-sample shift, and the global mean ignores it.
- Linear + binomial is not exact between lattice shifts (the brief's prediction): **failed**, as the docstring predicted before the run. In a linear network the global mean reads only the input frequencies that alias onto DC. At each stage those are DC and the three Nyquist bins, and the binomial filter is zero at all three. A zero at Nyquist is therefore enough; full band-limiting is not needed.
- ReLU at stage s only gives exact shifts at multiples of 2^(s-1), for both filters: **held**. The exact set depends on where the nonlinearity first sees a fractional shift, not on whether the filter is ideal or binomial.
- Smooth activations give the same exact sets as ReLU: **held**.
- Surprise (no prediction made): between lattice shifts the ideal filter does not beat the binomial. With ReLU it is worse in 20 of 20 seeds (mean ratio of r, ideal / binomial, 1.19). With tanh it is also worse in 20 of 20 (1.26). With GELU it is better in 14 of 20 (0.94). One possible explanation, not tested: the binomial filter also attenuates the band just below N/4, and the ideal filter rings.

## E8: layers between the last sub-sampling and global pooling (`src/e8_after_subsampling.py`, 217 s)

Small CNN, kinds avg and blur, 500 images, 20 seeds. k extra 3x3 layers at the 4 x 4 resolution, with their own fixed generator.

| Base | Between last sub-sampling and pooling | Predicted exact | Found | Mean r(4) | Max r(4) | Max r(8) |
|---|---|---|---|---|---|---|
| avg | nothing (k = 0) | 4, 8, 12, 16 | 4, 8, 12, 16 | 2.6e-16 | 3.3e-16 | 3.0e-16 |
| avg | 1 conv + ReLU | 8, 16 | 8, 16 | 2.9e-02 | 4.6e-02 | 3.8e-16 |
| avg | 2 conv + ReLU | 8, 16 | 8, 16 | 3.9e-02 | 6.3e-02 | 4.0e-16 |
| avg | 1 conv, linear | 4, 8, 12, 16 | 4, 8, 12, 16 | 6.1e-16 | 7.9e-16 | 3.7e-16 |
| avg | 2 conv, linear | 4, 8, 12, 16 | 4, 8, 12, 16 | 8.8e-16 | 1.1e-15 | 3.8e-16 |
| avg | 1 conv, linear, zero padding | none | none | 8.6e-02 | 1.4e-01 | 2.2e-01 |
| blur | nothing (k = 0) | 4, 8, 12, 16 | 4, 8, 12, 16 | 2.8e-16 | 3.3e-16 | 2.9e-16 |
| blur | 1 conv + ReLU | 8, 16 | 8, 16 | 1.6e-02 | 2.6e-02 | 3.7e-16 |
| blur | 2 conv + ReLU | 8, 16 | 8, 16 | 2.1e-02 | 3.4e-02 | 3.8e-16 |
| blur | 1 conv, linear | 4, 8, 12, 16 | 4, 8, 12, 16 | 6.3e-16 | 8.1e-16 | 3.7e-16 |
| blur | 2 conv, linear | 4, 8, 12, 16 | 4, 8, 12, 16 | 8.7e-16 | 1.1e-15 | 3.7e-16 |
| blur | 1 conv, linear, zero padding | none | none | 6.5e-02 | 1.0e-01 | 1.8e-01 |

Verdicts (12 of 12 cells as predicted):
- k = 0 is exact at multiples of 4: **held**.
- A conv + ReLU in between leaves exact shifts only at multiples of 8: **held**. r(4) grows with k: avg 0 → 0.029 → 0.039, blur 0 → 0.016 → 0.021.
- Linear circular convolutions in between: the cancellation **survives** (predicted and held). A circular convolution maps the mean to its DC gain times the mean, so only the mean of the sub-sampled map has to be shift-invariant, and the filter already guarantees that.
- The zero-padded linear control is exact nowhere, not even at 8 or 16: **held**. The border makes the mean depend on which columns sit at the edge.

## E9: standard architectures with random weights (`src/e9_architectures.py`, 108 s)

torchvision, weights=None, eval mode, float64, every padding made circular, features entering the classifier. 8 ImageNetV2 images (224 centre window), 3 seeds, shifts 1, 2, 4, 8, 16, 31, 32, 33, 64.

| Network | S | Final map | Exact shifts | Max r at 32 and 64 | Mean r(1) | Mean r(16) | Matches "multiples of 32 only" | As predicted |
|---|---|---|---|---|---|---|---|---|
| resnet18 | 32 | 7 x 7 | 32, 64 | 4.9e-16 | 5.5e-02 | 1.4e-01 | yes | yes |
| resnet50 | 32 | 7 x 7 | 32, 64 | 1.2e-15 | 5.6e-02 | 1.2e-01 | yes | yes |
| densenet121 | 32 | 7 x 7 | 32, 64 | 4.4e-16 | 1.5e-02 | 2.0e-02 | yes | yes |
| mobilenet_v2 | 32 | 7 x 7 | 32, 64 | 7.2e-16 | 7.9e-02 | 1.5e-01 | yes | yes |
| efficientnet_b0 | 32 | 7 x 7 | 32, 64 | 4.5e-16 | 6.6e-02 | 1.8e-01 | yes | yes |
| convnext_tiny | 32 | 7 x 7 | 32, 64 | 1.3e-16 | 7.3e-02 | 1.9e-01 | yes | yes |
| regnet_y_400mf | 32 | 7 x 7 | 32, 64 | 4.7e-16 | 9.6e-02 | 2.4e-01 | yes | yes |
| shufflenet_v2_x1_0 | 32 | 7 x 7 | 32, 64 | 6.1e-16 | 2.6e-01 | 5.1e-01 | yes | yes |
| mnasnet0_5 | 32 | 7 x 7 | 32, 64 | 7.9e-16 | 1.3e-01 | 1.8e-01 | yes | yes |
| googlenet, ceil-mode pools made circular | 32 | 7 x 7 | 32, 64 | 6.4e-16 | 1.4e-01 | 5.0e-02 | yes | yes |
| googlenet, shiftinv.set_circular_padding only | 32 | 6 x 6 | none | 1.9e-01 | 1.7e-01 | 1.1e-01 | no | yes |
| vgg11_bn as released (flattened 7 x 7) | 32 | 7 x 7 | none | 7.2e-01 | 1.7e-01 | 4.0e-01 | no | yes |
| vgg11_bn with global average pooling | 32 | 7 x 7 | 32, 64 | 4.6e-16 | 4.6e-02 | 6.1e-02 | yes | yes |
| squeezenet1_1, global pooling | 16 | 13 x 13 | none | 9.4e-02 | 3.9e-02 | 3.2e-02 | no | yes |
| alexnet as released (flattened 6 x 6) | 32 | 6 x 6 | none | 7.1e-01 | 2.0e-01 | 3.5e-01 | no | yes |
| alexnet, global pooling | 32 | 6 x 6 | none | 1.6e-01 | 8.1e-02 | 1.0e-01 | no | yes |

Verdicts:
- Every network with global pooling, padding throughout and map sides that are multiples of the strides is exact at 32 and 64 and at no other tested shift: **held** (11 of 11). Batch norm in eval mode, LayerNorm2d, layer scale, stochastic depth, squeeze-and-excitation (EfficientNet, RegNetY), depthwise and grouped convolutions, channel shuffle and unpadded patchify convolutions (ConvNeXt) do not break the law. None of these networks is exact at 16. DenseNet's last down-sampling is a 2x2 average pool, but a dense block, a batch norm and a ReLU follow it before pooling, as E8 predicts.
- Every mismatch with "exact at multiples of 32" was predicted before the run, and each has a structural cause:
  - VGG flattens the 7 x 7 map. A 32-pixel shift rolls that map by one column, which permutes the feature vector (r(32) = 0.59). Replacing the flatten by global pooling restores {32, 64}.
  - AlexNet: the 11x11 stride-4 convolution with padding 2 gives 55 positions, and the valid 3x3 stride-2 pools give 27, 13 and 6. The maps do not tile the circle, so even global pooling is not exact.
  - SqueezeNet 1.1: its first layer is an unpadded 3x3 stride-2 convolution (224 → 111), which padding conversion cannot repair. Its nominal stride is 16, and it is exact nowhere.
  - GoogLeNet: `shiftinv.set_circular_padding` turns its `MaxPool2d(3, 2, padding 0, ceil_mode=True)` into a floor-mode pool (112 → 55 instead of 56), and the final map becomes 6 x 6. The extension written for E9 (`CircularPool`) keeps the ceil-mode window count by wrapping the overhanging window. With it, GoogLeNet follows the law.
- What had to be added to `shiftinv.set_circular_padding`: ceil_mode support for max pooling (13 pools in GoogLeNet, 3 in SqueezeNet). AvgPool2d with padding is handled too, but no network tested uses it. Functional padding or pooling inside `forward` would not be caught by module replacement; none of these networks uses it. Inception-v3 was not run: it uses functional padded average pooling and valid convolutions.
- Not predicted, worth noting: densenet121 has the smallest r between lattice shifts (r(1) = 0.015, against 0.055 to 0.26 for the others), and GoogLeNet has a smaller r at 16 than at 1 (0.050 against 0.14), although 16 is not exact. With 3 seeds and 8 images these are observations, not tested claims.
