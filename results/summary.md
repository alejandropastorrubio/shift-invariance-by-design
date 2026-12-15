# Results: shift invariance without training

Normaliser of r and of the margin in E3, E4 and E6: mean logit distance to all other images (between_a.npz).

## E1: untrained CNNs

500 CIFAR-10 test images, 20 random initialisations, float64. r(d) is the output change under a d-pixel circular shift divided by the output change between two different images.

### H1: exact invariance and the stride lattice (circular padding, global average pooling)

| Operator | Total stride S | Largest r at multiples of S | Shifts with r below 1e-10 | Smallest r at all other shifts |
|---|---|---|---|---|
| stride | 2 | 2.1e-16 | 2, 4, 6, 8, 10, 12, 14, 16 | 1.9e-02 |
| max | 2 | 2.1e-16 | 2, 4, 6, 8, 10, 12, 14, 16 | 1.7e-02 |
| avg | 2 | 1.8e-16 | every shift | n/a |
| stride | 4 | 2.7e-16 | 4, 8, 12, 16 | 5.5e-02 |
| max | 4 | 3.0e-16 | 4, 8, 12, 16 | 3.3e-02 |
| avg | 4 | 2.2e-16 | 2, 4, 6, 8, 10, 12, 14, 16 | 5.1e-03 |
| stride | 8 | 3.1e-16 | 8, 16 | 1.0e-01 |
| max | 8 | 4.0e-16 | 8, 16 | 6.4e-02 |
| avg | 8 | 3.0e-16 | 4, 8, 12, 16 | 8.3e-03 |
| blur | 8 | 2.9e-16 | 4, 8, 12, 16 | 4.8e-03 |
| maxblur | 8 | 3.8e-16 | 4, 8, 12, 16 | 1.0e-02 |
| none | 1 | 4.0e-16 | every shift | n/a |
| stride | 16 | 3.2e-16 | 16 | 1.8e-01 |
| max | 16 | 0.0e+00 | 16 | 1.2e-01 |
| avg | 16 | 0.0e+00 | 8, 16 | 1.1e-02 |

H1 verdict: supported. With strided convolution and max pooling the output is unchanged exactly at multiples of S and nowhere else. Average, blur and max-blur pooling are also exact at multiples of S/2: their last sub-sampling is cancelled by the global average.

Controls:

- Flatten instead of global average pooling: no shift leaves the output unchanged, even without any sub-sampling (smallest r 0.27). Convolution gives equivariance; invariance needs the pooling.
- Zero padding without sub-sampling: r(1) = 0.022, r(16) = 0.054. With strided convolution r(8) = 0.187 instead of 0: the border alone breaks the lattice result.

### H2: which operator keeps the output stable between lattice shifts

Mean r over the shifts [1, 2, 3, 5, 6, 7] (no operator is exact there), 20 initialisations, identical weights across operators.

| Operator | r, mean (std over initialisations) | r(1) | Share of energy above the new Nyquist frequency |
|---|---|---|---|
| stride | 0.2338 (0.0516) | 0.1719 | 0.299 (0.029) |
| max | 0.1155 (0.0222) | 0.1042 | 0.174 (0.013) |
| maxblur | 0.0190 (0.0045) | 0.0195 | 0.028 (0.003) |
| avg | 0.0151 (0.0041) | 0.0149 | 0.097 (0.010) |
| blur | 0.0084 (0.0022) | 0.0083 | 0.044 (0.005) |

Paired comparison, same initialisation with two operators (ratio of r, unfiltered / filtered):

| Filtered | Unfiltered | Initialisations where filtered is lower | Mean ratio (95% bootstrap interval over initialisations) |
|---|---|---|---|
| avg | stride | 20 of 20 | 15.7 (15.0 to 16.4) |
| avg | max | 20 of 20 | 7.8 (7.4 to 8.2) |
| blur | stride | 20 of 20 | 28.1 (26.9 to 29.3) |
| blur | max | 20 of 20 | 14.0 (13.3 to 14.6) |
| maxblur | stride | 20 of 20 | 12.3 (12.1 to 12.6) |
| maxblur | max | 20 of 20 | 6.1 (5.9 to 6.3) |

H2 verdict: supported. r is positively associated with the share of energy above the new Nyquist frequency (Spearman 0.76 over 100 networks; 0.70 over the five operator means), but the ordering is not identical: by r it is blur < avg < maxblur < max < stride, by energy share maxblur < blur < avg < max < stride.

Robustness: stride 0.2230; max 0.1094; avg 0.0143; blur 0.0079 at twice the width (10 initialisations). With zero padding r(1) is stride 0.193, max 0.113, maxblur 0.043, avg 0.035, blur 0.033.

## E2: untrained ResNet-50 and ViT-B/16 at 224 pixels

16 ImageNetV2 images, 5 random initialisations, float64, pooled features. Mean r over initialisations.

| Network | d=1 | d=2 | d=4 | d=8 | d=15 | d=16 | d=17 | d=31 | d=32 | d=33 | d=48 | d=64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet50/native | 3.4e-02 | 4.0e-02 | 5.3e-02 | 6.9e-02 | 8.5e-02 | 8.6e-02 | 8.8e-02 | 9.8e-02 | 9.5e-02 | 1.0e-01 | 1.2e-01 | 1.2e-01 |
| resnet50/circular | 3.4e-02 | 3.9e-02 | 4.9e-02 | 5.8e-02 | 6.2e-02 | 6.2e-02 | 6.3e-02 | 3.2e-02 | 4.6e-16 | 3.4e-02 | 6.2e-02 | 4.6e-16 |
| vit_b_16/native | 5.2e-02 | 7.9e-02 | 1.0e-01 | 1.1e-01 | 5.1e-02 | 2.8e-03 | 5.2e-02 | 5.1e-02 | 3.2e-03 | 5.2e-02 | 3.3e-03 | 3.4e-03 |
| vit_b_16/no_position | 5.2e-02 | 7.9e-02 | 1.0e-01 | 1.1e-01 | 5.0e-02 | 2.7e-15 | 5.2e-02 | 5.0e-02 | 2.7e-15 | 5.2e-02 | 2.7e-15 | 2.7e-15 |

Shifts with r below 1e-10 in every initialisation: resnet50/native: none; resnet50/circular: [32, 64]; vit_b_16/native: none; vit_b_16/no_position: [16, 32, 48, 64].

## E3: public pretrained checkpoints, as released

1000 ImageNetV2 images (one per class). Consistency c(d) is the share of images whose top-1 class is unchanged by a d-pixel shift. Small shifts are d = [1, 2, 3, 4, 6, 8]. Intervals are 95% bootstrap intervals over images.

| Network | Top-1 accuracy | c(1), crop shift | Mean c over small crop shifts | Same, images classified correctly | r over small crop shifts |
|---|---|---|---|---|---|
| ResNet-50, original recipe | 0.656 | 0.933 (0.918 to 0.949) | 0.903 (0.889 to 0.918) | 0.967 (0.958 to 0.977) | 0.111 (0.109 to 0.113) |
| ResNet-50, new recipe | 0.711 | 0.943 (0.929 to 0.957) | 0.924 (0.912 to 0.937) | 0.976 (0.967 to 0.984) | 0.141 (0.138 to 0.144) |
| ResNet-50, anti-aliased | 0.663 | 0.959 (0.947 to 0.971) | 0.934 (0.921 to 0.945) | 0.977 (0.968 to 0.985) | 0.087 (0.085 to 0.089) |
| ViT-B/16 | 0.712 | 0.956 (0.942 to 0.968) | 0.915 (0.901 to 0.928) | 0.978 (0.970 to 0.985) | 0.188 (0.184 to 0.193) |

Circular shifts with the released padding: is the stride lattice (32 pixels; 16 for the ViT patches) visible?

| Network | c(1) | c(8) | c(15) | c(16) | c(17) | c(31) | c(32) | c(33) | c(64) |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-50, original recipe | 0.922 | 0.873 | 0.867 | 0.881 | 0.863 | 0.858 | 0.884 | 0.854 | 0.834 |
| ResNet-50, new recipe | 0.938 | 0.913 | 0.895 | 0.902 | 0.901 | 0.894 | 0.899 | 0.885 | 0.887 |
| ResNet-50, anti-aliased | 0.937 | 0.908 | 0.900 | 0.912 | 0.902 | 0.876 | 0.890 | 0.871 | 0.854 |
| ViT-B/16 | 0.943 | 0.874 | 0.925 | 0.944 | 0.922 | 0.912 | 0.924 | 0.912 | 0.901 |

### H3: training recipe against architecture (paired over the same images, small crop shifts)

| Comparison | What changes | Difference in consistency (95% interval) |
|---|---|---|
| ResNet-50, new recipe minus ResNet-50, original recipe | training recipe only | +0.021 (+0.004 to +0.038) |
| ResNet-50, anti-aliased minus ResNet-50, original recipe | down-sampling layers (fine-tuned from the original) | +0.030 (+0.014 to +0.046) |
| ViT-B/16 minus ResNet-50, original recipe | architecture family and recipe | +0.012 (-0.006 to +0.028) |

Size of the recipe effect minus size of the anti-aliasing effect: -0.009 (-0.025 to +0.007). H3 verdict: supported (rejected only if the recipe effect is clearly the smaller of the two).

Size of the recipe effect minus size of the ResNet-to-ViT effect: +0.009 (-0.007 to +0.024); that comparison changes architecture and recipe together.

Same comparisons restricted to images that both networks classify correctly without a shift:

| Comparison | Images | Difference in consistency (95% interval) |
|---|---|---|
| ResNet-50, new recipe minus ResNet-50, original recipe | 615 | +0.011 (+0.000 to +0.021) |
| ResNet-50, anti-aliased minus ResNet-50, original recipe | 604 | +0.009 (+0.001 to +0.018) |
| ViT-B/16 minus ResNet-50, original recipe | 607 | +0.014 (+0.004 to +0.024) |

Is the lattice visible in the released networks? Consistency at a lattice shift minus the mean of its neighbours:

| Network | Crop shift: c(16) minus c(15), c(17) | Circular shift: c(16) minus c(15), c(17) | Circular shift: c(32) minus c(31), c(33) | Crop shift: c(8) minus c(16) |
|---|---|---|---|---|
| ResNet-50, original recipe | +0.029 (+0.015 to +0.041) | +0.016 (+0.004 to +0.028) | +0.028 (+0.015 to +0.042) | -0.012 (-0.032 to +0.006) |
| ResNet-50, new recipe | +0.007 (-0.004 to +0.019) | +0.004 (-0.007 to +0.015) | +0.009 (-0.002 to +0.021) | +0.016 (+0.000 to +0.033) |
| ResNet-50, anti-aliased | +0.021 (+0.011 to +0.033) | +0.011 (+0.001 to +0.021) | +0.017 (+0.006 to +0.028) | -0.003 (-0.019 to +0.013) |
| ViT-B/16 | +0.018 (+0.008 to +0.029) | +0.021 (+0.007 to +0.033) | +0.012 (-0.001 to +0.025) | -0.051 (-0.070 to -0.033) |

## E4: the same checkpoints with circular padding (circular shifts)

| Network | Accuracy, released padding | Accuracy, circular padding | c(32) released | c(32) circular | r(32) circular, float32 | r(32) circular, float64 | Mean c at small shifts, released | Mean c at small shifts, circular |
|---|---|---|---|---|---|---|---|---|
| ResNet-50, original recipe | 0.656 | 0.607 | 0.884 | 1.000 | 2.6e-07 | 1.6e-16 | 0.882 | 0.879 |
| ResNet-50, new recipe | 0.711 | 0.699 | 0.899 | 1.000 | 4.1e-07 | 1.3e-16 | 0.930 | 0.922 |
| ResNet-50, anti-aliased | 0.663 | 0.619 | 0.890 | 1.000 | 2.7e-07 | 5.4e-16 | 0.909 | 0.919 |

With circular padding: ResNet-50, original recipe: c(64) = 1.000, highest c at a shift that is not a multiple of 32 = 0.912, change in mean c at shifts 1 to 8 = -0.004 (-0.020 to +0.013); ResNet-50, new recipe: c(64) = 1.000, highest c at a shift that is not a multiple of 32 = 0.940, change in mean c at shifts 1 to 8 = -0.008 (-0.021 to +0.005); ResNet-50, anti-aliased: c(64) = 1.000, highest c at a shift that is not a multiple of 32 = 0.963, change in mean c at shifts 1 to 8 = +0.010 (-0.007 to +0.028).

## E5: the pooling-cancellation law (H4)

Untrained three-stage CNN (total stride 8), circular padding, global average pooling, 500 images, 20 initialisations, float64. Only the filter of the last stage changes. Law: a shift of S/2 changes the output by H(pi) a + H(pi)^2 b; a and b are solved from the two reference filters.

| Last-stage filter | H(pi) | r at a shift of S/2 (mean) | Largest r at a shift of S | Largest error of the law's prediction |
|---|---|---|---|---|
| identity [1] | +1.0000 | 1.1e-01 | 2.8e-16 | 2.6e-18 (reference) |
| [1, 6, 1] | +0.5000 | 5.0e-02 | 2.8e-16 | 1.4e-18 (reference) |
| box [1, 1, 1] | -0.3333 | 3.3e-02 | 2.8e-16 | 1.6e-14 (predicted) |
| Gaussian, sigma 1, 3 taps | -0.0963 | 9.4e-03 | 2.9e-16 | 8.2e-15 (predicted) |
| Gaussian, sigma 1, 5 taps | +0.0232 | 2.3e-03 | 2.9e-16 | 7.4e-15 (predicted) |
| box [1, 1] (average pooling) | +0.0000 | 2.6e-16 | 2.8e-16 | 3.5e-15 (predicted) |
| binomial [1, 2, 1] | +0.0000 | 2.8e-16 | 2.9e-16 | 3.7e-15 (predicted) |
| binomial [1, 3, 3, 1] | +0.0000 | 2.5e-16 | 2.8e-16 | 3.5e-15 (predicted) |
| binomial [1, 4, 6, 4, 1] | +0.0000 | 2.6e-16 | 2.8e-16 | 3.5e-15 (predicted) |

H4 verdict: supported. The output is unchanged by a shift of S/2 exactly when H(pi) = 0, and the two-parameter law predicts the change for every other filter to rounding error.

## E10: the operators with a flattening classifier, as in LeNet

Untrained three-stage CNN (S = 8, circular padding), flatten then a linear layer, 500 images, 20 initialisations.

| Operator | r(1) | r(4) | r(8) | Smallest r at any shift, any initialisation |
|---|---|---|---|---|
| stride | 0.340 | 0.621 | 0.722 | 0.265 |
| max | 0.259 | 0.426 | 0.621 | 0.199 |
| maxblur | 0.073 | 0.234 | 0.416 | 0.058 |
| avg | 0.099 | 0.325 | 0.528 | 0.075 |
| blur | 0.069 | 0.253 | 0.442 | 0.049 |

No shift is exact with any operator. At a one-pixel shift, max pooling changes the output 2.6 times more than average pooling (2.5 to 2.7; average lower in 20 of 20 initialisations).

## E6: every pair of window positions (robustness check of E3, and H5 to H7)

1000 ImageNetV2 images, 33 window positions per image; consistency at d pixels is averaged over the 33 - d pairs of windows d pixels apart.

| Network | c(1) | Mean c, shifts 1 to 8 | c(8) | c(16) | c(24) | r(1) | Top-1 margin / between-image distance | Margin / logit change at 1 pixel |
|---|---|---|---|---|---|---|---|---|
| ResNet-50, original recipe | 0.932 | 0.895 (0.883 to 0.906) | 0.881 | 0.878 | 0.846 | 0.075 (0.074 to 0.077) | 0.032 (0.031 to 0.034) | 0.43 (0.40 to 0.46) |
| ResNet-50, new recipe | 0.945 | 0.926 (0.916 to 0.935) | 0.921 | 0.917 | 0.898 | 0.104 (0.101 to 0.106) | 0.100 (0.095 to 0.105) | 0.96 (0.90 to 1.03) |
| ResNet-50, anti-aliased | 0.948 | 0.920 (0.910 to 0.930) | 0.914 | 0.914 | 0.884 | 0.057 (0.056 to 0.058) | 0.036 (0.034 to 0.039) | 0.64 (0.60 to 0.68) |
| ViT-B/16 | 0.949 | 0.904 (0.892 to 0.915) | 0.881 | 0.935 | 0.868 | 0.106 (0.103 to 0.108) | 0.113 (0.108 to 0.119) | 1.07 (1.01 to 1.14) |

H3 re-tested on all window pairs (difference in mean consistency over shifts 1 to 8, paired over images):

- ResNet-50, new recipe minus ResNet-50, original recipe: +0.031 (+0.019 to +0.042)
- ResNet-50, anti-aliased minus ResNet-50, original recipe: +0.026 (+0.014 to +0.036)
- ViT-B/16 minus ResNet-50, original recipe: +0.009 (-0.003 to +0.021)
- Size of the recipe effect minus size of the anti-aliasing effect: +0.005 (-0.006 to +0.016). H3: not rejected.

Restricted to images that both networks classify correctly at the centre window: recipe +0.019 (+0.011 to +0.028); anti-aliasing +0.010 (+0.003 to +0.018).

### H5: the stride lattice is visible in released CNNs, and the new recipe flattens it

| Network | c(16) minus mean of c(15), c(17) | c(8) minus mean of c(7), c(9) | c(4) minus mean of c(3), c(5) |
|---|---|---|---|
| ResNet-50, original recipe | +0.013 (+0.010 to +0.015) | +0.007 (+0.005 to +0.010) | +0.005 (+0.003 to +0.007) |
| ResNet-50, new recipe | +0.010 (+0.008 to +0.013) | +0.009 (+0.007 to +0.011) | +0.006 (+0.003 to +0.008) |
| ResNet-50, anti-aliased | +0.011 (+0.008 to +0.013) | +0.008 (+0.006 to +0.010) | +0.005 (+0.003 to +0.007) |
| ViT-B/16 | +0.015 (+0.012 to +0.018) | +0.000 (-0.001 to +0.001) | -0.002 (-0.003 to -0.001) |

Bump at 16 pixels, original recipe minus new recipe: +0.002 (-0.001 to +0.006). H5a (signature present in the original ResNet-50): supported. H5b (new recipe flattens it): REJECTED.

- ResNet-50, original recipe: bump positive at 7 of 7 multiples of 4 and at 0 of 23 other shifts; at multiples of 16: 1 of 1, elsewhere 6 of 29. Lowest c(d) at d = 26.
- ResNet-50, new recipe: bump positive at 7 of 7 multiples of 4 and at 1 of 23 other shifts; at multiples of 16: 1 of 1, elsewhere 7 of 29. Lowest c(d) at d = 27.
- ResNet-50, anti-aliased: bump positive at 7 of 7 multiples of 4 and at 0 of 23 other shifts; at multiples of 16: 1 of 1, elsewhere 6 of 29. Lowest c(d) at d = 27.
- ViT-B/16: bump positive at 3 of 7 multiples of 4 and at 4 of 23 other shifts; at multiples of 16: 1 of 1, elsewhere 6 of 29. Lowest c(d) at d = 26.

### H6: ViT-B/16 is least consistent at half-patch shifts

c(8) minus c(16): -0.055 (-0.064 to -0.044). c(24) minus c(16): -0.067 (-0.077 to -0.056). Half-patch shifts (8, 24) minus whole-patch shifts (16, 32): -0.042 (-0.053 to -0.031). H6: supported.

### H7: anti-aliasing lowers the output change, the new recipe raises the margin

| Compared with the original ResNet-50 | Change in r(1) | Change in margin / between-image distance |
|---|---|---|
| ResNet-50, new recipe | +0.028 (+0.027 to +0.030) | +0.067 (+0.064 to +0.071) |
| ResNet-50, anti-aliased | -0.019 (-0.019 to -0.018) | +0.004 (+0.003 to +0.005) |

H7: supported (supported only if anti-aliasing lowers r(1), the new recipe does not, and the new recipe raises the margin).

Mechanism check on neighbouring windows: a flip requires the top-1 margin to be at most sqrt(2) times the logit change. ResNet-50, original recipe: flip rate 0.068, flips violating the bound 0, AUC of margin/change for predicting a flip 0.938; ResNet-50, new recipe: flip rate 0.055, flips violating the bound 0, AUC of margin/change for predicting a flip 0.947; ResNet-50, anti-aliased: flip rate 0.052, flips violating the bound 0, AUC of margin/change for predicting a flip 0.953; ViT-B/16: flip rate 0.051, flips violating the bound 0, AUC of margin/change for predicting a flip 0.953.

## Replications of E6

| Quantity | original sample, horizontal | disjoint sample, horizontal | original sample, vertical |
|---|---|---|---|
| H3: recipe effect on mean c, shifts 1 to 8 (points) | +3.1 (+1.9 to +4.2) | +2.9 (+1.6 to +4.2) | +2.4 (+1.2 to +3.5) |
| H3: anti-aliasing effect (points) | +2.6 (+1.4 to +3.6) | +2.6 (+1.4 to +3.7) | +1.9 (+0.8 to +3.0) |
| H3: size of recipe effect minus size of anti-aliasing effect (points) | +0.5 (-0.6 to +1.6) | +0.3 (-0.8 to +1.4) | +0.5 (-0.6 to +1.6) |
| H5a: bump at 16 pixels, original ResNet-50 (points) | +1.3 (+1.0 to +1.5) | +1.2 (+1.0 to +1.5) | +1.0 (+0.7 to +1.2) |
| H5b: bump, original minus new recipe (points) | +0.2 (-0.1 to +0.6) | +0.1 (-0.2 to +0.5) | -0.0 (-0.4 to +0.3) |
| H6: ViT-B/16, c(8) minus c(16) (points) | -5.5 (-6.4 to -4.4) | -5.8 (-6.8 to -4.7) | -5.4 (-6.5 to -4.5) |
| H7: change in r(1), anti-aliased | -0.019 (-0.019 to -0.018) | -0.019 (-0.019 to -0.018) | -0.019 (-0.020 to -0.018) |
| H7: change in r(1), new recipe | +0.028 (+0.027 to +0.030) | +0.028 (+0.027 to +0.030) | +0.028 (+0.027 to +0.030) |
| H7: change in margin, new recipe | +0.067 (+0.064 to +0.071) | +0.066 (+0.063 to +0.070) | +0.068 (+0.064 to +0.071) |
| H7: flips violating the margin bound | 0 | 0 | 0 |

Verdicts per run (True = supported or not rejected): original sample, horizontal: {'h3': True, 'h5a': True, 'h5b': False, 'h6': True, 'h7': True}; disjoint sample, horizontal: {'h3': True, 'h5a': True, 'h5b': False, 'h6': True, 'h7': True}; original sample, vertical: {'h3': True, 'h5a': True, 'h5b': False, 'h6': True, 'h7': True}

## E11: the recipe comparison on five architectures (replication of H3 and H7 across checkpoints)

1000 ImageNetV2 images, 33 window positions, the E6 protocol. Each row is the new-recipe checkpoint minus the original-recipe checkpoint of one architecture, paired over images, with 95% bootstrap intervals over images. ResNet-50 is the E6 pair; the other four were first loaded for E11, after the rules P1 to P4 were written.

| Architecture | Accuracy, original / new | Mean c, shifts 1 to 8, original / new | P1: change in mean c (points) | Same, images both classify correctly | r(1), original / new | P2: change in r(1) | Margin / between-image distance, original / new | P3: change in margin | Margin / logit change at 1 pixel, original / new | P1 to P3 |
|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | 0.656 / 0.711 | 0.895 / 0.926 | +3.1 (+1.9 to +4.2) | +1.9 (+1.1 to +2.8) | 0.075 / 0.104 | +0.028 (+0.027 to +0.030) | 0.032 / 0.100 | +0.067 (+0.064 to +0.071) | 0.43 / 0.96 | P1 yes P2 yes P3 yes |
| ResNet-101 | 0.662 / 0.721 | 0.907 / 0.930 | +2.2 (+1.1 to +3.4) | +1.9 (+1.1 to +2.7) | 0.074 / 0.084 | +0.009 (+0.007 to +0.011) | 0.036 / 0.128 | +0.093 (+0.088 to +0.098) | 0.48 / 1.54 | P1 yes P2 yes P3 yes |
| ResNeXt-50 32x4d | 0.685 / 0.712 | 0.910 / 0.928 | +1.8 (+0.7 to +3.0) | +0.3 (-0.4 to +1.0) | 0.084 / 0.088 | +0.004 (+0.002 to +0.005) | 0.044 / 0.122 | +0.078 (+0.073 to +0.082) | 0.52 / 1.38 | P1 yes P2 yes P3 yes |
| Wide ResNet-50-2 | 0.681 / 0.713 | 0.904 / 0.941 | +3.7 (+2.5 to +4.8) | +2.0 (+1.2 to +2.9) | 0.068 / 0.082 | +0.014 (+0.013 to +0.016) | 0.047 / 0.114 | +0.066 (+0.063 to +0.071) | 0.70 / 1.38 | P1 yes P2 yes P3 yes |
| MobileNetV2 | 0.607 / 0.614 | 0.875 / 0.875 | -0.1 (-1.3 to +1.2) | -0.8 (-1.9 to +0.4) | 0.097 / 0.123 | +0.026 (+0.025 to +0.028) | 0.023 / 0.045 | +0.022 (+0.020 to +0.024) | 0.23 / 0.36 | P1 NO P2 yes P3 yes |

Description (no rule):

- ResNet-50: bump at 16 pixels +1.3 (+1.0 to +1.5) original, +1.0 (+0.8 to +1.3) new, original minus new +0.2 (-0.1 to +0.6) points; flip rate between neighbouring windows 0.068 / 0.055; AUC of margin/change for a flip 0.938 / 0.947; flips violating the margin bound 0.
- ResNet-101: bump at 16 pixels +1.2 (+0.9 to +1.5) original, +1.1 (+0.9 to +1.4) new, original minus new +0.1 (-0.3 to +0.4) points; flip rate between neighbouring windows 0.059 / 0.048; AUC of margin/change for a flip 0.946 / 0.955; flips violating the margin bound 0; device against float64 CPU 2.3e-05 of the logit spread.
- ResNeXt-50 32x4d: bump at 16 pixels +1.2 (+1.0 to +1.5) original, +1.4 (+1.1 to +1.7) new, original minus new -0.1 (-0.5 to +0.2) points; flip rate between neighbouring windows 0.064 / 0.053; AUC of margin/change for a flip 0.944 / 0.952; flips violating the margin bound 0; device against float64 CPU 1.6e-05 of the logit spread.
- Wide ResNet-50-2: bump at 16 pixels +0.9 (+0.7 to +1.2) original, +0.7 (+0.5 to +0.9) new, original minus new +0.2 (-0.1 to +0.5) points; flip rate between neighbouring windows 0.062 / 0.042; AUC of margin/change for a flip 0.946 / 0.962; flips violating the margin bound 0; device against float64 CPU 1.2e-05 of the logit spread.
- MobileNetV2: bump at 16 pixels +2.0 (+1.7 to +2.4) original, +2.7 (+2.2 to +3.2) new, original minus new -0.7 (-1.2 to -0.2) points; flip rate between neighbouring windows 0.091 / 0.097; AUC of margin/change for a flip 0.918 / 0.923; flips violating the margin bound 0; device against float64 CPU 8.1e-06 of the logit spread.
- Over the 10 CNN checkpoints of the table, mean consistency and the margin in units of the one-pixel logit change have rank correlation 0.94 (Spearman; checkpoints are not independent, and this was computed after seeing the table).
- With the anti-aliased ResNet-50 and ViT-B/16 added (12 checkpoints) the rank correlation is 0.84.

Is margin / one-pixel logit change a common scale across checkpoints? (post hoc, added 14 Dec 2026 after an independent review; no rule). Predicted: the flip rate between neighbouring windows that the new checkpoint would have if, at each value of margin / logit change (20 quantile bins), it flipped as often as the original. Interval: bootstrap over images (1,000 resamples).

- ResNet-50: predicted 0.029, actual 0.055, 1.87 times as often (1.73 to 2.02; 1.85 with 10 bins); AUC for a flip from the margin alone 0.927 / 0.939.
- ResNet-101: predicted 0.022, actual 0.048, 2.20 times as often (1.83 to 2.36; 2.19 with 10 bins); AUC for a flip from the margin alone 0.933 / 0.943.
- ResNeXt-50 32x4d: predicted 0.025, actual 0.053, 2.08 times as often (1.85 to 2.26; 2.04 with 10 bins); AUC for a flip from the margin alone 0.935 / 0.943.
- Wide ResNet-50-2: predicted 0.028, actual 0.042, 1.50 times as often (1.38 to 1.62; 1.48 with 10 bins); AUC for a flip from the margin alone 0.938 / 0.951.
- MobileNetV2: predicted 0.058, actual 0.097, 1.65 times as often (1.55 to 1.76; 1.65 with 10 bins); AUC for a flip from the margin alone 0.910 / 0.910.
- ResNet-50, anti-aliased against the original ResNet-50: predicted 0.049, actual 0.052, 1.06 times as often (0.98 to 1.13); AUC for a flip from margin / change 0.953, from the margin alone 0.943.
- ViT-B/16 against the original ResNet-50: predicted 0.025, actual 0.051, 2.03 times as often (1.88 to 2.20); AUC for a flip from margin / change 0.953, from the margin alone 0.940.

Control for the calibration (post hoc, added 14 Dec 2026 after a referee report): the same comparison between architectures trained with the same recipe, ResNet-50 as the reference.

- ResNet-101, original recipe against ResNet-50, original recipe: 1.04 (0.97 to 1.11)
- ResNeXt-50 32x4d, original recipe against ResNet-50, original recipe: 1.08 (1.00 to 1.16)
- Wide ResNet-50-2, original recipe against ResNet-50, original recipe: 1.33 (1.24 to 1.42)
- MobileNetV2, original recipe against ResNet-50, original recipe: 0.79 (0.74 to 0.84)
- ResNet-101, new recipe against ResNet-50, new recipe: 1.23 (1.14 to 1.32)
- ResNeXt-50 32x4d, new recipe against ResNet-50, new recipe: 1.20 (1.10 to 1.30)
- Wide ResNet-50-2, new recipe against ResNet-50, new recipe: 1.07 (0.99 to 1.16)
- MobileNetV2, new recipe against ResNet-50, new recipe: 0.74 (0.68 to 0.80)

Raw values, without normalisation (post hoc, added 14 Dec 2026 after a referee report), original / new recipe. The new recipes shrink the whole logit scale, so raw changes and margins are not comparable across recipes; r(1) and margin / between-image distance divide by that scale, margin / logit change is free of it.

- ResNet-50: raw one-pixel logit change 7.81 / 2.41; raw between-image distance 103.7 / 23.2; raw margin 3.37 / 2.32.
- ResNet-101: raw one-pixel logit change 7.76 / 2.09; raw between-image distance 104.3 / 25.0; raw margin 3.73 / 3.21.
- ResNeXt-50 32x4d: raw one-pixel logit change 8.16 / 2.24; raw between-image distance 96.6 / 25.4; raw margin 4.26 / 3.09.
- Wide ResNet-50-2: raw one-pixel logit change 5.78 / 1.83; raw between-image distance 85.2 / 22.3; raw margin 4.04 / 2.54.
- MobileNetV2: raw one-pixel logit change 12.12 / 4.13; raw between-image distance 125.1 / 33.6; raw margin 2.84 / 1.50.
- ResNet-50, anti-aliased (against the original): raw one-pixel logit change 5.53; raw between-image distance 97.4; raw margin 3.55.

Change in mean consistency over shifts 1 to 8 (points) by correctness at the centre window (post hoc, added 14 Dec 2026). Contribution = sum of the change over the stratum / all images; the four contributions add up to the total.

- ResNet-50: both correct n = 616, change +1.9, contribution +1.2; both wrong n = 249, change +1.7, contribution +0.4; only new correct n = 95, change +16.4, contribution +1.6; only original correct n = 40, change -2.0, contribution -0.1 (total +3.1 points).
- ResNet-101: both correct n = 625, change +1.9, contribution +1.2; both wrong n = 242, change +1.8, contribution +0.4; only new correct n = 96, change +9.7, contribution +0.9; only original correct n = 37, change -8.6, contribution -0.3 (total +2.2 points).
- ResNeXt-50 32x4d: both correct n = 635, change +0.3, contribution +0.2; both wrong n = 238, change +2.4, contribution +0.6; only new correct n = 77, change +17.1, contribution +1.3; only original correct n = 50, change -4.9, contribution -0.2 (total +1.8 points).
- Wide ResNet-50-2: both correct n = 639, change +2.0, contribution +1.3; both wrong n = 245, change +5.0, contribution +1.2; only new correct n = 74, change +13.2, contribution +1.0; only original correct n = 42, change +4.1, contribution +0.2 (total +3.7 points).
- MobileNetV2: both correct n = 541, change -0.8, contribution -0.4; both wrong n = 320, change +1.0, contribution +0.3; only new correct n = 73, change +8.3, contribution +0.6; only original correct n = 66, change -8.7, contribution -0.6 (total -0.1 points).

New pairs: 4. P1 holds in 3, P2 in 4, P3 in 4; all three in 3 (ResNet-101, ResNeXt-50 32x4d, Wide ResNet-50-2). P4: 0 flips violate the margin bound. Verdict by the rule fixed in advance: replicated (at least three of four), not general across the tested CNNs (all four).

Multiple tests (post hoc, added 14 Dec 2026 after an independent review): the intervals above are not corrected. With Bonferroni intervals for the 12 tests of E11 (level 1 - 0.05/12, 20,000 resamples) the lower bounds of P1 are ResNet-101 +0.6 points, ResNeXt-50 32x4d +0.2 points, Wide ResNet-50-2 +2.0 points, MobileNetV2 -1.9 points; no verdict of P1 to P3 changes.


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

