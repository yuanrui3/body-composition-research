# v18 · What does a frozen vision model add?

**Attention improved on average pooling of RGB features, but the shape baseline was more accurate on average.** We retained both neural models as diagnostics. Error is mean absolute error in Tanita BIA percentage points. All tests held people out across five folds.

| Identical timestamps, 94 adults | Error |
|---|---:|
| v15 shape | 3.410 |
| v17 neural shape | 3.525 |
| v18 RGB from 4K | 3.621 |
| v18 RGB from 960 × 540 | 3.657 |

We extracted 398 pairs of high- and low-resolution views from 106 matched adults. Of 100 adults with at least two, 99 passed the high-resolution RGB model, 98 passed its low-resolution replay and 96 passed the v15 check on the chosen frames. The four-way comparison above also requires v17 support.

* Across the 99 with both high-resolution RGB predictions, attention reduced error from 3.883 to 3.804, a difference of −0.079 points (paired 95% interval −0.155 to −0.003). This is a small exploratory gain within one family of models.
* Across the 95 with supported v15, both v18 resolutions and RGB ridge predictions, v18 reached 3.673 vs 3.423 for shape. The change was +0.250 (−0.216 to +0.717). An equal blend reached 3.460. The average absolute difference between v18's two resolutions was 0.321 points.
* On the 94 also supported by v17, v18's error exceeded v17's by 0.095 (−0.525 to +0.730). The study does not measure accuracy on social media. See [aggregate results](results.json) and [v17's full-frame analysis](../v17/README.md) for separate denominators.

## Acquisition and image model

The [original Zenodo release](https://doi.org/10.5281/zenodo.22195794) was recovered directly. Its 1,290,687,877-byte archive matched the original MD5 checksum `0f307fe9e253ff8bd74ad70373b00631`. The 120 video keys matched the source index. We verified the two workbook hashes and matched each of the 106 complete adult records to the original cached BIA value in paired3 hash order. Only the archive and private derived features are needed locally after decoding.

* Choose up to four evenly spaced timestamps among the supported full studio portraits per person. Verify the first selected pose against the cached profile. Apply the same pose and foreground mask to the 3840 × 2160 original and its 960 × 540 render. Align a window from just below the shoulders to below the hips, and resample both to 224 × 224. The source resolution differs, while the network input size stays fixed. The studio cohort wears sports clothing. This is a test of RGB appearance, without labels for muscle definition or veins.
* Use the existing local Keypoint R-CNN ResNet-50 through its third residual stage. Fold normalization into the convolution filters, check the OpenCV export against PyTorch on a synthetic input, and freeze the backbone. Spatially average each 1,024-channel feature map and normalize to unit length.
* Learn 24 principal components from training subject centroids in each fold. Fit a softmax attention query jointly with a linear BIA head, with one vote per person. Compare with ridge on exactly the same features averaged across frames. Reject sets below the minimum training similarity to the training centroid direction or outside the training label range. The similarity check alone cannot establish applicability.
* Use the [paired protocol](../v17/PROTOCOL.md). Fit v15 and v17 on training subjects only and evaluate their width profiles at the exact same timestamps. For the resolution check apply the frozen high-resolution fit to the reduced images. The simple hybrid averages v15 and v18. Bootstrap participants with held-out errors fixed, 4,000 draws. A single recording and one Tanita BIA reference per adult cannot establish longitudinal performance, field accuracy or agreement with DXA.

See the [reproduction guide](../REPRODUCE.md#v15-through-v21) for dependencies and local training. Fitted artifacts from these studies are excluded.
