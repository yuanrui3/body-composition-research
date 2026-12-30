# v15 · Partial torso measurements during turns

This experimental video branch handles moderate rotation and partial arm occlusion. It runs when the standard video estimator lacks two supported views. The studio reference is Tanita MC-980 bioimpedance (BIA). There is no measured field validation.

## What the model uses

* Read the shoulder and hip directions from the same 3D pose and rotated image crop as the primary detection. Apply the v13 projection geometry at each of the six v6 torso levels. Approximate the depth-to-width ratio as 0.75 near the waist and 0.65 at the hips. Correct widths for projected spine length and local orientation. Reject excessive bending, twist and sections whose squared lateral projection falls below 0.36. This approximation assumes an elliptical cross section and weak perspective. It does not identify a person's true depth, camera angle or anatomy under clothing.
* Require two observed edges with local contrast. Exclude rows near a projected limb at either boundary. For suitable frontal landmarks, the existing v6 RGB seam detector may recover an edge inside a touching arm. Retain a band only with seven or more consistent rows of eighteen, the native scale and at least two additional scales of five. The 3D orientation comes from the native scale only.
* Only frames missing portrait geometry enter this branch. A range rejection of a complete portrait cannot supply a partial frame. Each frame needs at least two bands. Pool each band independently using a strict majority within 0.05 torso lengths of its median and a maximum retained range of 0.09. Require at least two distinct contributing frames per band and three supported bands overall. Reject fitted input or output range failures. Keep the standard v8 result when available. Never pool the branches together.
* Fit 42 ridge regressions, one for each possible set of three to six visible bands. The feature is bilateral width per torso length. Each training adult gets equal weight, split evenly between their median profile and their individual observations. Selection uses available bands only. Missing widths are never filled from a mirror or a population mean.

## Evidence and limitations

Training used the cached v7 full and crop measurements from 106 adults (1,858 complete profiles). Each of five held-out folds keeps all samples of a person together. Evaluation uses only full frames, with one vote per adult after averaging absolute errors across supported trials. The same adults have been used for earlier research. The simulation preceded recovery of the original video archive for v18.

| Test | Adults / 106 | Supported trials | MAE (points) | Comparator MAE |
|---|---:|---:|---:|---:|
| Original profile pooling | 97 | 97 | 3.53 | 5.08 training mean |
| Simulated turns with two masked bands per view | 100 | 3,052 / 3,392 | 3.87 | 5.39 training mean |
| Same simulation where both methods returned estimates | 100 | 2,778 / 3,392 | 3.88 | 5.35 uncorrected |
| Post hoc two frames, three visible bands | 100 | 2,593 / 3,392 | 4.06 | 5.39 training mean |

For the simulation, sample up to four distinct eligible timestamps per trial and simulate turns of 20–45 degrees with depth ratio error up to 0.10, Gaussian width noise (SD 0.012 torso lengths) and Gaussian angle error (SD 6 degrees). Hide two adjacent sections per view. The sparse check uses up to two timestamps and hides the same three random bands in each. Each adult has 32 attempted trials. A single available timestamp cannot pass. The simulation uses the same family of elliptical projections as the correction. It tests recovery under those assumptions and cannot validate automatic pose, arm detection, clothing effects or real rotations. The paired adult bootstrap interval for corrected minus uncorrected MAE was −1.99 to −0.92 points, conditional on the fitted folds and simulation. No interval here describes an individual's error.

[Aggregate simulation results](validation.json)

See the [reproduction guide](../REPRODUCE.md#v15-through-v21) for dependencies and local training. Fitted artifacts from these studies are excluded.
