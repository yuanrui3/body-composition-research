# V19 · Framing stability

V19 is an offline experiment. It changes how we locate the torso and keeps the v18 backbone, BIA regression, appearance threshold and minimum of two real views. A single photograph produces alignment diagnostics only. The Chrome extension and default predictor are unchanged.

## Results

On 98 matched adults, v19 reduced the mean range over three framings by 39%. It reduced the range for 69 adults. The paired 95% interval for the reduction was 0.15 to 0.30 percentage points. The mean absolute error on the original framing increased by 0.13 points overall. Coverage among 106 adults was 99 with v18 and 98 with v19.

| Matched adults | Range v18 → v19 | Original BIA error v18 → v19 | Error difference, 95% interval |
|---|---:|---:|---:|
| All 98 | 0.57 → 0.34 | 3.77 → 3.90 | −0.06 to +0.33 |
| 49 women | 0.62 → 0.37 | 3.50 → 3.30 | −0.52 to +0.10 |
| 49 men | 0.51 → 0.32 | 4.04 → 4.51 | +0.25 to +0.68 |

All values are percentage points. The observed loss in men argues against a default switch. The smaller error in women is uncertain. The separate ten-still portrait check aligned 25 of 30 inputs with v18 and 30 with v19. Across 15 comparable crop changes, mean absolute movement fell from 0.40 to 0.26 points. These are repeat observations of selected studio participants.

After the [primary comparison](results.json), we checked whether refitting the regression to v19 features within each training fold could address the loss. In this [secondary check](refit_check.json), original-frame error was 3.84 points and the range was 0.32. The estimated change in error for men fell to +0.06 points and for women it was +0.08. Neither interval excluded zero. The refit was a sensitivity analysis only. The CLI uses the original v18 weights.

## How it works

1. Remove exact black or white bars at the boundary before pose estimation. This handles clean padding. A border that contains compression noise, text or scene pixels can still affect the result.
2. Vary the empty space above the detector image from zero to one quarter of its height. Use seven positions on landscape frames and 21 on portraits. Tight portraits often have too little headroom for a confident pose. The extra positions cost more CPU time.
3. Map landmarks and masks back onto the original pixels. Apply the v18 confidence, orientation, mask and size criteria. Reject an ambiguous scene, fewer than two successful detections, or a shoulder or hip displaced more than 20% of the median torso length from its median position.
4. Use median landmarks and a pixelwise median mask for one aligned RGB crop. Recheck this crop and compute a single embedding per actual capture. Only distinct views of the same adult at the same visit belong in one estimate. The CLI detects exact duplicates and identical content inside simple margins. It cannot establish that different crops came from separate captures.

## Studio experiment

The data consist of one studio turn and one Tanita MC-980 BIA reference for each of 106 adults. We used the v18 protocol to select up to four frontal timestamps per adult and ran both pipelines on the same frames. Detection used 960 × 540 video. RGB sampling used the corresponding original 4K frame. The framing test compares the full image with two asymmetric crops bounded by (48,16) to (936,532) and (24,8) to (912,524) in detector coordinates.

The attention model was refit on original v18 training views within each of the same five participant folds, then frozen for both test paths. We verify the v18 count of 398 accepted timestamps and the prior held-out result on 99 adults. Original-frame accuracy uses the same timestamps in both versions. Framing stability uses timestamps available in both versions under all three crops. Each comparison also requires both predictions to pass the original appearance and range checks. We report coverage for each version independently before matching.

Each participant contributes one range across three predictions and one mean absolute error against BIA for each model. Intervals use 4,000 paired bootstrap draws of adults with predictions held fixed. The subgroups use recorded sex. This test covers repeatability within one recording. Prediction drift across visits and DXA agreement remain unknown.

See the [reproduction guide](../REPRODUCE.md#v15-through-v21) for dependencies and local training. Fitted artifacts from these studies are excluded.
