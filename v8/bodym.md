# Learning three anatomical ratios from BodyM silhouettes

## Study design

The [BodyM dataset](https://registry.opendata.aws/bodym/) contains binary silhouettes and scan-based measurements. We trained on the publisher's training split and reported the two official test sets separately. The two test splits share one supplied subject key. Neither includes a training subject key. The labels are waist, hip and chest circumference, each divided by the same person's scan height. They are dimensionless. These data provide no body-fat target or direct test of BIA accuracy.

The input is a single frontal mask, summarized by the 24 continuous widths from the [v7 silhouette study](../v7/results/silhouette_study.json). We retained its paired-mask quality checks for a comparable sample. A side mask had to pass those checks but supplied no predictor or target in this experiment. We checked pinned file indices and the original bytes, required one consistent measurement row per supplied subject key, rejected ambiguous pixels, checked both views for exact matches with training pixels and counted each distinct usable front once per person. No record, height, weight, sex or side mask is needed at prediction time.

| Split | People retained | Distinct fronts | Usable mask pairs |
|---|---:|---:|---:|
| Train | 1,603 of 2,018 | 4,356 | 4,392 of 6,134 |
| A | 87 of 87 | 1,021 | 1,028 of 1,684 |
| B | 335 of 400 | 600 | 600 of 1,160 |

## Models and validation

- Each subject contributed one total vote, divided equally among distinct frontal masks. Each task had equal weight in the standardized log-ratio squared error. Inputs were standardized using those same subject weights. Inverse transformation used exponentiation.
- A single network learned 12 shared tanh units with three linear output heads. We also fit linear ridge regressions on the identical inputs and targets, and evaluated the arithmetic training mean of each ratio. The comparison combines changes in task sharing and nonlinearity. It does not isolate the gain from task sharing alone.
- Three validation folds within the official training group held out entire people. Sorting a fixed hash of the supplied person key determined folds. For each penalty the input and target scaling and coefficients were refit from scratch in each fold. We minimized average subject-level absolute error across the three original ratios. The nonlinear penalty grid was 0.0003, 0.003 and 0.03. The ridge grid was 0.01, 0.1 and 1. Both selected models were refit on the whole eligible training set.
- We average absolute errors over each person's distinct frontal masks, then average people. The combined measure averages the three task errors. Paired 95% intervals resample subject-level differences 4,000 times, conditional on the fitted models. No multiple-comparison correction was applied.

The network selected 0.003 and ridge selected 0.01. The first network refit reached a 600-iteration limit. We increased only the L-BFGS iteration budget to 5,000 and repeated the full protocol. The same penalty was selected, and the final fit converged after 635 iterations. Each fit starts from the same deterministic initialization. The official test data never informed feature choice or penalty selection.

## Test results

The shared nonlinear model reduced average ratio error versus ridge by **15.1% on A and 8.8% on B**. The largest reduction came from waist-to-height ratio. Neither split clearly established a gain for hip-to-height ratio. Errors are dimensionless. For example, 0.02 is an absolute circumference error corresponding to 2% of height.

| Test | Target divided by height | Training mean MAE | Ridge MAE | Shared MAE | Shared minus ridge [95% interval] |
|---|---|---:|---:|---:|---:|
| A | Waist | 0.05491 | 0.02524 | 0.01864 | −0.00660 [−0.00940, −0.00414] |
| A | Hip | 0.04028 | 0.01283 | 0.01230 | −0.00053 [−0.00134, +0.00030] |
| A | Chest | 0.04408 | 0.02035 | 0.01868 | −0.00167 [−0.00345, −0.00011] |
| A | Average | 0.04642 | 0.01948 | 0.01654 | −0.00294 [−0.00441, −0.00167] |
| B | Waist | 0.06215 | 0.02818 | 0.02313 | −0.00506 [−0.00666, −0.00344] |
| B | Hip | 0.04495 | 0.01939 | 0.01912 | −0.00027 [−0.00094, +0.00040] |
| B | Chest | 0.05489 | 0.02532 | 0.02420 | −0.00112 [−0.00221, −0.00001] |
| B | Average | 0.05399 | 0.02430 | 0.02215 | −0.00215 [−0.00301, −0.00126] |

These comparisons use the same eligible people within each split. BodyM's full-height mask bands depend on approximate shoulder and hip locations. The photographic study uses pose landmarks instead, and can have different garment, arm and edge artifacts. Treat the outputs as learned image features when testing transfer. Better BodyM ratio errors alone cannot establish body-fat accuracy on the studio population or ordinary photos.

## Reproduction

From the repository root, use the existing Python 3.12 interpreter and verified local BodyM directory. Training writes only aggregate results and fitted parameters. Tests use synthetic or aggregate data.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
BODYM=/private/path/to/bodym
python3 -B index_bodym.py "$BODYM"
python3 -B v8/bodym.py --source "$BODYM" --jobs 2 --out rerun_bodym
(cd v8 && python3 -B -m unittest bodym_tests)
~~~

[Aggregate results](results/bodym_study.json) · [Frozen parameters](results/bodym_weights.json)
