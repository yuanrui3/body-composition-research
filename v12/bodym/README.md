# Does a real side view improve the measurement of body shape?

On [BodyM](https://registry.opendata.aws/bodym/), adding the paired side silhouette reduced average error across three measured girths by **11.7% on test A** and **3.7% on test B**. The interval for B included zero. With the same budget of two photos, two front views performed better on B. BodyM contains no body-fat reference, so the changes below describe geometry alone.

## One front versus that front plus its paired side

The [v8 network](../../v8/bodym.md) predicts waist, hip and chest circumferences divided by the person's measured height. Each table entry is a mean absolute error (MAE) in that ratio. For example, 0.01 corresponds to 1.7 cm of circumference for a person 170 cm tall. Negative differences favor adding the side view.

| Test | Target | Front | Front + side | Difference [paired 95% interval] |
|---|---|---:|---:|---:|
| A, 87 people | Waist | 0.01864 | 0.01507 | −0.00357 [−0.00547, −0.00185] |
| | Hip | 0.01230 | 0.01238 | +0.00008 [−0.00124, +0.00137] |
| | Chest | 0.01868 | 0.01633 | −0.00235 [−0.00422, −0.00049] |
| | **Average** | **0.01654** | **0.01460** | **−0.00194 [−0.00318, −0.00076]** |
| B, 334 people | Waist | 0.02310 | 0.02370 | +0.00059 [−0.00105, +0.00235] |
| | Hip | 0.01911 | 0.01838 | −0.00072 [−0.00192, +0.00052] |
| | Chest | 0.02418 | 0.02183 | −0.00235 [−0.00402, −0.00063] |
| | **Average** | **0.02213** | **0.02130** | **−0.00083 [−0.00190, +0.00027]** |

Chest error decreased in both panels. The waist gain on A did not repeat on B. A linear ridge sensitivity analysis also found larger average gains on A than B. Its pooled task MAE changed from 0.01948 to 0.01600 on A and from 0.02429 to 0.02276 on B. Both ridge baselines were less accurate than the single-front network.

## If two photos are available

For people with at least two distinct usable front masks, we compared one front plus its actual side against averaging predictions from two fronts. We averaged the two-front errors over all unordered pairs for each person, and the front-plus-side errors over that person's eligible front masks. This gives both approaches the same marginal distribution of front images. The two-front control uses a simple average of the single-front network's outputs.

| Test | People | Two fronts | Front + side | Difference [paired 95% interval] |
|---|---:|---:|---:|---:|
| A | 86 | 0.01534 | 0.01435 | −0.00099 [−0.00225, +0.00019] |
| B | 172 | 0.01979 | 0.02130 | +0.00151 [+0.00006, +0.00292] |

On B, most of the added error came from waist measurement. Only about half the eligible people in B contributed to this comparison. A conclusion about body-fat percentage requires separate testing on people with measured body fat.

## Data and evaluation

- Each mask supplied the [v7 profile](../../v7/silhouette.py) of 24 torso widths scaled to approximate torso length. The network received either 24 frontal inputs or the same 24 plus 24 from the actual left-side mask paired by the publisher. Both masks had to pass geometry checks even for the front baseline. This controls coverage but leaves open how often an additional photo would be usable in practice.
- We verified the local file indexes, file sizes and digests. We screened both views for pixel matches across subjects or earlier splits and required disjoint photo keys. We processed training, A, then B, removing seven B pairs under the one subject key shared with A. No pixel matches occurred across splits. No training key overlapped a test key. The panels were evaluated separately.
- We dropped exact pair repeats. When several valid sides matched the same front, we selected the one with the smallest SHA-256 digest of its pixels. A side can recur with different fronts. Training retained 4,356 distinct fronts from 1,603 of 2,018 people. A retained 1,021 fronts from 87 of 87 people and B retained 597 from 334 of 400. The [aggregate report](results.json) includes rejection counts.
- Each person had one vote spread equally over distinct fronts in fitting and scoring. We refit v8's 12-unit shared tanh model on standardized log ratios and repeated the comparison with ridge. For each input set and model family we selected a penalty using three disjoint subject folds within training, with fold-specific normalization and equal weight across tasks. Both neural fits selected 0.003 and both ridge fits selected 0.01. We refit on all eligible training people. The front baseline reproduced the earlier test A results.
- Paired intervals resample people 4,000 times with fitted predictions fixed. They omit refitting uncertainty and multiple-comparison adjustments. We used these test panels in earlier work. Differences and relative reductions use unrounded errors.

## Reproduce offline

Run from the project root with the existing Python environment and the verified BodyM directory specified by `BODYM` in the [reproduction guide](../../REPRODUCE.md#refit-the-silhouette-projection). The analysis writes aggregate values only. The tests use synthetic inputs and saved aggregate reports.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B v12/bodym/paired_views.py --source "$BODYM"
python3 -B -m unittest v12.bodym.test_views
~~~
