# V24 • A weaker consistency penalty with v22 calibration

V24 improved same-recording stability over v22 but still showed a large movement effect in the field.  The model uses only images at inference. No field media, feedback or target percentage influenced the fit.

[Fixed comparison](PROTOCOL.md) · [Aggregate results](results.json) · [Model](model24.py) · [Study](study24.py)

## Matched studio results

Of 106 adults, 100 had complete views. The four models accepted the same 96 people. MAE is mean absolute error against one BIA reference per adult. Within-person SD measures frame variation. All units are percentage points.

| Model | MAE all | MAE women | MAE women below 20% measured | MAE other women | Within-person SD | Lighting and framing drift, 100 adults |
|---|---:|---:|---:|---:|---:|---:|
| V21 | 2.83 | 2.53 | 2.60 | 2.52 | 1.49 | 2.41 |
| V22 | 2.89 | 2.65 | 2.08 | 2.78 | 1.65 | 2.88 |
| V23 | 2.91 | 2.74 | 2.92 | 2.70 | 0.92 | 1.92 |
| Weak penalty alone | 2.85 | 2.57 | 2.74 | 2.57 | 1.17 | 1.85 |
| V24 | 2.88 | 2.64 | 2.10 | 2.77 | 1.44 | 2.64 |

V24 retained 99.6% of v22's between-person SD and reduced mean frame SD by 12.7%. The lean subgroup has nine women. Eight estimates were still high and mean signed error was +2.05. The paired MAE change versus v22 was +0.02 (descriptive 95% interval −0.16 to +0.23). Versus v21 it was −0.50 (−0.77 to −0.23). The 4,000 bootstrap draws resample adults with fitted predictions fixed. Selecting on low measurements can induce positive bias, as explored in [v23](../v23/README.md).

On ten new partitions of the same cohort, v24 reduced frame SD versus v22 in all ten. Mean MAE in lean women rose from 2.01 to 2.13. Only four partitions met the 0.10-point tolerance. In the other women v24 had higher MAE than v21 in all ten. The data do not establish an overall improvement.

## Method

The coefficient on average within-person variance is 0.25 relative to MSE. Each adult contributes equal total weight regardless of frame count. The base model keeps v21's pairwise ordering term. The solver folds the variance term into the quadratic regularizer, then optimizes the same ranked loss in the transformed row space. The v22 correction trains on new out-of-fold errors inside each outer training fold. It weights women measured below 20% three times and caps each change at two points. No extra cosine features are used. The study independently reproduces v21–v23 predictions for the original folds.

See the [reproduction guide](../REPRODUCE.md#v22-through-v26) for dependencies and study order. The release excludes fitted parameters, case replays and individual records.
