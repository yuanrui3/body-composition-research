# Body composition from torso geometry

**When do extra photos improve a body-fat estimate?** In a studio, holding the framing steady reduced apparent drift. Additional hip and thigh measurements reduced average underestimation in women, but the change in individual accuracy was uncertain. A model trained on studio outlines performed worse than a constant when transferred to walking silhouettes.

This repository contains v6–v33 research code and aggregate evaluations, with fitted parameters for selected earlier models. The main image target is a Tanita MC-980 bioelectrical impedance analysis (BIA) reading. The experiments use controlled recordings and separate datasets for transfer and sensitivity checks. No paired everyday-photo or longitudinal DXA validation is available.

[Scientific report](RESULTS.md) · [Model card](MODEL_CARD.md) · [Reproduction guide](REPRODUCE.md) · [Data sources and terms](SOURCES.md)

## V30–v33 · Multi-image estimation and visual ratings

On 93 adults, four-frame mean absolute error was **3.09 percentage points for v33**, 3.25 for v31, 3.29 for v32 and 3.41 for Gemini Neon High. Error fell substantially for the seven lean men compared with the two earlier local models. V33 still overestimated seven of the eight lean women. None of the nine primary comparisons passed multiplicity correction.

[Calibration](v30/README.md) · [Appearance and shape](v31/README.md) · [Multi-image pooling](v32/README.md) · [V33 analysis](v33/README.md) · [All 26 comparisons](v33/TABLES.md)

## Does adding frames help?

With four preselected frames from each of 93 adults, [v28](v28/README.md) reduced mean absolute error from **3.41 to 3.30 percentage points** compared with a single frame, averaging over every subset of each size. Gains beyond four frames were small and uncertain.

[V29](v29/README.md) tried selecting different views and pausing when estimates settled. On 106 adults it retained **500 of 937** previously contributing observations, but still checked 926 of 952 eligible inputs. Mean absolute error changed from 3.509 to 3.525 points. The longest eligible sequence had 18 frames. [Paired results](RESULTS.md#adaptive-sampling) · [Reproduce](REPRODUCE.md#v28-and-v29)

## V27 · Partial views and coverage

[V27](v27/README.md) combined clear body regions across photos. It returned results for **106 of 106 preselected studio sets**, up from 96 with v26 Outline. On the 96 shared adults, mean absolute error rose from 3.13 to 3.36 percentage points. On 86 adults with four views, disagreement between pairs fell from 1.34 to 1.05 points. These comparisons use 960 × 540 inputs.

On 299 nonstudio photos, 94 passed the v27 input checks before score bounds. No measured labels were available. These are coverage counts only. [Paired intervals and limitations](RESULTS.md#partial-views-and-coverage) · [Aggregate data](v27/results.json) · [Reproduce v27](REPRODUCE.md#v27)

## Repeatability and error through v26

**Steadier estimates sometimes came at the cost of accuracy.** In the same studio recording, the v26 waist outline variant reduced disagreement between two pairs of frames by 8% relative to v24. On nine women with measured BIA below 20%, mean absolute error changed by +0.009 percentage points. The paired interval includes both improvement and harm. Overall error increased.

| Study | Pair disagreement, 86 adults | Overall MAE, 96 adults | Lean women MAE, 9 adults |
|---|---:|---:|---:|
| [v24 · Weaker consistency penalty](v24/README.md) | 1.50 | 2.88 | 2.10 |
| [v25 · Adjustment after calibration](v25/README.md) | 1.04 | 2.91 | 2.57 |
| [v26 · Region masks](v26/README.md) | 1.45 | 2.99 | 2.26 |
| [v26 · Waist outline follow-up](v26/outline_results.json) | 1.38 | 3.01 | 2.11 |

All figures are percentage points. [V22](v22/README.md) tested a correction for lean-group overestimation. [V23](v23/README.md) explored how selecting a group by its measurement affects observed bias. [Study details](RESULTS.md#same-person-consistency) · [Run the checks](REPRODUCE.md#v22-through-v26)

## Regional inputs and transfer

**V21 was more stable under simulated lighting and framing changes. Real-world coverage remained poor.** Of 299 nonstudio photos, 80 passed repeated geometry checks. Neither v20 nor v21 accepted any under the upper-body model's appearance check. The field test used no body-fat labels. [Read the transfer study](v21/README.md).

![Aggregate changes in studio error and sensitivity from v20 to v21](v21/summary.svg)

| Study | Main finding |
|---|---|
| [v21 · Domain generalization](v21/README.md) | On 96 matched adults, studio error changed from 2.89 to 2.83 points. The paired interval includes zero. Full-model drift fell by 37% in a simulated stress test. |
| [v20 · Regional features and ordering](v20/README.md) | On 98 adults, error fell from 3.90 to 2.96 points. Most of the gain came from changing how the torso features were fitted. |
| [v19 · Framing](v19/README.md) | Mean range across three framings fell by 39%. Error on the original framing increased slightly. |
| [v18 · Frozen RGB features](v18/README.md) | Attention improved over averaging. The shape model still had lower error on matched views. |
| [v17 · Learning from sets of views](v17/README.md) | A small neural network with silhouette pretraining gave nearly the same error as v15. |
| [v16 · Forearm appearance](v16/README.md) | Neither shading nor vascular patterns reliably improved the shape estimate in a 15-adult pilot. |
| [v15 · Partial views](v15/README.md) | Correcting projected widths helped in simulated turns. Real rotation and arm occlusion remain unvalidated. |

The comparisons use different eligible groups. In particular, v20 scored 98 adults and v21 scored 96, so the matched v20 error for the v21 comparison differs from its original result. [Paired estimates and limitations](RESULTS.md#rgb-models-and-transfer) · [Synthetic checks and reproduction](REPRODUCE.md#v15-through-v21)

## Paired views and body shape

**Can 3D shape improve on personal records?** On the original split of 49 women, mean absolute error was 3.48 percentage points with v10, 3.09 with age, recorded sex, height and weight, and 3.13 with v14 combining those records with reconstructed shape. The v10 score combined with records yielded 2.90. Repeated splits favored v14 over records alone in women, but the interval across people still included zero. All comparisons reused the studio cohort.

![Held-out v14 errors and paired comparisons](v14/results/comparison.svg)

| Study | Main finding |
|---|---|
| [v14 · Records and 3D shape](v14/README.md) | No clear advantage over both baselines. Includes an independent implementation of the split checks and a leave-one-adult-out analysis. |
| [v13 · Pose-normalized 3D](v13/README.md) | We reconstructed 106 clothed torsos. Adding a shape correction to v10 changed error from 3.48 to 3.66 points for 49 women. |
| [v12 · Front and side views](v12/README.md) | Two fronts gave 4.28 points of error versus 4.43 with one front and one side on the same 106 adults. |

## Earlier studies

![Coverage on field images, walking transfer and measurement sensitivity](v11/overview.svg)

| Question | Result | Evidence |
|---|---|---|
| Does recalibration help? | On 97 adults, recalibrating v7 reduced portrait session error from 3.67 to 3.53 percentage points. | [v8 study](v8/README.md) |
| Do partial views add information? | The average gain was below 0.001 points for 94 eligible portrait sessions. | [v9 study](v9/README.md) |
| Do hips and thighs help women? | In 49 women, mean signed error moved from −1.31 to −0.77. The change in absolute error was −0.17 points, with a 95% interval of −0.53 to +0.20. | [v10 study](v10/README.md) |
| Can the model track change? | Matched framing reduced apparent drift from 1.40 to 1.05 points within one recording. Testing true change requires paired visits. | [Framing results and planned DXA evaluation](v10/change/README.md) |
| Can we work without visible hips? | An exploratory area method scored 45 of 106 studio crops. Only 17 of 299 field images stayed in range across two image sizes. | [v11 upper-body study](v11/upper/README.md) |
| How far do results transfer? | Studio silhouette regressions failed on a walking cohort. Simulated measurement errors also weakened the value of waist measurements. | [Walking transfer](v11/walk/README.md) · [Measurement simulation](v11/noise/README.md) |

The [recorded-group audit](subgroups/README.md) shows how overall bias can conceal opposite errors in women and men. The separate [NHANES study](subgroup_nhanes/README.md) uses measurements and DXA without linked photographs. All figures are exploratory. Each study has its own coverage and comparison group.

## Original v6 and v7 benchmarks

We kept all images of each adult together in five-fold cross-validation. These are mean absolute errors in percentage points on the same 841 supported portrait crops from 97 of 106 adults. A session consists of frames from a single recording. Each adult contributes equally.

| Model | One random view | Mean of two | Mean of all views | Highest BIA third, signed session error |
|---|---:|---:|---:|---:|
| v6 portrait | 3.867 | 3.768 | 3.715 | −4.60 |
| v7 hybrid | 3.817 | 3.736 | 3.670 | −4.30 |

The paired 95% interval for the difference in session error, v7 minus v6, was **−0.184 to +0.095 points**. A small gap between two predictions can coexist with a large error against the reference. See [all comparisons](RESULTS.md) for the effects of frame selection, video pooling, recorded measurements and changes in framing.

## Quick start

Use Python 3.12 and a dedicated environment. The CPU detector rebuild uses the installed MediaPipe wheel. FFmpeg and ffprobe are needed for videos and the full v6 tests. After installing dependencies, inference runs offline. The quick start and tests need no training data. The v15–v29 studies provide code and aggregate results. Their weights and private inputs are excluded.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B v6/make_onnx.py
python -B v7/run.py --help
sh test_v6.sh
sh test_v7.sh
sh test_v8.sh
sh test_v9.sh
sh test_v10.sh
sh test_v11.sh
sh test_v12.sh
sh test_v13.sh
sh test_v14.sh
sh test_v21.sh
sh test_v26.sh
sh test_v27.sh
sh test_v29.sh
sh test_v33.sh
~~~

Use only consented images of a single adult. Keep images, measurements and output files private. Start with a quality check. The examples use placeholder filenames.

~~~sh
python -B v7/run.py first.jpg second.jpg
python -B v7/run.py --research first.jpg second.jpg
python -B v7/run.py --research --same-session first.jpg second.jpg
~~~

The first command checks geometry. The second requests independent experimental estimates. The third also reports the mean and spread for eligible photos when the caller confirms one adult at one visit. Read the status, reasons and set of inputs used before interpreting any number. The tool does no identity matching.

For the earlier v6 modes, use the following commands.

~~~sh
python -B v6/predict.py --field --details first.jpg
python -B v6/predict.py --portrait-study --research first.jpg second.jpg
python -B v6/predict.py --view-study --research first.jpg second.jpg
python -B v6/predict.py recording.mov
~~~

The v6 view study can use a separately trained lower-outline model when the portrait geometry is missing. Inspect the returned method. There is no established error rate for that model on raised or uneven arms. The v7 comparison requires portrait geometry and omits these fallback values.

For multi-photo experiments see the [v8 comparison](v8/README.md#reliability-and-reproduction), [v9 external validation guide](v9/external.md) and [v10 geometry checks](v10/README.md#reproduce-the-study). The [v11 studies](v11/README.md) are experimental analyses. They do not change the default photo estimator.

## Find a model or result

| Question | Parameters or implementation | Held-out evidence |
|---|---|---|
| How does v6 perform on a selected frame or video? | [Studio weights](v6/results/weights.json) | [Studio tables](v6/results/tables.md) |
| What changes on a close crop? | [Portrait weights](v6/results/portrait_weights.json) | [Portrait study](v6/results/portrait_study.json) |
| Can the lower outline help? | [Lower-outline weights](v6/results/lower_weights.json) | [View study](v6/results/angles_study.json) |
| Can one visit calibrate another? | [Measured baseline](v6/calibration.py) | [Same-recording control](v6/results/calibration.json) |
| Can we learn shape without body-fat labels? | [Shape projection](v7/results/silhouette_weights.json) | [BodyM evaluation](v7/results/silhouette_study.json) |
| Does the hybrid improve BIA prediction? | [Hybrid weights](v7/results/hybrid_weights.json) | [Paired study](v7/results/study.json) |

This is an exploratory research release. It includes no participant records, photographs, galleries, training datasets or third-party detector binaries. Use the model for noncommercial scientific research. Please cite this repository by its commit and credit the [original data providers](SOURCES.md).
