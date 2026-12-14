# Body composition from torso geometry

How much does a second view help when predicting body-fat readings from a photograph? This repository contains the v6 and v7 research models, fitted parameters, validation code and aggregate results. Both models predict readings on the Tanita MC-980 bioelectrical impedance analysis (BIA) scale.

**Averaging repeated views helped a little. Adding learned silhouette features showed no clear advantage over the portrait baseline.** Both approaches tended to overestimate lower BIA readings and underestimate higher ones. The models lack independent validation on everyday photos, longitudinal changes and DXA measurements.

[Scientific report](RESULTS.md) · [Model card](MODEL_CARD.md) · [Reproduction guide](REPRODUCE.md) · [Data sources and terms](SOURCES.md)

## Results at a glance

We kept all images of each adult together in five-fold cross-validation. These are mean absolute errors in percentage points on the same 841 supported portrait crops from 97 of 106 adults. A session consists of frames from a single recording. Each adult contributes equally.

| Model | One random view | Mean of two | Mean of all views | Highest BIA third, signed session error |
|---|---:|---:|---:|---:|
| v6 portrait | 3.867 | 3.768 | 3.715 | −4.60 |
| v7 hybrid | 3.817 | 3.736 | 3.670 | −4.30 |

The paired 95% interval for the difference in session error, v7 minus v6, was **−0.184 to +0.095 points**. A small gap between two predictions can coexist with a large error against the reference. See [all comparisons](RESULTS.md) for the effects of frame selection, video pooling, recorded measurements and changes in framing.

## Quick start

Use Python 3.12 and a dedicated environment. The CPU detector rebuild uses the installed MediaPipe wheel. FFmpeg and ffprobe are needed for videos and the full v6 tests. After installing dependencies, inference runs offline. No training data are required.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B v6/make_onnx.py
python -B v7/run.py --help
sh test_v7.sh
sh test_v6.sh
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
