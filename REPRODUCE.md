# Reproducing the studies

## Test the software without participant data

Follow the [quick start](README.md#quick-start) in an isolated Python 3.12 environment. The [detector notes](v6/pose_rebuild.md) give exact source and output digests. Use the pinned dependencies and a MediaPipe wheel that contains the expected model assets. FFmpeg and ffprobe must be on the executable path for video work. The optional face diagnostic can use a local OpenCV LBP XML file via `FACE_LBP_XML`. The corresponding test skips when the file is absent. The research estimators do not need that XML.

The test runners use synthetic data and published aggregates. They check fold isolation, feature and weight compatibility, rejection behavior, repeated-view pooling and report consistency. They do not retrain from the raw cohort. To verify the distributed files from the repository root, run `shasum -a 256 -c SHA256SUMS` or `sha256sum -c SHA256SUMS`.

## Rebuild the studio experiments

Use the [original sources](SOURCES.md) under their research terms. Keep all original and temporary data in private storage. The three files in the studio directory must be the original bytes, with the original names.

| File | Source |
|---|---|
| `Movement_NoFace.rar` | Zenodo video archive |
| `Target descriptives.xlsx` | Zenodo target descriptions |
| `Dataset_physical-fitness.xlsx` | OSF physical fitness project |

Use bsdtar with RAR5 support. Allow about 12 GB of temporary space for a studio run. The programs verify the archive or workbook fingerprints before processing. Each command below processes the linked cohort again. The programs use temporary extraction and may take several minutes. Use a new output directory for each experiment. Run the examples from the repository root and replace paths with your own directories.

~~~sh
umask 077
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
STUDIO=/private/path/to/studio
OUT=/private/path/to/new-results
mkdir -p "$OUT"
python -B v6/validate.py "$STUDIO" --out "$OUT/studio" --jobs 2
python -B v6/portrait_study.py "$STUDIO" --out "$OUT/portrait" --jobs 2
python -B v6/angles_study.py "$STUDIO" --out "$OUT/views" --jobs 2
python -B v6/calibration_study.py "$STUDIO" --out "$OUT/calibration" --jobs 2
python -B v7/study.py "$STUDIO" --out "$OUT/hybrid" --jobs 2
~~~

The last command uses the included silhouette projection. It rebuilds v6 portrait coefficients for the same 1,618 observations and checks the result against the distributed comparator before evaluating v7. A full study should find 106 matched adults, 3,476 sampled frames and 922 primary frames. Check [v7/results/study.json](v7/results/study.json) under `conditions.crop.common_support` for the paired 97-adult comparison. The `all_measurable` section precedes range checks. The aggregate scores are out-of-fold estimates. Running the final weights on training participants would evaluate a different procedure.

The main BIA regression uses participant-balanced ridge regression on standardized features. v7 compares ridge strengths 0.01, 0.03, 0.10 and 0.30 and penalties on within-person variation of 0, 0.5 and 2. The five outer person folds evaluate the model selected by four inner folds. Hardware, floating point libraries and video decoders can affect numerical output. A different crop, decoder or selection policy can change eligibility. Treat a changed sample count as a distinct run.

## Refit the silhouette projection

Obtain the complete BodyM train, testA and testB directories from the provider. Each split should contain `mask/`, `mask_left/`, `subject_to_photo_map.csv`, `hwg_metadata.csv` and `measurements.csv`. Indexing hashes all files to reproduce the original listing. The learner reads only the masks and mapping. The index contains private file keys and stays with your dataset. Use `--check` to verify the inputs without writing indices.

~~~sh
BODYM=/private/path/to/bodym
python -B index_bodym.py "$BODYM"
python -B v7/silhouette.py --source "$BODYM" --jobs 4 --out "$OUT/shape"
python -B v7/study.py "$STUDIO" --encoder "$OUT/shape/silhouette_weights.json" --jobs 2 --out "$OUT/refit"
~~~

The original model learns four expected side widths from 24 bands. The training loss weights each person equally and adds a ridge penalty of 0.03 and a within-person prediction variance penalty of 0.5. The projection and BIA fit are separate stages. The included v7 inference code checks the digests of its specific encoder and v6 comparator. Keep refits separate for scientific comparison.

## Additional diagnostics

For the optional ARA coverage study, use an existing copy of the Parquet file from the [pinned revision](https://huggingface.co/datasets/MasterMIARFID/gold_label_male_torso_dataset/commit/331ad1572ebadca22f02f90f93453b5592292c29) and an environment with PyArrow. The importer reads only the image column. Keep its output local. The partial study writes an aggregate report to `v7/results/partial.json`, so run it in a separate checkout if comparing with the published file.

~~~sh
python -B v6/dataset_torso.py samples/external/ara --source /private/path/to/train-00000-of-00001.parquet
python -B v7/partial.py
~~~

The field stress study and the Health&Gait records-only transfer study have separate entry points.

~~~sh
python -B v6/field_study.py "$STUDIO" --out "$OUT/field.json" --jobs 2
python -B v6/records_transfer.py "$STUDIO" /private/path/to/patients_measures.csv --out "$OUT/records.json"
~~~

The public tree omits personal demonstrations, participant-level troubleshooting files and tests tied to them. Keep those materials out of commits and issues.

## Follow-up experiments

Run `sh test_v8.sh`, `sh test_v9.sh`, `sh test_v10.sh` and `sh test_v11.sh` from the repository root. The v11 script includes the recorded-group and NHANES checks. Run `sh test_v12.sh`, `sh test_v13.sh` and `sh test_v14.sh` for the paired-view, shape and records studies. These checks run without raw study inputs. Use the existing pinned Python environment. Regenerating charts additionally uses Matplotlib (tested with 3.11.2). The published charts are included.

Use an isolated copy for reruns. Some scripts update their aggregate reports in place. Verify the original hashes before comparing results. Keep working files under ignored directories or outside the repository. Set `STUDIO` as above and supply only the datasets required by the selected experiment.

| Study | Inputs and instructions |
|---|---|
| [v8 calibration](v8/README.md#reliability-and-reproduction) | Studio files and the indexed BodyM splits described above. |
| [v9 partial torsos](v9/README.md) | Studio files. The optional ARA coverage audit uses only the image column. |
| [v10 hips and thighs](v10/README.md#reproduce-the-study) | Studio files. The optional geometry check uses ARA and six permitted UniData demo pairs. |
| [Matched setup control](v10/change/README.md) | The framing control uses one studio visit. The separate paired-visit runner requires authorized photos and verified references at both visits. |
| [v11 partial photos](v11/upper/README.md#reproduce-offline) | Studio files and ARA images. The code replays the v7 participant folds directly. |
| [Walking studies](v11/walk/README.md#reproduce-offline) | Put Health&amp;Gait `patients_measures.csv` and `silhouettes.zip` in `samples/external/health/`. The direct transfer test also requires the studio files. |
| [Recorded-group audits](subgroups/README.md) | Use the same image cohorts and the [measurement study](subgroup_nhanes/README.md#limits-and-reproduction) for the survey analysis. |
| [v11 measurement simulation](v11/noise/README.md#reproduce-offline) | NHANES CSV files under `samples/nhanes/`, indexed BodyM splits and v8 fits. |
| [v12 front and side](v12/README.md#reproduce-offline) | Studio files and optional indexed BodyM masks. The UniData demonstration is summarized as aggregate counts only. |
| [v13 reconstruction](v13/README.md#reproduce-the-study-locally) | Studio files and the rebuilt pose model. Keep all reconstructed surfaces and observation caches private. |
| [v14 records and shape](v14/README.md#reproduce-locally) | Same studio files. Both comparisons can share one private observation cache generated by v13. |

The public version excludes the separate private case review and any individual predictions. The camera and measurement studies can be reproduced without those cases.

## V15 through v21

Run `sh test_v21.sh` from the repository root with the pinned environment. It tests the newer research code on synthetic inputs and checks the published aggregate comparisons and SVG. Two optional tests need a private v16 fit and a local v18 backbone. Use `python -B v21/summary.py` to regenerate the chart from the published numbers alone.

### Private refits

Use only authorized data in a private checkout. Follow the studio and BodyM setup above, including rebuilding the detector, setting `STUDIO` and `BODYM`, and indexing BodyM. The v18 exporter additionally needs PyTorch and torchvision with a compatible local `keypointrcnn_resnet50_fpn_coco-fc266e95.pth` checkpoint. Set `TORCH_PYTHON` to the interpreter with those packages and `CHECKPOINT` to that file. No model or participant data are fetched by the study commands.

Start in a fresh checkout so caches from a different run cannot be reused. The archived results have been rounded for publication. The new refit reports go under ignored rerun directories. Do not publish those directories, fitted parameters, captured inputs or individual results.

~~~sh
umask 077
export BODY_SOURCE="$STUDIO" BODYM
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B v15/studio_data.py "$STUDIO" --jobs 2
python -B v15/train.py
python -B v17/study17.py
"$TORCH_PYTHON" -B v18/export.py "$CHECKPOINT"
ln -s "$(cd "$STUDIO" && pwd)/Movement_NoFace.rar" rerun_v18/Movement_NoFace.rar
python -B v18/acquire.py "$STUDIO"
python -B v18/study18.py
python -B v19/extract.py "$STUDIO"
python -B v19/study19.py "$STUDIO"
python -B v20/replay.py
python -B v20/study20.py
~~~

The v16 appearance pilot used 15 separately selected private stills. Its methods and analysis code are included for inspection. Those inputs, the original gallery, the opinion collection tool and competition photo replay are excluded. The published JSON files report group summaries and omit some small subgroup breakdowns. The protocol files describe the original comparisons.

### Image-only field check and v21

Set `ARA_PARQUET` to the original, authorized ARA Parquet file. The image importer additionally requires PyArrow. It ignores the machine-generated body-fat labels. These commands use the same 299 images for both versions. The v21 script verifies the original features, fits projections from unlabeled training-fold differences and runs the regression locally. We used the CPU path for the reported results. No cluster account is needed.

~~~sh
python -B v6/dataset_torso.py samples/external/ara --source "$ARA_PARQUET"
python -B v20/partial20.py
python -B v20/stress20.py
python -B v20/coverage20.py
python -B v21/augment.py
python -B v21/recheck.py
python -B v21/data21.py
python -B v21/learn.py rerun_v21/differences.npy rerun_v21/cpu.npz
python -B v21/study21.py rerun_v21/cpu.npz rerun_v21/cpu
~~~

After authorized local fitting, `python -B v21/predict21.py --same-session first.jpg second.jpg` compares two models on distinct photographs of one consenting adult at one visit. The same-session flag records a user assertion. Software cannot establish consent or identity from pixels. Treat the result as an unvalidated research output.

## V22 through v26

Run `sh test_v26.sh` with the same BODY_PYTHON used above. These synthetic tests and report checks need no private files, network, parser or training checkpoints.

For an authorized refit, first complete the v21 CPU workflow above. Preserve the same studio input and participant order. Keep the environment variables from those steps. For v26, set BODY_PARSE_PYTHON to a second local interpreter with NumPy, Torch and Transformers. Set BODY_PARSE_CACHE to the snapshots directory for the [SegFormer clothing parser](https://huggingface.co/mattmdjaga/segformer_b2_clothes), with one snapshot containing config.json and model.safetensors. Parsing runs offline. The original comparison used Torch 2.5 and Transformers 4.35. The original archive and earlier embeddings must match. Replay writes private maps under rerun_v26.

~~~sh
umask 077
export BODY_SOURCE="$STUDIO" BODY_PARSE_PYTHON BODY_PARSE_CACHE
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B v22/study22.py
python -B v23/study23.py
python -B v24/study24.py
python -B v25/study25.py
python -B v25/without_thighs.py
python -B v26/replay26.py
python -B v26/study26.py
python -B v26/study26.py --outline
python -B v26/shared26.py
~~~

New fits and reports go into ignored rerun directories. Published JSON summaries are rounded and omit selected small prediction-defined subgroups. The second v26 fit tests a rule proposed after the first analysis. The shared-region check is exploratory. Private field replays and the local browser integration are outside this research release.

## V27

Run `sh test_v27.sh` from the project root with the existing Python environment. This checks synthetic region pooling, output tiers, paired intervals, imports and consistency of the published aggregates. It requires no participant data, parser checkpoint or network access.

For an authorized refit, complete the v21 CPU workflow, the image-only ARA extraction and the v22 through v26 steps above, including the outline run. Use the same environment variables and archive. The v26 appearance probe needs the offline parser. The v27 model uses local pose, mask and RGB features. Run these commands in a private checkout.

~~~sh
umask 077
export BODY_SOURCE="$STUDIO" BODY_PARSE_PYTHON BODY_PARSE_CACHE
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B v27/baseline.py
python -B v27/extract27.py --field
python -B v27/extract27.py
python -B v27/resolution.py
python -B v27/study27.py --initial
python -B v27/study27.py
python -B v27/compare27.py
python -B v27/summary27.py > rerun_v27/summary.json
diff -u v27/results.json rerun_v27/summary.json
~~~

The 960 × 540 replays use the earlier timestamps. Reuse caches only when all inputs and preprocessing match. The comparison verifies v26 held-out scores before reevaluating the smaller frames. The last two commands compare rounded results. Numerical differences across environments can affect threshold decisions. All new intermediate files and detailed reports stay under the ignored `rerun_v27/` directory. Keep that directory private.

## V28 and v29

Run `sh test_v29.sh` for synthetic checks and aggregate consistency tests. To refit privately, complete the v27 instructions and keep the same environment and source permissions. Use a fresh private checkout with the earlier caches. The second rendering and extended playback studies stream the authorized archive. Reuse of eligible timestamps does not require exporting original frames.

~~~sh
umask 077
python -B v28/extract28.py
python -B v28/extract28.py --field
python -B v28/references28.py
python -B v28/study28.py
python -B v28/field28.py
python -B v28/frame_count28.py
python -B v28/scaling28.py
python -B v28/subsets28.py
python -B v29/extract29.py
python -B v29/study29.py
python -B v29/verify29.py
for version in v28 v29; do
    python -B v29/summary29.py "$version" > "rerun_$version/summary.json"
    diff -u "$version/results.json" "rerun_$version/summary.json"
done
~~~

The last commands compare rounded summaries. Every participant-level output, feature cache and fitted parameter file stays in the ignored working directories. The release only includes aggregate studies and research implementations. It excludes personal media, browser integration and individual predictions.

## V30 to v33

Run `sh test_v33.sh` with the environment from Quick start. The smoke tests use synthetic inputs and aggregate statistics. The release includes the v30 correction, v31 appearance and geometry regression, v32 pooling, v33 residual model, paired statistics and selected results. All external inputs must be supplied locally. No command sends images to a provider.

For a new authorized study, split by person before fitting. Fit the local models on training adults. Use inner participant folds to generate held-out local predictions for calibration. Pass training-only local estimates, independent direct estimates, six-column visual ratings, targets and the training lean mask to `v33/model33.py` via `fit`. Use `predict` on the separate test fold. Repeat separately for each budget. [Methods](v33/METHODS.md) describe the original experiment. The public package omits participant-level inputs and model weights, so exact refitting requires separately authorized data and new provider observations. Provider versions and ratings can vary.
