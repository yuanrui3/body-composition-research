# Does matching the setup improve estimates of change?

**Real change remains untested.** The local studio data contain a single measured bioimpedance (BIA) visit per adult. NHANES has DXA measurements without linked photos. The other local image collections lack two independently dated photo visits with same-visit DXA. No longitudinal DXA error or benefit is available.

We ran a [framing control](framing.json) and prepared a separate [two-visit DXA test](change.py). All measurements below are in body-fat percentage points. The estimators, endpoints and limitations differ.

The [MetabolicMosaic guide](METABOLICMOSAIC.md) fixes the four frontal setups and adds a blinded check of photo coverage before opening DXA outcomes. For approved site evaluation, build the offline code and weight package from the project root with `python3 -B v10/change/pack_site.py /path/to/new-evaluation.zip`. It includes no participant files. No MetabolicMosaic access or measured results are implied.

## What we could measure in one recording

We used the same early and late frame times to compare staying with the original framing against switching between the full frame and a centered portrait crop. We reran the original v6 participant-disjoint fits on all 106 studio adults. The result reproduced the [earlier calibration analysis](../../v6/results/calibration.json), including the 63 adults with enough full frames for a four-photo comparison. Within that earlier subset a single frame drifted by 1.36 points on average and four by 0.71.

The new comparison requires at least four distinct frame times passing v6 in **both** framings. The earliest two form the first pool and the latest two form the second. Using both frames at each end, we averaged absolute shifts over full → full and crop → crop for consistent framing and full → crop and crop → full for switched framing. Each single-frame control averages absolute shifts across all four possible early and late choices from the same pools. We never count the two framings of the same instant as separate photos.

| Recorded group | Eligible / offered | Single, consistent | Single, switched | Two, consistent | Two, switched | Two consistent minus two switched [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| All | 70 / 106 | 1.56 | 1.85 | 1.05 | 1.40 | −0.35 [−0.47, −0.24] |
| Women | 42 / 51 | 1.73 | 1.88 | 1.15 | 1.38 | −0.23 [−0.35, −0.13] |
| Men | 28 / 55 | 1.31 | 1.80 | 0.89 | 1.43 | −0.54 [−0.77, −0.33] |

Among women, a second frame with consistent framing reduced average absolute drift by 0.58 points [0.39, 0.79]. Intervals resample adults 4,000 times conditional on the original held-out predictions. Eligibility differed by recorded sex and these descriptive comparisons reuse a small cohort.

This control changes the **crop** while retaining the same camera and recording. It cannot test changing camera height or pose independently. A zero-change forecast has exactly zero loss against a single repeated reference by construction. None of these numbers establishes whether the method detects real changes.

## How the longitudinal test works

Follow the [fixed plan](PROTOCOL.md). The runner checks the local v6 portrait weights and both pose assets by SHA-256. It uses the five-size quality checks and the unrounded supported scores of the original BIA-trained portrait model. It does no fitting or personal baseline adjustment. All photos are scored before any DXA labels are read. No age, sex or identity is inferred.

1. Use one preselected photo per camera-height and pose combination at each of two visits. Record viewing angle and framing in the setup codes too if they vary. For each participant, compute measured DXA change as follow-up minus baseline using whole-body percentages from the same scanner and protocol.
2. Let the fixed photo budget be *k* per visit, default two. Evaluate every size-*k* subset of the same complete setup panel. For matched sets, subtract photo scores within each setup, then average those differences with equal weights. A stable additive setup offset cancels. Clothing changes, lighting, postural changes and setup effects that vary by visit may remain.
3. For the unmatched control, average *k* photos at each visit using every ordered pair of **different** size-*k* subsets. Subsets can overlap, but at least one setup must change. This keeps the marginal setup frequencies and photo counts identical. Simply permuting the same equal-weight set would leave the mean unchanged. To run all arms the panel must have at least *k* + 1 distinct setups.
4. Select a single matched setup by lowest DXA change MAE among separate development adults, breaking ties by sorted height and pose codes. Freeze this setup for all test adults. The second simple baseline predicts zero change.
5. Compute absolute error against measured DXA change **before** averaging across setup choices. Give every test adult one vote. Evaluate all four methods on the exact same people and report the full denominator. A complete panel is required so that missing or unsupported views cannot favor any arm. This restricts generalization to adults who pass all checks.
6. Report paired differences in mean absolute error (MAE) with 4,000 adult bootstrap resamples. Negative differences favor matching. The intervals condition on the selected single setup, model and participants' fixed predictions. Below 40 retained adults the test reports counts only. Secondary groups use recorded sex when supplied. A multi-photo advantage requires lower MAE against both single matched and no change. A point-estimate win with either interval crossing zero remains uncertain. Compare matched with unmatched separately to isolate the setup effect.

The synthetic tests confirm that switching from −1 to +1 offsets can create two points of apparent change, whereas matching gives zero. They also check a real nonzero simulated change and compare the optimized unmatched calculation with direct enumeration.

## Local inputs and commands

Only use independent, permitted adult data excluded from model training. Freeze the photo selection, one development/test split per person, setup definitions and budget before viewing outcome values. Use pseudonyms and a local ignored input directory. Exclude visible measurement labels, edited duplicates and contact sheets. If more than one photo is available for a setup, choose one by a fixed rule such as the earliest capture, independent of outcomes. Preserve every candidate adult with paired DXA in the denominators.

`photos.csv` must start with the exact header below. The fictional rows illustrate one participant. Include both development and test participants in the actual file. Each setup is the pair of lowercase protocol codes in the two columns before the image path. Use consistent codes across people and visits. Use `female`, `male` or `unknown` only from supplied labels. A dash records a missing photo. A setup absent from one visit also counts as missing. Missing views and unsupported v6 scores are reported separately.

~~~csv
person_id,visit_id,photo_date,split,recorded_sex,height_code,pose_code,image
p001,v1,2025-03-05,development,unknown,low,front,photos/01.png
p001,v1,2025-03-05,development,unknown,mid,front,photos/02.png
p001,v1,2025-03-05,development,unknown,high,front,photos/03.png
p001,v2,2025-10-07,development,unknown,low,front,photos/04.png
p001,v2,2025-10-07,development,unknown,mid,front,photos/05.png
p001,v2,2025-10-07,development,unknown,high,front,photos/06.png
~~~

`references.csv` uses the [v9 reference format](../../v9/external.md) with DXA required throughout. Use one scanner and protocol per run. The example percentages below are fictitious.

~~~csv
person_id,visit_id,test_date,method,device,reference_pct,adult,permitted,matched
p001,v1,2025-03-05,DXA,scanner_a,23.4,yes,yes,yes
p001,v2,2025-10-07,DXA,scanner_a,22.1,yes,yes,yes
~~~

From the project root in the [project environment](../../README.md#quick-start), run the freeze first. Save the returned selection digest privately and set `DIGEST` to it for the second command. For a four-photo check, preselect five or more distinct setups and use `--photos 4` in both steps.

~~~sh
P="${BODY_PYTHON:-python3}"
"$P" -B v10/change/change.py private_cache/photos.csv --confirm-paired --photos 2 --freeze
"$P" -B v10/change/change.py private_cache/photos.csv --confirm-paired --photos 2 \
  --references private_cache/references.csv --expect-sha256 "$DIGEST"
~~~

The digest binds the manifest grouping, dates, splits, setup panel, recorded groups, budget, model identifiers and decoded pixels. It cannot verify timing, identities, authorization or label provenance. Exact duplicate and mirrored pixels are rejected across both splits. Recompression and alternate crops may evade duplicate detection. The output contains aggregate counts and results, a selection digest and the selected protocol codes. Use no personal information in those codes.

To reproduce the separate framing negative control and run the tests with the same interpreter, use the [studio archive and workbooks](../../REPRODUCE.md#rebuild-the-studio-experiments). The control extracts the v10 frame descriptors and uses only their original v6 portrait features.

~~~sh
STUDIO=/private/path/to/studio
"$P" -B v10/change/framing.py "$STUDIO" --jobs 4 --out /private/path/to/framing.json
"$P" -B -m unittest v10.change.test_change
~~~
