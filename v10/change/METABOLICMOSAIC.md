# MetabolicMosaic • Offline paired-visit study

**For review by the data holder.** This package contains code and a frozen research model only. It confers no dataset access or permission. No MetabolicMosaic images or DXA results have been evaluated. The study can run entirely at the approved site with locally installed dependencies.

## Question and cohort

Does matching the camera height and pose across visits improve the estimation of **change** in whole-body fat percentage? This is a new test of a v6 estimator trained against studio bioimpedance. It is independent of Google's PhotoScan estimator.

The [collection methods](https://arxiv.org/html/2603.27017v2#S4.SS4.SSS1) describe two camera heights and two poses. [Table S1](https://arxiv.org/html/2603.27017v2) reports 63 people with both visits in the insulin-resistance analysis. Table S2 reports levels across setups. Neither count establishes how many paired photo panels will pass v6. Include all independent consenting adults with two dated, paired DXA visits and permission for this analysis, regardless of wearable, laboratory or impedance completeness. No identity, sex or other metadata is inferred from photographs.

Use only preselected, label-free frontal photos. Check for swapped front and side images. If masking is needed, preserve the body outline and document masking. Keep the capture device, lens, framing, lighting and clothing consistent where feasible. Exclude no participant based on how their DXA value changed. Before reviewing labels, fix a participant-level development/test split and the rule for selecting one original capture per setup. Do not change the panel or split after looking at results.

## Local inputs

Use local relative paths under the photo manifest's directory. Record one row for each setup, including missing views as a single dash. Repeat these four rows at both visits for each adult. Keep a consistent pseudonym across visits. Use the actual recorded sex if allowed, otherwise use `unknown`. The sample is fictional.

~~~csv
person_id,visit_id,photo_date,split,recorded_sex,height_code,pose_code,image
p001,start,2025-01-10,development,unknown,floor,a,photos/01.png
p001,start,2025-01-10,development,unknown,floor,relaxed,photos/02.png
p001,start,2025-01-10,development,unknown,table,a,photos/03.png
p001,start,2025-01-10,development,unknown,table,relaxed,photos/04.png
~~~

Supply a separate reference file for the second stage. Use one whole-body DXA percentage per visit, the same scanner and protocol throughout and the exact same day as the photos. If the site uses de-identified dates, preserve order, day matching and intervals by applying the same shift within each participant. Confirm all three flags only after verification. Include every visit even if a photo later fails. Both `development` and `test` participants are required.

~~~csv
person_id,visit_id,test_date,method,device,reference_pct,adult,permitted,matched
p001,start,2025-01-10,DXA,scanner_a,23.4,yes,yes,yes
p001,end,2025-08-08,DXA,scanner_a,22.1,yes,yes,yes
~~~

## Run in an approved offline environment

Use Python 3.12 with the versions in `requirements.txt`. From the package root, verify the files, rebuild the detector from the installed MediaPipe wheel, and run synthetic checks. No participant files are needed for this step. The checks use simulated pixel codes and known offsets.

~~~sh
umask 077
shasum -a 256 -c SHA256SUMS
python3 -B v6/make_onnx.py
python3 -B v10/change/test_mosaic.py
~~~

Screen images before accessing DXA outcomes. Keep the result private and archive its selection digest before unblinding. The screen checks each setup at both visits, rejects repeated or mirrored photos and reports how many people have usable complete panels. It never opens a DXA file. Use `--confirm-paired` only when the site's permissions and visit pairing have been verified.

~~~sh
python3 -B v10/change/mosaic.py private/photos.csv --confirm-paired --screen > private/screen.json
~~~

When there is at least one usable development panel and 40 test panels, run the second stage with the previously recorded digest. Below 40 retained test adults the evaluator reports coverage only. Missing or unsupported images remain in the denominator. Freeze the development rule before opening the test data. Small subgroups, including women, may not reach the threshold.

~~~sh
DIGEST=$(python3 -c 'import json; print(json.load(open("private/screen.json"))["selection_sha256"])')
python3 -B v10/change/mosaic.py private/photos.csv --confirm-paired \
  --references private/references.csv --expect-sha256 "$DIGEST" > private/results.json
~~~

## Interpretation and privacy

At each visit choose two of the four setups with equal weights. The matched arm averages the two within-setup changes. Six matched subsets and 30 ordered pairs of different subsets are evaluated for each test adult. Unmatched sets can overlap by one setup. Every comparison uses the same test adults. The best single setup is selected by lowest development change error. The other simple baseline predicts no change.

The endpoint is absolute error in change relative to follow-up DXA minus baseline DXA, in percentage points. Average errors over trials within each person before comparing adults. Report paired differences and intervals from 4,000 adult resamples. Drop the multiple-photo advantage claim unless both the best single setup and no-change baseline have higher mean errors. Report uncertainty even for a win. The comparison with unmatched sets isolates the effect of consistent setup.

Share only permitted, disclosure-reviewed aggregate counts, mean errors and paired intervals. Suppress small cells as required by the site. Keep all photos, manifests, dates, selection hashes and individual results local. This package contains no network submission step.
