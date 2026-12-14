# Independent photo evaluation

Use [external.py](external.py) for an external test of the frozen v8 recalibrated joint model and v9. It never refits the model or calibrates to the people in this test. This is an evaluation tool. The synthetic tests establish that the checks work. They provide no evidence of body-fat accuracy.

## Before evaluating

Use a private local directory outside source control. Keep the participants, media, manifests, selection digest and reports private. The reviewer must verify all of the following.

- Each person was an adult at the visit. Their images and measurements are permitted for this use. They did not contribute to training, calibration, threshold tuning, feature design or model selection. Assign one stable pseudonym to a person across visits.
- The cited number is a measured total body-fat percentage, tied to that exact person and visit. Record the test method, instrument and calendar date. A publication or upload date cannot substitute for the test or image capture date. Keep unverified cases in a separate screening log, including why they are pending.
- Select the views by a fixed rule, without seeing reference values or predictions. Use independent images of the same adult at the same visit and framing. Exclude visible measurement readouts, overlays, comparison panels and archive inserts. Transforms or repeated decodes of a photo are not additional views.
- Retain every verified visit in the selection, including singletons and technically difficult images. Record the screening denominator separately. The script can only count the visits supplied to it.

No algorithm in this tool authenticates a scan, identifies a person, determines age or establishes media rights. A public link alone is insufficient. Keep the model files fixed throughout.

## Two private UTF-8 files

Fictional example for `images.csv`, with one row per still and paths relative to this file's directory. Choose `crop` or `full` once per visit. Keep the assigned person and visit codes consistent. Use 1–64 ASCII letters, digits, underscores or hyphens, starting with a letter or digit. Codes ignore case.

~~~csv
person_id,visit_id,photo_date,framing,image
p01,v1,2025-06-10,crop,photos/a.png
p01,v1,2025-06-10,crop,photos/b.png
p01,v1,2025-06-10,crop,photos/c.png
p01,v2,2025-09-12,crop,photos/d.png
~~~

Fictional example for `references.csv`, with one row per person and visit. The three final columns confirm adult status, permitted use and a verified image-to-reference match. These declarations apply to every photo in the visit.

~~~csv
person_id,visit_id,test_date,method,device,reference_pct,adult,permitted,matched
p01,v1,2025-06-10,BIA,device_a,24.7,yes,yes,yes
p01,v2,2025-09-12,BIA,device_a,23.2,yes,yes,yes
~~~

Use one reference protocol per visit chosen in advance. Supported method codes are `BIA`, `DXA`, `BOD_POD`, `HYDROSTATIC` and `CONSUMER_SCALE`. Use different nonidentifying instrument codes for different devices or protocols. Instrument codes follow the ID rules up to 48 characters and appear in the aggregate report. A second method on the same visit adds no independent person. Reserve other measurements for separate sensitivity analyses. Never pool them with the studio Tanita BIA target.

## Offline procedure

Set `P` to the existing pose interpreter. The optional first step checks the decoded selection independently of the references. Record its `selection_sha256` before unblinding and pass it to the second command in place of `DIGEST`. Omit the entire `--expect-sha256 DIGEST` argument if no prior digest is available. In that case the output marks the selection as unchecked against a previous freeze.

~~~sh
P="${BODY_PYTHON:-python3}"
"$P" -B v9/external.py private_cache/images.csv --freeze
"$P" -B v9/external.py private_cache/images.csv private_cache/references.csv --confirm-paired --expect-sha256 DIGEST
(cd v9 && "$P" -B -m unittest external_tests)
~~~

The digest binds ordered visits, their person IDs, dates, framing and decoded RGB inputs. A digest cannot prove when a selection was made. The tool rejects conflicting metadata within a visit, unmatched labels or dates, repeated files, duplicate decoded pixels and exact horizontal reflections across the entire selection. Recompression or cropping can defeat pixel checks. If a file or declaration fails validation, the run stops without a partial result. Correct the input instead of silently excluding the case.

## Reading the aggregate report

Each method, device and framing gets its own stratum. Counts retain singletons, ambiguous detections and sessions where neither, either or both models qualify. Counts with no events may be absent. The two support summaries use each model's own denominator. Compare only the `paired` result for visits with both scores. The secondary `paired_supplemented` panel further requires a contributing auxiliary view. It may describe an easier or harder subset.

This evaluator computes the frozen experimental correction internally for aggregate testing. It exports no individual percentage, even when a visit passes every check. The separate photo command applies its studio evidence requirement before displaying any individual v9 value. The current v9 fit does not meet that display requirement.

For each adult, average the signed and absolute visit errors separately. Average those summaries across adults with equal weight. Bias is predicted minus measured body fat in percentage points. A negative paired change means lower mean absolute error for v9. The 95% interval resamples paired adult differences 4,000 times, conditional on the fitted models. The project reports only coverage below 40 distinct supported adults per panel. No individual estimate, date, file name or reference value is exported. A selected case series cannot establish accuracy for any particular individual or the general population.
