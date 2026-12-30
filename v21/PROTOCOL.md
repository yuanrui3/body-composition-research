# V21 protocol

Lock the primary comparison before examining new outcomes. Use the v20 people, timestamps, detectors, 4K RGB regions, pairing term and five participant folds. Exclude all field photos and all Finnish panels from training, selection and threshold fitting. Only BIA from the training people is used to fit a regression. No opinions enter training.

## Domain generalization

1. For each eligible person, take the first common v20 frame and the existing separate upper crop. Verify every original embedding against v20. Transform the masked aligned input patches in five fixed ways. Use dim JPEG, rotation with translation and zoom, grayscale with sharpening, a partial rectangular obstruction, and resolution reduction. These do not model real garment changes. Reserve a shifted, warm, side-lit gamma transform strictly for testing.
2. Learn a separate projection for each of the six regions and the partial upper crop. On training people only, stack differences from their respective original embeddings. Compute the top 24 right singular vectors of the uncentered difference matrix. Remove 90% of the component along this subspace from each embedding, then normalize to unit length. Fit one supervised training row per person using v20's loss on the transformed mean of their actual frames. For the full model, average the transformed views. Never count transformations as extra captures.
3. Appearance support uses minimum training cosine similarity to its normalized centroid. Use the projected original training centroids for the primary check. Separately report a less restrictive diagnostic in which any of the five training style centroids can provide support using its own minimum. Never promote this diagnostic to the main result. Preserve the v20 full model training range and two-capture requirement. Do not change cutoffs in response to field outcomes.

## Comparisons

* Report coverage, paired clean MAE and bias against v20 on the same people. Include women and women below 20% BIA. Repeat raw one-frame diagnostic error and absolute output drift on paired held-out transformations. Keep the upper model separate. Resample people 4,000 times with fixed predictions.
* Re-run v20 geometry for the 299 ARA crops and compare appearance support at original and 97% sizes with the same upper anchor. No body-fat scoring on ARA. Repeat the source-classification check after projection and report the two existing stress tests. Coverage and source separability cannot establish field accuracy.
* Keep the same six Finnish panels as v20 with four cropping variants each. Compare raw one-photo outputs, stability and direction across stages. Count failed views. Never use repeated crops as new views or compare to invented individual references.
* Keep v21 offline. This is a repeated development cohort with one BIA reference per studio participant. The field samples have been inspected in previous experiments and are not an independent validation cohort.
