# v13 analysis plan

Written before evaluating v13 body-fat errors on the previously studied studio cohort. This is a development study. All comparisons reuse the original five folds, with adults ordered by the paired3 hash before any screening.

## Primary outcome

Compare the mean absolute error against Tanita MC-980 BIA for the full-frame v10 hip and thigh estimator with and without one added 3D shape correction in **all women supported by v10**. Prediction changes are v13 minus v10. Treat a negative change with an upper paired 95% confidence limit below zero as evidence of a gain here. Require the corrected subset and overall estimate to point toward improvement before recommending a change. Report counts, MAE, bias, RMSE, paired changes, the subset actually updated and the woman-minus-man difference in error changes. Sex is used only in evaluation. No sex-specific fitting, demographic inference or selection by reference error.

## Reconstruction

Use only the existing 106 adult recordings and local pose model. Sample unique frames at 2 Hz. Share the v10 shoulder-to-hip alignment. Take widths of the central foreground at 0.40 through 1.20 shoulder-to-hip lengths in steps of 0.10. Prefer edges separated from arms by a gap or a validated v6 or v10 seam. Downweight unresolved edges. These are clothed outlines. No skin or body composition is inferred under clothing.

For each frame recover the lateral direction of each section from the model's shoulder and hip vectors in three dimensions, orthogonalized to the spine. Correct apparent length for spine tilt. Fit the two diameters of each ellipse jointly across multiple angles under weak perspective, suppressing outliers. Require frontal and side coverage. Connect the sections in a common upright pose. Use six fixed descriptors of the resulting solid: waist and hip circumference, their ratio, waist and hip depth-to-width ratios and integrated trunk volume. All lengths are in torso units. The waist proxy averages sections 0.60–0.80 and the hip proxy averages 1.10–1.20. No subject-specific camera parameters or measured girths enter the fit.

## Validation and controls

* Reproduce the published v10 full-session errors and v12 direct-side correction. Within each outer training fold, fit each additive correction on inner held-out v10 residuals, using train-only standardized ridge with 0.30 penalty per adult and no intercept. Require at least 40 training adults. Revert to v10 if a shape, fit, training range or output check fails. Preserve v10 abstentions. No comparison drops an adult because the added correction failed.
* Compare continuous pose normalization with front and side bins without tilt correction, a fit using raw outer edges without arm handling, and a frontal-width control. Use the same outer folds and report effective coverage. These are secondary diagnostics.
* Fit a separate model to measured waist/height and hip/height from the same people. Compare held-out errors at equal coverage against frontal widths and binned sections. Also check the raw waist/hip proxy without fitting. These measurements are validation targets only.
* Reserve the last usable near-side frame. Reconstruct using remaining frames and compare the projection error at the held pose with a binned fit on the same frames. Require common evaluation bands and adult support. Check exact synthetic geometries, angle degeneracy, scale, roll, reflection, limb interference and missing observations.
* Use 4,000 paired adult resamples with predictions fixed. Report unadjusted exploratory intervals, prior cohort reuse and limitations. No claim of independently validated accuracy or DXA measurement.

## Post hoc model comparison

After observing that the 3D correction did not improve the women's primary outcome, test whether the correction method explains the result. Fit standalone ridge models using six shape descriptors or all 18 diameters. Include a second-stage regression on cross-fitted v10 scores, alone and with the six descriptors. Use a common set of training adults with inner held-out v10 scores in each outer fold. Keep every v10-supported test adult and include out-of-range research predictions in this stress test. Use a fixed 0.03 penalty per adult from the earlier silhouette benchmark and no additional model selection. None of these fits are exported for individual use.
