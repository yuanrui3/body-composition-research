# v14 analysis plan

Specified before computing v14 errors. This development experiment reuses the studio adults from earlier versions. The target is same-visit Tanita MC-980 bioimpedance body fat in percent. Use the original five participant folds in paired3 order, assigned before any support checks. Keep all views and augmentations of one adult together.

## Question and primary decision

Does adding the six v13 pose-normalized 3D torso and hip features to supplied age, sex, height and weight lower mean absolute error (MAE) in women versus **both** the established records model and the original full-frame v10 image model? Use every woman with a supported v10 prediction. Keep the same adults for all three estimators, including new model predictions outside training ranges for this aggregate test. Require the upper limits of both paired 95% intervals to be below zero for a positive primary result. Check overall direction and the supported subset before considering any change in use. Leave the default unchanged during this study.

## Inputs and fitting

- Validate the original hashed workbooks and video cohort. Verify reference and recorded sex alignment, v6 records-only performance, v10 held-out scores and v13 reconstruction results. Use supplied records only. Exclude fat mass, measured circumferences, other body composition fields and IDs from all models.
- Use the v6 records design throughout. Derive BMI and squared BMI from weight and height and include recorded sex interactions with each continuous term. The v14 model appends six dimensionless v13 features to this same design. Use the legacy ridge implementation with an intercept, training-only standardization and penalty 0.03 times training size. Fit directly on all training adults. No outcome-based tuning or selection.
- Refit v10 with its original support rules. Fit v10 plus records and v10 plus records plus 3D as secondary comparisons. For each outer fold, train these regressions only on inner held-out v10 scores from the remaining four folds. Refit the direct models on that identical training subset as a control. Never filter training by the global list of v10 test successes.
- Score the direct models on all 106 adults as well. Separately score the subset of v10 adults where the records and 3D plus records models both pass their training feature and output range checks. Report coverage for each. Individual research estimates require these checks.

## Other checks

Compare with shape alone, the four raw inputs with and without shape, separate fits by recorded sex, and records augmented by frontal widths or binned front and side shape. These are diagnostic checks. For direct models repeat training on 50 deterministic alternative fivefold partitions, holding the primary evaluation membership fixed for the matched sensitivity only. The full 106 comparison is independent of v10 selection.

Report bias (prediction minus reference), MAE, RMSE, paired differences in absolute error, counts improved and worsened, and women-minus-men differences. Use 4,000 adult bootstrap resamples with predictions fixed. Negative loss differences favor the first model. These intervals omit training and model selection uncertainty. Report split sensitivity separately. Suppress scores below 15 adults. Treat groups below 40 as descriptive. This study cannot establish DXA accuracy, field performance or within-person tracking.

As a sensitivity check specified during video processing, refit both direct models in 1,000 paired resamples of adults. Resample within each original fold and recorded sex, retaining every copy of an adult in the original fold. Hold v10 membership fixed and report the resampled changes against records alone on both panels. This describes sensitivity to who was sampled. It does not change the primary decision or refit v10.

## Post hoc check of fold sensitivity

The original assignment and the 50 prespecified alternatives disagreed about the sign of the 3D increment. Independently reproduce the full-cohort records and 3D results for both using the v6 fusion implementation. Then check the full 106 adults with leave-one-adult-out prediction and 1,000 additional fivefold assignments using the legacy identifier hash scheme. Include the simpler binned shape as a diagnostic. For each adult, average their changes in absolute error across assignments before resampling adults. Do not treat repeated predictions as independent people. Retain the original primary decision.
