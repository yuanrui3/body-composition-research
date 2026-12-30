# V23 fixed comparison plan

Test whether predictions can vary less across same-visit frames while retaining distinctions between adults. The proposed muscularity explanation is unidentifiable without separate reference measurements. Test visual relationships between regions as proxies only. Do not use field media or measured-tail weighting in training.

## Design

Use the stored v21 original five person folds, six projected regional embeddings, up to four matched frames per adult, train-only projection, reference range and appearance test. Reproduce v21 and v22 out-of-fold results. Score every complete adult before gating, then compare on the fixed v21 accepted set. Count any new range failures separately. No model selection from test errors.

Regress BIA on the person mean using ridge (0.004, as in v21, omit ranking). Center at the training mean, scale blocks by training person-mean RMS and fit an unpenalized intercept. Give each person one vote. Test adding the average within-person variance of frame predictions to mean squared error with coefficient 1 versus 0. This penalizes inconsistency directly. No searches over hyperparameters.

* Primary candidate uses the six v21 blocks plus 15 pairwise regional cosines computed per frame and the consistency term. Give the extra block half the RMS of the base. Compare against the same model without the extra features, without consistency and without either.
* Test Claude's smaller baseline separately. Pool six regions into a mean embedding. Add eight training-only principal components of region-minus-mean features, with and without consistency. Linear contrasts reweight information already in the full v21 model.
* Compare each extra block under consistency against the six cached portrait geometry measures at the same timestamps and 99 shuffles of person-mean extra features within training folds. Leave frame deviations and held-out inputs unchanged. Report sex-specific errors.
* Assess the low measured tail in women using out-of-fold calibration slope and intercept, prediction-defined groups, and a null simulation. Randomly permute centered residuals among women, add to their predictions, reselect the synthetic BIA below 20% group 10,000 times and compare its mean signed error to the observed one. This diagnostic assumes exchangeable errors and cannot establish calibration.

## Decision

Require a paired 95% bootstrap MAE difference interval below zero versus v21 for promotion. Require no loss in coverage or worsening for women overall, women below 20% and other women. Require at least 10% lower average within-person frame SD and at least 95% retention of between-person SD versus v21. Compare held-out lighting/framing drift. Only credit an extra feature block if its paired interval versus its matched baseline is below zero and it beats geometry and at least 95% of shuffles. Report all failures. Bootstrap resamples people with fixed predictions. This is an exploratory development cohort. No field deployment.
