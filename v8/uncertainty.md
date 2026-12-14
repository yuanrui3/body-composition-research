# Bias correction and prediction intervals

The outcome is a Tanita bioimpedance reading in body-fat percentage points. Each row represents one adult in one framing. All frames and image sizes from an adult must stay in that adult's partition. No measured value from the person being evaluated enters their prediction.

## Training the correction

Use inner out-of-fold scores from at least 20 training adults. Let $p$ denote a raw score and $y$ the corresponding reference. Fit a line that maps the training mean score to the training mean reference. Its slope is

$$
b = \operatorname{clip}\left(1 + \frac{\operatorname{Cov}(p,y-p)}{\operatorname{Var}(p)+4},\ 0.5,\ 1.5\right).
$$

Covariance and variance use the population divisor. The penalty of four squared percentage points shrinks the slope toward one. The adjusted point prediction is the mean reference plus $b$ times the deviation from the mean raw score. This adjustment can move predictions in either direction. A high measured reading alone cannot identify which future photos need correction.

The adaptive width uses three diagnostics available without a reference reading.

1. Weighted within-set standard deviation of per-view v7 predictions, in percentage points.
2. Mean technical quality.
3. Inverse square root of the number of views.

Center and standardize each column using training means and population standard deviations, with minimum divisors of 0.1, 0.01 and 0.02 respectively. Fit ridge regression on the centered absolute errors of the adjusted scores, divided by the larger of training mean absolute error and one point. Minimize mean squared error plus twice the squared coefficient norm. Add one to the predicted value and limit the resulting scale to [0.5, 2]. A constant diagnostic contributes zero. The scale need not be predictive, so compare with constant widths at the same target coverage.

## Calibrating and evaluating the widths

Hold out a separate set of adults for interval calibration. Freeze the predictor, bias adjustment, diagnostic model and inclusion rules before scoring those adults. The same frozen pipeline must produce predictions on evaluation adults. Training the predictor again on calibration adults would invalidate this split.

For $m$ eligible calibration adults and target coverage $c$, take rank $\lceil(m+1)c\rceil$ among scores sorted from smallest to largest, counting from one. Use the absolute adjusted error as the score for a constant half-width. For adaptive widths, divide each error by its own predicted scale before ranking, then multiply the resulting quantile by the new adult's scale. Center both intervals on the adjusted prediction. At 90% target coverage fewer than nine calibration adults cannot supply a finite empirical quantile.

Report empirical coverage and mean full width on the same eligible evaluation adults. Split-conformal coverage is marginal under exchangeability of the calibration and new examples. It does not ensure coverage for a specific adult or subgroup. The small calibration sets make widths sensitive to individual large errors. Results on the studio cohort cannot establish coverage on ordinary photos, changed clothing or future visits.
