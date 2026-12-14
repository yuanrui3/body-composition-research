# Combining supported views from one visit

Each input is a distinct eligible still or frame. The caller assigns one adult and one visit to a set, removes duplicates and screens the photos before pooling. Several resizes of a single photo count as one observation. No measured BIA value, person identifier or demographic field enters the weights.

## Three ways to weight the views

1. **Uniform** gives each view equal weight.
2. **Quality** uses the median technical score across accepted scales with an observable outer shoulder span. A 0.10 increase in quality doubles the relative weight. The score summarizes boundary coverage, edge contrast, arm visibility, outline balance and shoulder tilt. It is not a probability of correctness.
3. **Quality and pose diversity** starts with these quality weights and divides each by the sum of its pose similarities to every view, including itself. Normalize the result to sum to one. This reduces the influence of a burst of nearly identical poses relative to a distinct view. An apparently distinct pose can also reflect detector error.

The five pose coordinates are projected shoulder span, signed shoulder tilt, signed hip tilt, the sum of horizontal elbow positions and the difference in vertical elbow positions. Coordinates are relative to the aligned torso axis, in torso lengths. Divide pairwise differences by 0.10, 0.10, 0.075, 0.20 and 0.20 respectively. For the resulting Euclidean distance *d*, similarity is exp(−*d*² / 2). These fixed scales and the quality multiplier are design choices made without looking at BIA results. The coordinates cannot verify a camera angle or detect an independently captured side view.

## Joint features

The joint regression receives the weighted means of 16 v7 features, plus three learned anatomical ratios when enabled. It also receives four summaries computed across the set.

- For each of the six torso-length ratios, six outer-shoulder ratios and four projected side widths, compute the weighted population variance of each feature across views. Average the variances within each of these three groups and take the square root. This gives three disagreement features in the units of the original ratios.
- Take the unweighted mean of one minus pose similarity across distinct pairs. This gives one diversity feature between zero and one.

Two sets can have the same mean measurements and different spreads. For exactly two inputs the density adjustment cancels, because both have the same total similarity. The four extra features still distinguish such pairs. The regression can learn a correction from disagreements, but a small spread cannot establish accuracy. Within-set variation may reflect clothing, posture, perspective or unstable segmentation.
