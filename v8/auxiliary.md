# Can a rejected view supply part of an outline?

The v8 estimator needs at least two distinct eligible views from one adult at one visit. It discards incomplete portraits before pooling. This optional diagnostic identifies partial measurements that might be worth testing in a future model. It cannot recover a body-fat estimate or change a session score.

~~~sh
python -B v8/auxiliary.py --stress first.jpg second.jpg
sh test_v8.sh
~~~

Use the existing pose interpreter. Outputs use input order. The script saves no images or measurements.

## What is checked

1. Reuse the five existing image scales. Allow local reinspection when arm position or outline checks fail. Require frontal pose, landmark visibility and the other original quality checks at each contributing scale. A multiple-person flag disqualifies that transform.
2. Divide the usual aligned torso rows into six horizontal bands, numbered from top to bottom. Discard cut, joined or unresolved boundaries on either side and rows near the projected arms. Use a vertical margin of 0.06 and an outward margin of 0.08 in torso lengths. At least seven rows in a band must survive. Median left-right imbalance must be at most 0.205.
3. Divide each retained band width by projected shoulder span. In each transform require at least three scales, a ratio between 0.44 and 1.42, and maximum absolute deviation from the band median no greater than 0.075. The per-band tolerance and arm margins are exploratory choices.
4. With `--stress`, repeat on a 97% resize, a horizontal reflection and a reflected resize. `repeatable_bands` describes the original input. `common_bands` requires availability on all four versions. `stable_bands` additionally requires all retained measurements across those versions to pass the same deviation test together. No transformation counts as a new photo.

The stricter local exclusion of joined arm edges can discard a band from an otherwise eligible portrait. A stable band only passes an image consistency check. To test predictive value, freeze the eligible session baseline, add only actually observed bands with a missingness mask, and compare errors on the same held-out adults. Keep different visits separate. Include the baseline when no additional view qualifies and report how often a partial view contributed.
