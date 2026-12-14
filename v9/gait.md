# Can a partial second view help on a different measured cohort?

The [Health&Gait dataset](https://zenodo.org/records/14039922) gave us a separate test of the idea of combining visible regions. **Adding the lower half of a second profile to a complete profile reduced mean error by 0.032 and 0.058 percentage points** at usual and fast walking speeds. The effect was small. Changing the donor's clothing removed it.

The retained images are walking silhouettes recorded in a controlled environment. There were **zero matched RGB camera sessions** eligible for direct evaluation of the frozen photo model. This experiment used a separate ridge regression trained and tested within Health&Gait. It gives no estimate of accuracy on ordinary photos, direct transfer from the studio, or real occlusions. We simulated missing measurements after a successful silhouette extraction.

## Matched comparisons

The target was the dataset's Tanita bioimpedance body-fat percentage. Every row uses the same people within each speed. Participants overlap between speeds. MAE and signed bias are in percentage points. Positive bias means that predictions were too high.

| Input | Usual MAE | Usual bias | Fast MAE | Fast bias |
|---|---:|---:|---:|---:|
| Training mean | 6.093 | +0.00 | 6.085 | +0.00 |
| Upper three bands only | 4.863 | −0.01 | 5.019 | +0.01 |
| Upper three plus opposite direction's lower three | 4.798 | −0.02 | 4.894 | −0.01 |
| Same combination with a jacket on the second view | 5.054 | +1.91 | 5.227 | +2.13 |
| All six bands in one direction | 4.800 | −0.02 | 4.924 | −0.01 |
| Complete plus opposite direction's lower three | 4.768 | −0.02 | 4.866 | −0.01 |
| Same combination with a jacket on the second view | 4.812 | +1.26 | 4.955 | +1.34 |
| Average both complete profiles | 4.742 | −0.02 | 4.836 | −0.01 |

Mean change in absolute error and paired 95% bootstrap interval follow. Negative changes favor the added information.

| Comparison | Usual · 382 adults | Fast · 383 adults |
|---|---:|---:|
| Supply missing lower bands versus upper only | −0.064 [−0.150, +0.020] | −0.125 [−0.232, −0.019] |
| Supplement a complete view with lower bands | −0.032 [−0.059, −0.005] | −0.058 [−0.095, −0.020] |
| Average two complete views versus one | −0.057 [−0.089, −0.026] | −0.088 [−0.130, −0.045] |
| Switch the source of missing lower bands to a jacketed view | +0.256 [+0.029, +0.480] | +0.333 [+0.067, +0.609] |

With two complementary halves, prediction error was similar to a complete single profile at usual speed. With a complete first view, the partial second profile helped 203 of 382 adults and 223 of 383 adults respectively. The jacket stress test illustrates why combining inconsistent outlines can introduce systematic error.

## Post-hoc check by reported sex

**The small overall benefit was inconclusive among women.** The silhouette predictor continued to underestimate BIA for women and overestimate it for men. These opposite signed errors nearly cancel in the aggregate. This is a finding about the silhouette control. The RGB photo model has a different population and different inputs.

| Reported group and speed | Adults | Complete MAE | With second lower profile MAE | Change in MAE [95% interval] | Signed bias after addition |
|---|---:|---:|---:|---:|---:|
| Female · usual | 197 | 4.908 | 4.888 | −0.021 [−0.061, +0.022] | −3.44 |
| Female · fast | 198 | 5.087 | 5.070 | −0.018 [−0.065, +0.030] | −3.40 |
| Male · usual | 185 | 4.684 | 4.641 | −0.043 [−0.079, −0.009] | +3.62 |
| Male · fast | 185 | 4.749 | 4.648 | −0.102 [−0.153, −0.047] | +3.62 |

The [publisher's variable dictionary](https://github.com/AVAuco/healthgait/blob/main/README.md) and [study table on page 9](https://rodin.uca.es/bitstream/handle/10498/36412/OA_2025_0032.pdf?sequence=1#page=9) define the recorded sex codes as 0 for female and 1 for male. We grouped errors after generating predictions, reusing the same pooled fits. No image-based classification was used. Changes use unrounded participant errors. These descriptive intervals do not test a difference between groups.

## Protocol and coverage

- We checked the local archive and measurement table by SHA-256. The archive contains 321,247 silhouette JPEGs in 3,130 directional clips for the 398 measurement records. The original image files and measurements remain private. The source record lists CC BY 4.0.
- The historical eligibility screen required reported adult age and complete sex, height and weight entries. This retained 397 people, of whom 396 had valid BIA readings. No records except training body-fat targets entered the predictions. We required both directions under both clothing conditions. This left 382 usual-speed and 383 fast-speed adults.
- For the 397 eligible adults we took 24 evenly spaced frames per clip. 60,926 of 74,928 frames passed the silhouette checks. Every one of the 3,122 eligible clips had at least three usable frames. The [historical comparison](results/gait_control.json) reproduced the no-jacket MAE and counts to numerical precision.
- At 30 levels between 30% and 58% of silhouette height measured from the top, we divided the longest connected foreground run by silhouette height. Each consecutive group of five levels contributed its median. We took the median over passing frames in each direction. These six bands represent an approximate location on a full silhouette. They use different landmarks and normalization from the photo model.
- Each adult supplied two trials per speed, swapping the anchor and donor walking directions. An upper-only anchor kept bands 1–3. A complementary donor supplied bands 4–6 from the opposite direction. For a complete anchor we averaged only overlapping bands. The jacket test replaced only the donor at evaluation, leaving both the anchor and the model fit unchanged. There was no simulated change to poses, edges or detection quality.
- We refit standardized ridge at the historical penalty of 0.03 for each design and speed, using five deterministic folds grouped by participant. All directions and clothing variants of a person stayed together in each speed comparison. We averaged absolute error over both trials per person before computing the paired changes. The 4,000 resamples use adults and condition on fitted predictions. Comparisons are exploratory with no multiplicity adjustment. The two speeds cannot be pooled as independent observations.

## Reproduction

Place the original Health&Gait files `patients_measures.csv` and `silhouettes.zip` in a private directory. Use its path below. The script streams only selected masks, exports [aggregate results](results/gait_control.json) and writes no private feature files.

~~~sh
P="${BODY_PYTHON:-python3}"
HEALTH=/private/path/to/health
"$P" -B v9/gait_control.py --source "$HEALTH" --jobs 2 --out rerun_v9/gait_control.json
(cd v9 && "$P" -B -m unittest gait_tests)
~~~
