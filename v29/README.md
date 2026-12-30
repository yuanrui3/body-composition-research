# V29 · Adaptive sampling

The regressor, correction and support checks are frozen from v28. Selection and stopping operate online. No identity or demographic inference is used.

* Keep up to four distinct usable views per source before filtering for diversity. Additional frames must add an area, improve its quality by at least 0.08 or provide different regional evidence. Two observations count as similar when RGB feature cosine is at least 0.94 and the RMS difference in six local silhouette measures is at most 0.60 training standard deviations. Clothing and lighting can also change these proxies.
* A stability pause requires at least eight checks, six contributing views in the current clip and four recent contributing point estimates within 0.60 points with the same visible areas. Independently supported halves must agree within 1.50 points for the current clip and the cumulative set. Repeated or rejected inputs cannot produce a stability pause.
* Twelve unproductive checks cause a separate pause. Resuming resets stability history while retaining the same session's evidence. The hard limit is 64 checked inputs. Only synthetic tests exercise this boundary.

## Evaluation

The 106 adults supplied 952 eligible timestamps from single recordings. Replay in time order yielded 3.525 points MAE versus 3.509 with full v28. The paired difference was +0.016 [−0.027, +0.059]. The number of contributing observations dropped from 937 to 500, while the number processed dropped by only 26. Seven sessions ended early. Selection can delay a pause because stability requires fresh evidence.

The alternative ordering begins with four views spread across each recording and fills the largest gaps. It requires advance access to the eligible timestamps. MAE was 3.446 with v29 and 3.509 with v28. This study concerns same-recording repeatability and agreement with BIA. It does not establish everyday or longitudinal accuracy.

[Group results](results.json) · [Comparison table](../RESULTS.md#adaptive-sampling) · [Reproduction](../REPRODUCE.md#v28-and-v29)
