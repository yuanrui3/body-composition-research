# V32 · Multi-image regression

V32 regresses BIA on pooled regional appearance, mean geometry and across-frame variation over up to four contributors. The simpler multi-image branch achieved 3.362 points MAE at normal stopping. Adding lean weighting and a muscle correction yielded 3.434. At four offered frames, the full model overestimated every lean adult. The additional 63 four-view adults in the expanded comparison contained no lean cases.

[Normal stopping aggregates](results.json) · [Readout](model32.py) · [Matched comparison](../v33/README.md)

Errors are percentage points against studio bioimpedance. Normal stopping uses a different input budget from the four-frame comparison. Fitted weights and individual results are excluded.
