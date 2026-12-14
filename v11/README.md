# v11 · Can a partial photo carry enough information?

**Keep the existing estimator unchanged.** An experimental upper-body model recovered some studio crops after the hips disappeared. On everyday images, stable measurements were scarce. Moving a studio model to another camera setup created larger errors than we saw from leaving out the hip measurements.

![Three tests showing upper-body coverage, transfer error and simulated measurement error](overview.svg)

## Three separate results

| Question | Result | Implication |
|---|---|---|
| [Can we work without visible hips?](upper/README.md) | The planned connected outline supported 8 of 106 studio crops. A secondary area measure supported 45, with 4.08 points of mean absolute error (MAE) versus 4.89 for a training mean on those 45. Only 17 of 299 field images remained in range at two sizes. | Retain the candidate for research. The small, selected subset and high rejection rate limit conclusions. |
| [Does a studio model transfer to walkers?](walk/README.md) | In 396 walkers, torso-only MAE was 10.67 points. Adding the hip bands increased it to 11.80. Predicting the studio mean gave 7.03 and refitting on walking data gave 4.80. | Check the camera view, scale and segmentation before combining cohorts. Only 13 walkers were in range for both transferred models. |
| [Would better measurements help?](noise/README.md) | In 2,424 NHANES adults, adding hip circumference to waist lowered simulated MAE by 1.15 points, including 0.60 in women. Pooling available views saved a further 0.035 points overall. | Prioritize reliable hip measurements over adding more photos. The simulation assumes errors transfer from BodyM and cannot establish accuracy against DXA from images. |

The studio and walking targets were bioimpedance readings. The simulation used DXA records with synthetic measurement errors. The experiments have different target populations, support criteria and denominators. Avoid comparing scores between rows as though the methods competed on a shared test set.

## Why the overall result can mislead

Among the 45 supported main crops, mean signed error was −0.45 points. Women averaged −1.92 and men +3.17. The area model accepted 32 of 51 women but just 13 of 55 men. An unlabelled adjustment on the walkers reduced aggregate error yet increased error in women from 7.92 to 9.03 points. Report signed errors and coverage separately by recorded group, even when overall bias is small.

## Reproduction

Run `sh test_v11.sh` from the repository root. Each study links to its own offline procedure. See the [reproduction guide](../REPRODUCE.md) for dependencies and data layout. Regenerate this chart with `python -B v11/figure.py`. Figures report percentage-point errors or counts. All work remains exploratory because these cohorts have been used across model versions.
