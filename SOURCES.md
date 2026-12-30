# Sources and research use

This repository distributes an independent analysis, fitted statistical parameters and aggregate results. It contains no original dataset or per-person outputs. Obtain any required data directly from the providers and review the current terms before use. Use the fitted models for **noncommercial scientific research**. Never attempt to identify people in the source material.

## Data used in the principal models

- **Studio recordings.** Vít Třebický and colleagues, [A standardized dataset of full-body audio-visual stimuli of Central European women and men](https://doi.org/10.12688/f1000research.190810.1), F1000Research (2026). The authors describe the [Zenodo collection](https://doi.org/10.5281/zenodo.22195794) as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted frames from recordings with obscured faces, computed geometry and used the target descriptions for matching.
- **Bioimpedance and recorded measurements.** Vít Třebický and colleagues, [A Multi-Domain Physical Fitness Dataset of Central European Adults](https://www.nature.com/articles/s41597-026-07094-6), Scientific Data 13, 776 (2026), [OSF study](https://doi.org/10.17605/OSF.IO/EFD2M). We used the supplied study keys to match records, selected complete cases and fit and evaluated regressions. The authors' Usage Notes limit the data to noncommercial scientific research and prohibit attempts at identification.
- **Shape pretraining.** BodyM Dataset, accessed December 13, 2026 from the [Registry of Open Data on AWS](https://registry.opendata.aws/bodym/). See Nataniel Ruiz and colleagues, [Human Body Measurement Estimation with Adversarial Augmentation](https://adversarialbodysim.github.io/). We reduced masks to width profiles and trained a front-to-side projection. The registry names an attribution–noncommercial license but its hyperlink points to CC BY 4.0. We follow the noncommercial description for this research. Seek clarification from the provider before considering any broader use.

## Additional experiments

- [MasterMIARFID / ARA torso crops](https://huggingface.co/datasets/MasterMIARFID/gold_label_male_torso_dataset), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The image-only analysis checked detector coverage and sensitivity to rescaling. We excluded the model-generated labels and did not estimate body fat for that dataset.
- Sheikh-Akbari and Iqbal, [HyperVein](https://doi.org/10.5281/zenodo.20544429) (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Eight RGB and mask pairs from two people supported a separate vessel segmentation experiment. The fitted vessel score served as a candidate predictor in an ablation study. It is absent from the body-fat estimates.
- [Health&Gait](https://zenodo.org/records/14039922). We used the published table for records-only transfer and the walking silhouettes for separate coverage, lower-body and cross-cohort studies. The walking data contain no RGB inputs for validation of the photo pipeline.
- [NHANES](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx), 2011–2018. The measurement and DXA studies use DEMO, BMX and DXX tables from a [pinned CSV conversion](https://github.com/deepayan/nhanes-snapshot/tree/c92730678df1a7bebd26fd0a8b39406d82632a0a/data). We report aggregate statistics from screened records. No individuals were linked between NHANES and BodyM.
- [UniData sample collection](https://github.com/UniData-Biometrics/body-measurements-image-dataset). The optional v10 coverage study used six public front and side demonstrations to check extraction. No images or individual records are redistributed.

The [paired-visit protocol](v10/change/README.md) is available for authorized use by a data holder. No MetabolicMosaic records or images were acquired or evaluated.

## Additional sources for v15–v21

The v17 experiment uses the training partition of BodyM. The v18–v21 image studies reuse the original studio recordings at native resolution. The frozen feature extractor uses the first three residual stages of a local torchvision Keypoint R-CNN ResNet-50 backbone. The [exporter](v18/export.py) verifies the expected checkpoint hash. No pretrained detector files are distributed.

The competition sensitivity check used six published illustrations in the top row of Figure 1A in [Hulmi et al. (2017)](https://doi.org/10.3389/fphys.2016.00689), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We compared repeat crops and report aggregate stability only. Group measurements in the article cannot be assigned to the photographed individuals. No illustrations or individual outputs are included here.

## Software and rights

The [MediaPipe pose models](https://github.com/google-ai-edge/mediapipe/tree/v0.10.21/mediapipe/modules) come from the installed wheel. The local converter rebuilds a detector using the [ONNX format](https://github.com/onnx/onnx/blob/v1.15.0/onnx/onnx.proto). The repository omits the original model files and the converted binary. The dependencies, source datasets and any third-party models retain their own terms. References to their licenses apply only to the identified materials. This release grants no blanket license to the code or fitted parameters.

Cite the version of this repository used in your analysis, together with the original studies for the datasets you use. Credit to the data providers implies no endorsement of the fitted models.

### Regional visibility in v26

The offline clothing parser uses the [SegFormer B2 clothing checkpoint](https://huggingface.co/mattmdjaga/segformer_b2_clothes). Its labels contribute to visibility checks alongside geometry and edge heuristics. We have no annotated accuracy evaluation for exercise equipment or clothing occlusions. The checkpoint and all derived masks are excluded. Use authorized local copies under the provider's terms.

### V27 regional study

V27 reuses the studio recordings and BIA references above, the v18 frozen backbone and the same 299 image-only ARA inputs. V26 Outline supplies the comparison and uses the clothing parser. No additional study data are distributed. The release omits private field cases, participant-level outputs, embeddings and fitted v27 parameters.
