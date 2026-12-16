# Retinal domain adaptation

COMS W4995 · Neal Prakash

How much does a diabetic retinopathy classifier gain from a small labelled sample in a new dataset, and how much source performance does it retain?

[Report](report/Report.pdf) · [Open the evaluation in Colab](https://colab.research.google.com/github/nprakash1/retinal-domain-adaptation/blob/main/notebooks/evaluate_colab.ipynb) · [Evaluation notebook](notebooks/evaluate_colab.ipynb) · [Train and export](notebooks/train_colab.ipynb) · [Demo](demo/app.py)

## Main finding

On DeepDRiD, an outdated decision cutoff explains most of what looked like forgetting, and most of the apparent gap between adaptation methods. A third collection shows the limit. On Messidor-2 the models also rank patients worse, mainly because it has more mild disease, and a new cutoff cannot fix that.

| Linear probe minus full tuning, target balanced accuracy (points) | Default cutoffs | After matched calibration |
|---|---:|---:|
| ConvNeXt-Tiny, 250 patients | +8.3 | 0.0 |
| Mean of nine architecture and budget settings | +3.2 | 0.05 |

Full tuning raised target AUROC in all 15 settings, yet target balanced accuracy fell below the unadapted model in 10 of them. Both methods in the table are refitted on 80% of each patient budget and calibrated on the other 20%. These matched probes were added after the main results were known.

Features trained on APTOS also matter. With 25 labelled patients, a probe on them does about as well as a probe on ImageNet features with 100 patients for ResNet-18 and Swin-Tiny. ConvNeXt-Tiny's ImageNet features do not reach that level even with 250.

[Matched probes](results/matched_probe.csv) · [Feature comparison](results/probe_features.csv) · [Regularization sweep](results/probe_strength.csv) · [Report intervals](results/intervals_report.csv)

Run `python verify_report.py` to recompute the numbers quoted in the report's text from these tables. `python report/build.py` regenerates its tables and charts in [report/source](report/source).

## Third collection and severity

Messidor-2 is used only for testing (1,740 photos, 723 positive). The analysis [plan](results/messidor2_plan.md) was written before any of its photos were scored. Values are for the original models, in percent.

| Architecture | Shipped cutoff | New cutoff | Messidor-2 AUROC | DeepDRiD AUROC | AUROC change from the DeepDRiD probe (95% interval) |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 60.9 | 66.3 | 74.3 | 85.5 | -1.11 (-2.27 to -0.03) |
| ConvNeXt-Tiny | 68.7 | 71.4 | 78.2 | 89.4 | -2.78 (-4.44 to -1.22) |
| Swin-Tiny | 68.0 | 69.1 | 76.9 | 88.9 | -0.01 (-1.08 to 1.03) |

Severe and proliferative disease (grades 3 and 4) is ranked well on both collections, with AUROC of at least 96%. Mild disease (grade 1) is not. Probes fitted on 100 DeepDRiD patients raise its AUROC from 66-67% to 78-81% there, but it stays at 55-59% on Messidor-2. Mild cases are 37% of the positives in Messidor-2 and 20% in DeepDRiD. Reweighting to the DeepDRiD grade mix closes 69-78% of the AUROC gap. That calculation was added after the results were known.

[Messidor-2 metrics](results/messidor2.csv) · [Intervals](results/messidor2_intervals.csv) · [Released checkpoints](results/messidor2_released.csv) · [Results by grade](results/severity.csv)

Files in Messidor-2 do not identify patients, so neighboring files are resampled in blocks of ten. Only its file names and grades are included here. Its photos come from the [Messidor program partners](https://www.adcis.net/en/third-party/messidor2/) and may not be redistributed. To rerun, unpack the training bundle in the repo root and run the commands below on an AutoMorph-preprocessed MESSIDOR2 folder.

```bash
python -m dr.external prepare PATH_TO_MESSIDOR2_FOLDER
python -m dr.external study
python -m dr.severity PATH_TO_RESULTS_ZIP
```

## Expanded results

All 255 groups completed. The table shows mean balanced accuracy (%) at 100 labelled DeepDRiD patients over five patient folds and three source seeds. Each fold evaluates the same held-out patients across methods.

| Architecture | External baseline | Linear probe | Full tuning | Distillation | APTOS full tuning, fixed → recalibrated |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 70.68 | 80.95 | 80.14 | 80.37 | 81.39 → 96.03 |
| ConvNeXt-Tiny | 81.11 | 84.26 | 77.54 | 79.07 | 94.67 → 98.72 |
| Swin-Tiny | 81.14 | 83.79 | 80.84 | 82.32 | 97.99 → 98.95 |

Linear probing had the highest external mean in 13 of 15 architecture and budget combinations at default cutoffs. Most of that lead disappears after matched calibration, as shown above. Recalibrating on APTOS validation data recovered much of the drop in source accuracy for ResNet and ConvNeXt. This diagnostic requires source validation labels and measures source performance only.

[Fold-level metrics](results/metrics.csv) · [Quality subgroups](results/quality.csv) · [Paired intervals](results/intervals100.csv)

Run `python verify.py PATH_TO_RESULTS_ZIP PATH_TO_SOURCE_CSV` from the repo root with the private overnight archive and source.csv from the training bundle. This validates predictions against stored scores and rebuilds the three tables. The 95% intervals compare target balanced accuracy at 100 patients (left minus right, fraction units). They resample 100 patients with replacement within each fold 2,000 times, keeping images and model predictions paired across methods and seeds. They condition on the fitted models and splits, with no correction for multiple comparisons.

## Ranking preservation and calibration

[Calibration metrics](results/calibration.csv) cover 405 fits across three architectures, three budgets (50, 100, 250), five folds and three seeds. Each budget reserves 20% of target patients to fit a threshold or positive affine transformation of logits. APTOS uses its own validation set. This protocol assumes known dataset identity and fewer adaptation patients than the expanded study above.

The ranking loss uses teacher-ordered pairs from 128 replay photos and a unit-margin hinge. After affine calibration, ranking and distillation differed by less than 0.8 percentage points in target balanced accuracy in every architecture and budget combination. Ranking retained higher mean source balanced accuracy in eight of nine comparisons. These are descriptive differences. On ConvNeXt at 250 patients, ranking reached 76.31% with the original cutoff, 84.05% with a tuned threshold and 84.16% with affine calibration.

Enable RUN_CALIBRATION in the training notebook for the follow-up. Run `python verify_calibration.py PATH_TO_CALIBRATION_ZIP` to compare the 135 JSON groups against both exported CSVs and regenerate the public table. The archive stores aggregate scores only, so it cannot support patient-level resampling or independent recomputation of predictions.

## Earlier experiments

Across five ResNet-18 source runs, simulated degradation training raised balanced accuracy on artificially degraded APTOS photos from 87.5% to 93.5%. The same change on external DeepDRiD photos was 70.4% to 71.2%. See [22 source runs](results/robustness.csv). The synthetic metric averages seven problems at two intensities.

The next experiment used labels from 100 DeepDRiD patients per fold. The pilot averages three held-out folds of 100 patients each with one ResNet-18 checkpoint. All four photos of each patient stayed together.

| Pilot method | APTOS balanced accuracy | DeepDRiD balanced accuracy |
|---|---:|---:|
| Original | 97.0% | 70.8% |
| Full tuning | 78.2% | 81.8% |
| Distillation | 96.2% | 81.5% |

[Pilot table](results/pilot.csv) transcribed programmatically from the completed Colab output. Full tuning retained APTOS AUROC of 0.994, so a drop at the fixed source threshold alone cannot establish catastrophic forgetting. The expanded study tests source validation threshold adjustment and hard-label replay as controls. The completed study is summarized above.

The [linear probes](results/adaptation) are a separate exploratory analysis with five patient folds, one checkpoint per architecture and 20 nested draws per fold. The notebook bootstraps draws within fixed folds. Those intervals measure sample selection variability only. DeepDRiD informed the exploratory design. These experiments do not establish clinical validity.

## Run locally

From the repo root with Python 3.12, create a virtual environment and run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
```

### Run the demo

Download the three [demo model files](https://github.com/nprakash1/retinal-domain-adaptation/releases/tag/demo-weights) (about 45 MB each), then start the app.

```bash
curl -fL --create-dirs -o "local/demo/#1.pt" "https://github.com/nprakash1/retinal-domain-adaptation/releases/download/demo-weights/{original,full,distill}.pt"
python -m streamlit run demo/app.py
```

The app opens in a browser and compares the original, fully tuned and distilled models on five held-out photographs. Without the model files, only its results tabs work. For the optional live inference section of the evaluation notebook, run the same curl command there with a leading `!` after the first cell.

### Evaluate the results

Open the evaluation notebook in Jupyter or Colab. Its aggregate tables require no patient images or weights. In Colab, the first cell clones this repository.

## Training and private artifacts

Use the training notebook on a Colab GPU. Put dr-expanded-private.zip at the top of My Drive for the checkpoint route. It contains nine trained source models, the replay subset, source evaluation images and DeepDRiD. The archive is private. For a rebuild, supply the AutoMorph-preprocessed APTOS2019.zip with APTOS2019/{train,val,test}/grade-folder/*.png and set REBUILD=True. The notebook retrieves [DeepDRiD](https://github.com/deepdrdoc/DeepDRiD). The source split is defined by the CSV, independent of folder names. The original [APTOS challenge](https://www.kaggle.com/competitions/aptos2019-blindness-detection) download has a different layout.

- ROBUSTNESS trains and evaluates the standard and damage recipes. PROBES reruns the repeated linear probes. PILOT reruns the three-fold study.
- STAGES accepts core, sweep and architectures. Use one runtime per output folder. Completed JSON groups resume automatically. Never mix runs from different source weights.
- Copy metrics.csv and quality.csv from the experiment folder into results/ for analysis. Keep per-image JSON private. The evaluation notebook reads metrics.csv when present. Each complete method and budget has 15 fold-seed groups per architecture.
- EXPORT trains two demo variants and saves three weights under My Drive/retinal-demo. Copy them into local/demo to replace the released files. The example model uses fold 0, seed 0 and 100 patients. Its scores are illustrative and may differ by device.
- The pilot tunes the final block for partial tuning. Expanded partial tuning updates the top two stages. Distillation uses teacher predictions at temperature 2 on source training examples. The sweep varies replay count and distillation weight separately.

## Project map

Training and preprocessing live in dr/train.py, dr/data.py and dr/damage.py. dr/pilot.py and dr/adaptation.py implement the two adaptation protocols. dr/matched.py fits the matched probes and the ImageNet comparison. It needs the training bundle's photos and checkpoints. dr/bootstrap.py computes the report's intervals from the private results archive. dr/external.py tests the models on Messidor-2 and dr/severity.py breaks results down by grade. dr/report.py aggregates results. dr/inference.py computes positive-class Grad-CAM overlays. Heatmaps indicate score influence and do not validate lesion localization.

The five example images are first-by-grade held-out fold examples from DeepDRiD (Liu et al.), cropped and resized to 256 pixels, shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Original IDs are the filenames. All other dataset photos and checkpoints stay outside Git.

Related work includes [last-layer retraining](https://arxiv.org/abs/2204.02937) and [retinal domain generalization](https://arxiv.org/abs/2307.04378). Coursework only.

## Report and recorded demonstration

[ICML course report](report/Report.pdf) · [Presentation slides](presentation/Slides.pdf) · [Timed script](presentation/Script.txt)

The demonstration uses the ResNet-18 models for fold 0, seed 0 and 100 labeled patients. In the Compare models tab, select 107_r1. Its reference grade is 1. The original and fully tuned models score below the inherited cutoff in the recorded run. The distilled student crosses it. The images are selected examples. Use the evaluation notebook for aggregate results.

For a local checkout, start Jupyter from the repository root. For a clean training reproduction using the original data layout, enable REBUILD, ROBUSTNESS, PILOT, PROBES and EXPORT, set STAGES to ['core','sweep','architectures'], and enable RUN_CALIBRATION and RUN_MATCHED_PROBES in the last two sections. The full training schedule is computationally expensive. The evaluation notebook runs directly from the included tables without training.
