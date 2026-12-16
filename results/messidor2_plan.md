# Plan for the Messidor-2 and severity analyses

Written before any Messidor-2 photograph was scored. Known beforehand: 1,744 photographs, their grade
counts (1017, 270, 347, 75, 35) and that file names do not identify patients.

## Experiment 1: Messidor-2 as an external test set
- Nothing is trained on Messidor-2. Photographs are resized to 256 px like APTOS.
- Photographs that duplicate an APTOS or DeepDRiD photograph are removed.
- Label: any retinopathy (grades 1 to 4), as in the rest of the report.
- Models, for 3 networks x 3 seeds:
  - original: APTOS model with its APTOS validation cutoff
  - threshold: APTOS model with a cutoff chosen on DeepDRiD training patients
  - linear: probe fitted on DeepDRiD training patients, cutoff 0
  DeepDRiD patients are the same nested draws and 5 folds as the main study.
- Primary budget 100 patients. All five budgets are saved.
- Primary question A: is the gap a cutoff problem again? Compare BA at the shipped cutoff with BA after
  choosing a new cutoff on Messidor-2 (5-fold cross-fitting).
- Primary question B: does adapting to DeepDRiD help a third collection? Compare linear and threshold
  with original in BA and AUROC.
- Adjacent files may be two eyes of one patient, so sorted files are grouped in blocks of 10. Blocks stay
  together in cross-fitting and in the bootstrap (2,000 draws, conditional on fitted models).
- Secondary, descriptive: the one released full and distill checkpoint (ResNet, seed 0, fold 0).

## Experiment 2: severity
- Uses the saved per-photograph DeepDRiD scores. No new training.
- Methods: original, linear, full, distill. Primary budget 100 patients, shipped cutoffs.
- Report the detection rate for each grade, specificity for grade 0, and AUROC of each grade against
  grade 0, which does not depend on the cutoff.
- Patient bootstrap within folds, as in the main study.
- The same table for original and linear on Messidor-2.

All results are reported, whichever way they point.
Wed Dec 16 13:07:59 EST 2026

Added before scoring: no photograph matches one in APTOS (3,662 checked) or DeepDRiD (perceptual hash, then
by eye). Messidor-2 holds four pairs of identical photographs with equal grades. The second copy of each is
dropped, leaving 1,740.
Wed Dec 16 13:09:19 EST 2026
