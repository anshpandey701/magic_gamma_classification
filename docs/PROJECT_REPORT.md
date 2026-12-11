# MAGIC Gamma Telescope Classification — Project Report

## Aim
Build a supervised binary classifier that distinguishes gamma-ray events from hadronic cosmic-ray background using the UCI MAGIC dataset.

## Dataset
The dataset contains 19,020 observations, ten continuous image-derived features and a class label: g (gamma) or h (hadron). The features are fLength, fWidth, fSize, fConc, fConc1, fAsym, fM3Long, fM3Trans, fAlpha and fDist.

## Workflow
1. Download and validate the data.
2. Make an 80:20 stratified train/test split.
3. Compare a dummy baseline, KNN, Gaussian Naive Bayes, Logistic Regression, RBF SVM, Random Forest and an MLP neural network.
4. Use preprocessing pipelines so imputation/scaling are fitted only on training folds.
5. Select by mean F1 from five-fold stratified cross-validation.
6. Evaluate the selected model once on the holdout test set.

## Metrics
Accuracy is the fraction of correct predictions. Precision measures how many predicted gamma events are truly gamma. Recall measures how many actual gamma events are detected. F1 is the harmonic mean of precision and recall. ROC-AUC measures ranking quality across thresholds. Review the confusion matrix and class-wise report, not accuracy alone.

## Run
Install requirements, then run `python -m src.train`. Tests: `pytest -q`. Outputs are saved under models/ and reports/.

## Limitations
Performance depends on the split and model settings. This benchmark is not proof of production readiness; external validation and careful scientific review would be needed before real instrument use.

## Reference
UCI Machine Learning Repository, MAGIC Gamma Telescope: https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope
