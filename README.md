# MAGIC Gamma Telescope Classification

A reproducible machine-learning project that classifies simulated telescope observations as **gamma-ray signal (g)** or **hadronic background (h)** using the UCI MAGIC Gamma Telescope dataset.

## Project goals
- Explore and prepare a real-world binary-classification dataset.
- Train and compare multiple classical ML models and a neural-network baseline.
- Evaluate performance with stratified validation, precision, recall, F1-score, ROC-AUC and confusion matrices.
- Keep preprocessing inside model pipelines to avoid data leakage.

## Dataset
The UCI MAGIC Gamma Telescope dataset contains 19,020 observations and 10 continuous input features. The target is `g` (gamma) or `h` (hadron). The project downloads the public dataset when needed; do not commit large generated files or trained artifacts unless required.

## Models to compare
- Dummy classifier (baseline)
- K-Nearest Neighbors
- Gaussian Naive Bayes
- Logistic Regression
- Support Vector Machine (RBF)
- Random Forest
- Multi-layer Perceptron (ANN)

## Setup
```bash
git clone https://github.com/anshpandey701/magic_gamma_classification.git
cd magic_gamma_classification
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Run
```bash
python -m src.train
pytest -q
```

Training should save a metrics table, evaluation plots and the selected model under the project output folders. See `docs/PROJECT_REPORT.md` for methodology and `docs/VIVA_QUESTIONS.md` for viva preparation.

## Reproducibility and good practice
- Use a fixed random seed for the holdout split and model components.
- Fit preprocessing only on training folds through scikit-learn pipelines.
- Select the candidate model using cross-validation on the training split; evaluate the holdout test split only after selection.
- Report class-wise metrics, not accuracy alone.

## License
This project is licensed under the MIT License. See [LICENSE](LICENSE).

## References
- [UCI Machine Learning Repository — MAGIC Gamma Telescope](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope)
- [Dataset download](https://archive.ics.uci.edu/static/public/159/magic04.data)
