# Online Learning Classification

End-to-end classification pipeline in Python with data preprocessing, neural network training (`.h5`), reproducible random seeding, and automated performance evaluation.

## Structure
- `main.py` — Entrypoint orchestrating data handling, training, and evaluation
- `data_handler.py` — Data loading and preprocessing utilities
- `model.py` / `train.py` — Model definition and training workflow
- `performance_evaluator/` — Metrics computation and plotting (confusion matrix, ROC, and PR curves)
- `models/` — Saved trained model (`model.h5`), accuracy/loss history (`acc_loss.csv`), and training curves
- `results/` — Train/Test evaluation metrics and plots (`conf_mat.png`, `roc_curve.png`, `pr_curve.png`, `metrics.csv`)

## Setup & Run
```bash
python -m pip install -r requirements.txt
python main.py
