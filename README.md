# Sonar Rock vs Mine Classification

A beginner-friendly machine learning project that classifies underwater sonar returns as **Rock (R)** or **Mine (M)** using Logistic Regression.

## Project objective

Use 60 numerical sonar signal measurements to predict whether a return is associated with a rock or a metal cylinder (mine) in the labelled dataset.

> This is an educational classification exercise, not a validated operational underwater mine-detection system.

## Dataset

- File: `sonar.csv`
- Records: 208
- Input features: 60 numerical sonar measurements
- Target: one categorical label (`R` or `M`)
- Shape: 208 rows × 61 columns

The dataset is commonly known as the UCI Connectionist Bench (Sonar, Mines vs. Rocks) dataset. Retain its original attribution when redistributing it.

## Project workflow

1. Load and inspect the dataset with Pandas.
2. Check missing values and inspect feature distributions/outliers.
3. Encode target labels with `LabelEncoder`.
4. Split the original data into stratified training and test sets.
5. Apply `RandomOverSampler` **only to the training set**.
6. Train a Logistic Regression classifier.
7. Evaluate with a classification report, confusion matrix, ROC-AUC, and precision-recall curve.
8. Use a cross-validation pipeline that performs oversampling inside each training fold.
9. Save and reload the trained model with Pickle.

## Important evaluation note

The notebook is prepared to avoid data leakage: the test set is split before oversampling and is never resampled. Cross-validation also uses an imbalanced-learn pipeline so each fold is oversampled independently. Metrics from this corrected workflow may differ from earlier exploratory results.

## Repository files

- `sonar_rock_mine_prediction.ipynb` — analysis and modelling notebook
- `sonar.csv` — dataset
- `requirements.txt` — Python dependencies

## Setup

Use Python 3.10 or newer. Install dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook
```

Keep `sonar.csv` in the same directory as the notebook, then run the cells from top to bottom.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, imbalanced-learn, Jupyter Notebook.

## Author

Gnaneswar Vemala
