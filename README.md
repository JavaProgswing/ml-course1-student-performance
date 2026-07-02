# Student Performance Prediction

A Course 1 portfolio project that applies both forms of supervised learning covered so far:

1. **Regression:** predict the numeric `Exam_Score`.
2. **Binary classification:** predict whether a student meets a documented project pass mark of 65.

The project intentionally uses linear regression and logistic regression rather than advanced models. It is an educational analysis, not a tool for making real decisions about students.

## Dataset

Download Kaggle's **Student Performance Factors** dataset and place:

```text
StudentPerformanceFactors.csv
```

at:

```text
data/raw/StudentPerformanceFactors.csv
```

The dataset contains 6,607 rows, 19 input features, and the `Exam_Score` target. It has no duplicate rows, but 235 missing categorical values:

| Column | Missing |
|---|---:|
| `Teacher_Quality` | 78 |
| `Parental_Education_Level` | 90 |
| `Distance_from_Home` | 67 |

Missing categories are filled with the training set's most frequent value inside the pipeline, preventing leakage.

## Regression results

| Split | MAE | RMSE | R² |
|---|---:|---:|---:|
| Train | 0.498 | 2.085 | 0.717 |
| Test | 0.452 | 1.804 | 0.770 |

Most predictions are within roughly one point, but rare high scores are systematically underpredicted. Only 48 of 6,607 scores are at least 80, and one score is 101. Those rows are retained rather than silently deleted. Test results are slightly better than training results because these rare outliers are unevenly distributed by the random split, not because the test data influenced training.

## Pass/fail definition

The dataset does not provide an official pass rule. Common lower thresholds are unusable here because the minimum score is 55; at a threshold of 60, 6,539 of 6,607 students pass.

This project therefore defines:

```text
score below 65      = fail (0)
score 65 or greater = pass (1)
```

This is an explicit educational convention, not an institutional grading policy.

## Classification results

| Measurement | Result |
|---|---:|
| Dummy test accuracy | 78.0% |
| Logistic test accuracy | 98.3% |
| Pass precision | 98.2% |
| Pass recall | 99.6% |
| Pass F1 | 98.9% |
| Fail precision | 98.6% |
| Fail recall | 93.5% |
| Fail F1 | 95.9% |
| Five-fold CV mean accuracy | 98.3% |
| CV accuracy range | 98.0%-98.9% |

Train and test scores are nearly identical, and cross-validation is stable. The unusually high performance suggests this educational dataset is strongly formula-driven; it should not be treated as evidence that real student outcomes are this predictable.

## Structure

```text
.
├── data/raw/StudentPerformanceFactors.csv
├── reports/figures/
│   ├── actual_vs_predicted.png
│   └── confusion_matrix.png
├── src/
│   ├── preprocess.py
│   ├── evaluate.py
│   └── train.py
├── learning_walkthrough.py
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

`learning_walkthrough.py` preserves the original step-by-step script. The `src/` modules are the cleaned portfolio version.

## Setup and run

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

The command prints the complete evaluation and saves both figures under `reports/figures/`.

## Key lessons

- Split before fitting imputation or encoding.
- Use different preprocessing where model needs differ.
- Compare classification against a majority-class baseline.
- Inspect minority-class performance instead of reporting accuracy alone.
- Large MAE/RMSE differences can reveal rare, severe errors.
- An extremely high score can reflect an easy or synthetic relationship rather than a universally excellent model.
