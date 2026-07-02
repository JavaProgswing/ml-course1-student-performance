"""Train and evaluate score-regression and pass/fail models."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.evaluate import classification_metrics, regression_metrics
from src.preprocess import (
    PASS_MARK,
    PROJECT_ROOT,
    build_classification_preprocessor,
    build_regression_preprocessor,
    load_data,
    split_features_target,
)

FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
REGRESSION_FIGURE = FIGURE_DIR / "actual_vs_predicted.png"
CLASSIFICATION_FIGURE = FIGURE_DIR / "confusion_matrix.png"


def build_regression_model() -> Pipeline:
    """Create the linear-regression pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", build_regression_preprocessor()),
            ("model", LinearRegression()),
        ]
    )


def build_classification_model() -> Pipeline:
    """Create the logistic-regression pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", build_classification_preprocessor()),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def save_regression_figure(y_true, predictions, output_path: Path) -> None:
    """Save the actual-versus-predicted regression plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    minimum = min(y_true.min(), predictions.min())
    maximum = max(y_true.max(), predictions.max())

    plt.figure(figsize=(7, 5))
    plt.scatter(y_true, predictions, alpha=0.4)
    plt.plot([minimum, maximum], [minimum, maximum], "--", color="black")
    plt.title("Actual vs Predicted Exam Scores")
    plt.xlabel("Actual score")
    plt.ylabel("Predicted score")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_classification_figure(y_true, predictions, output_path: Path) -> None:
    """Save the pass/fail confusion matrix."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        display_labels=["Fail", "Pass"],
        cmap="Blues",
    )
    plt.title("Student Pass/Fail Classification")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Run both complete baseline experiments."""
    data = load_data()
    X, y_score = split_features_target(data)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_score, test_size=0.20, random_state=42
    )
    regression_model = build_regression_model()
    regression_model.fit(X_train, y_train)
    train_predictions = regression_model.predict(X_train)
    test_predictions = regression_model.predict(X_test)

    regression_results = pd.DataFrame(
        [
            regression_metrics(y_train, train_predictions),
            regression_metrics(y_test, test_predictions),
        ],
        index=["Train", "Test"],
    )

    y_class = (y_score >= PASS_MARK).astype(int)
    X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(
        X,
        y_class,
        test_size=0.20,
        random_state=42,
        stratify=y_class,
    )

    classification_model = build_classification_model()
    classification_model.fit(X_train_class, y_train_class)
    train_class_predictions = classification_model.predict(X_train_class)
    test_class_predictions = classification_model.predict(X_test_class)

    pass_results = pd.DataFrame(
        [
            classification_metrics(y_train_class, train_class_predictions),
            classification_metrics(y_test_class, test_class_predictions),
        ],
        index=["Train", "Test"],
    )
    fail_results = classification_metrics(
        y_test_class, test_class_predictions, positive_label=0
    )

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train_class, y_train_class)
    dummy_accuracy = dummy.score(X_test_class, y_test_class)

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_accuracy = cross_val_score(
        build_classification_model(),
        X_train_class,
        y_train_class,
        cv=folds,
        scoring="accuracy",
    )

    save_regression_figure(y_test, test_predictions, REGRESSION_FIGURE)
    save_classification_figure(
        y_test_class, test_class_predictions, CLASSIFICATION_FIGURE
    )

    print(f"Rows: {len(data)}")
    print(f"Missing values: {int(data.isna().sum().sum())}")
    print(f"Scores above 100: {int((y_score > 100).sum())}")
    print("\nRegression metrics")
    print(regression_results.round(3).to_string())
    print("\nPass-class classification metrics")
    print(pass_results.round(3).to_string())
    print("\nFail-class test metrics")
    print(pd.Series(fail_results).round(3).to_string())
    print(f"\nDummy test accuracy: {dummy_accuracy:.3f}")
    print(f"CV fold accuracies: {cv_accuracy.round(3)}")
    print(f"CV mean accuracy: {cv_accuracy.mean():.3f}")
    print(f"Regression figure: {REGRESSION_FIGURE}")
    print(f"Classification figure: {CLASSIFICATION_FIGURE}")

