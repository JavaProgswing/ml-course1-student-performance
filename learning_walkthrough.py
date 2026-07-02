import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

df = pd.read_csv(
    "data/raw/StudentPerformanceFactors.csv"
)

X = df.drop(columns="Exam_Score")
y = df["Exam_Score"]

numeric_features = (
    X.select_dtypes(include="number")
    .columns
    .tolist()
)

categorical_features = (
    X.select_dtypes(include="object")
    .columns
    .tolist()
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

categorical_preprocessor = Pipeline(
    steps=[
        (
            "fill_missing",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encode",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            "passthrough",
            numeric_features
        ),
        (
            "categorical",
            categorical_preprocessor,
            categorical_features
        )
    ]
)

regression_model = Pipeline(
    steps=[
        (
            "preprocess",
            preprocessor
        ),
        (
            "model",
            LinearRegression()
        )
    ]
)

regression_model.fit(
    X_train,
    y_train
)

test_predictions = regression_model.predict(
    X_test
)

comparison = pd.DataFrame({
    "Actual score": y_test.values,
    "Predicted score": test_predictions
})

comparison["Absolute error"] = (
    comparison["Actual score"]
    - comparison["Predicted score"]
).abs()

largest_errors = comparison.sort_values(
    by="Absolute error",
    ascending=False
).head(10)

train_predictions = regression_model.predict(
    X_train
)

train_mae = mean_absolute_error(
    y_train,
    train_predictions
)

test_mae = mean_absolute_error(
    y_test,
    test_predictions
)

print("Train MAE:", train_mae)
print("Test MAE:", test_mae)

PASS_MARK = 65

y_classification = (
    df["Exam_Score"] >= PASS_MARK
).astype(int)

(
    X_train_class,
    X_test_class,
    y_train_class,
    y_test_class
) = train_test_split(
    X,
    y_classification,
    test_size=0.20,
    random_state=42,
    stratify=y_classification
)

print("\nTraining classes:")
print(y_train_class.value_counts())

print("\nTest classes:")
print(y_test_class.value_counts())

classification_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            categorical_preprocessor,
            categorical_features
        )
    ]
)

classification_model = Pipeline(
    steps=[
        (
            "preprocess",
            classification_preprocessor
        ),
        (
            "model",
            LogisticRegression(max_iter=1000)
        )
    ]
)

classification_model.fit(
    X_train_class,
    y_train_class
)

test_class_predictions = classification_model.predict(
    X_test_class
)

class_accuracy = accuracy_score(
    y_test_class,
    test_class_predictions
)

from sklearn.dummy import DummyClassifier

dummy_classifier = DummyClassifier(
    strategy="most_frequent"
)

dummy_classifier.fit(
    X_train_class,
    y_train_class
)

dummy_accuracy = dummy_classifier.score(
    X_test_class,
    y_test_class
)

print("Dummy accuracy:", dummy_accuracy)
print("Logistic accuracy:", class_accuracy)

class_precision = precision_score(
    y_test_class,
    test_class_predictions
)

class_recall = recall_score(
    y_test_class,
    test_class_predictions
)

class_f1 = f1_score(
    y_test_class,
    test_class_predictions
)

print("Precision:", class_precision)
print("Recall:", class_recall)
print("F1:", class_f1)

fail_precision = precision_score(
    y_test_class,
    test_class_predictions,
    pos_label=0
)

fail_recall = recall_score(
    y_test_class,
    test_class_predictions,
    pos_label=0
)

fail_f1 = f1_score(
    y_test_class,
    test_class_predictions,
    pos_label=0
)

print("Fail precision:", fail_precision)
print("Fail recall:", fail_recall)
print("Fail F1:", fail_f1)

train_class_predictions = classification_model.predict(
    X_train_class
)

train_class_accuracy = accuracy_score(
    y_train_class,
    train_class_predictions
)

train_class_f1 = f1_score(
    y_train_class,
    train_class_predictions
)

print(
    "Train classification accuracy:",
    train_class_accuracy
)

print(
    "Test classification accuracy:",
    class_accuracy
)

print(
    "Train classification F1:",
    train_class_f1
)

print(
    "Test classification F1:",
    class_f1
)

classification_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_accuracy_scores = cross_val_score(
    classification_model,
    X_train_class,
    y_train_class,
    cv=classification_cv,
    scoring="accuracy"
)

print("CV accuracies:", cv_accuracy_scores)
print("Mean CV accuracy:", cv_accuracy_scores.mean())
print("Lowest CV accuracy:", cv_accuracy_scores.min())
print("Highest CV accuracy:", cv_accuracy_scores.max())

plt.scatter(
    y_test,
    test_predictions,
    alpha=0.4
)

minimum_score = min(
    y_test.min(),
    test_predictions.min()
)

maximum_score = max(
    y_test.max(),
    test_predictions.max()
)

plt.plot(
    [minimum_score, maximum_score],
    [minimum_score, maximum_score],
    linestyle="--",
    color="black"
)

plt.title("Actual vs Predicted Exam Scores")
plt.xlabel("Actual score")
plt.ylabel("Predicted score")
plt.tight_layout()
plt.show()

ConfusionMatrixDisplay.from_predictions(
    y_test_class,
    test_class_predictions,
    display_labels=["Fail", "Pass"],
    cmap="Blues"
)

plt.title("Student Pass/Fail Classification")
plt.tight_layout()
plt.show()
