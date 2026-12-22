# Credit Risk classification — generated from credit_risk.ipynb

from pathlib import Path
from IPython.display import display
from sklearn.datasets import fetch_openml
# Standard library
from time import perf_counter

# Data analysis and visualization
import pandas as pd
import matplotlib.pyplot as plt

# Preprocessing and pipelines
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Model selection and evaluation
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay,
)

# Classification algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from catboost import CatBoostClassifier

Path("figures").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

# Load Dataset 1: Credit Risk (OpenML ID 43454)
data_path = Path("data/credit_risk.csv")
if data_path.exists():
    credit_risk = pd.read_csv(data_path, na_values=["?", "nan"])
else:
    credit_risk = fetch_openml(data_id=43454, as_frame=True).frame.copy()
credit_risk["loan_status"] = pd.to_numeric(credit_risk["loan_status"])
assert credit_risk.shape == (32581, 12)
assert set(credit_risk["loan_status"]) == {0, 1}

# Separate the input columns (X) from the loan outcome (y)
X = credit_risk.drop(columns="loan_status")
y = credit_risk["loan_status"]

# Set aside 33% for the holdout test, keeping class proportions similar
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42, stratify=y
)

print(f"Training records: {len(X_train):,}")
print(f"Testing records: {len(X_test):,}")

def get_metadata(data):
    """Preview the data and summarize its columns."""
    print(f"Rows: {len(data):,} | Columns: {data.shape[1]}")
    display(data.head())

    metadata = pd.DataFrame({
        "Data type": data.dtypes,
        "Unique values": data.nunique(),
        "Missing values": data.isna().sum(),
    })

    numeric = data.select_dtypes(include="number")
    metadata["Minimum"] = numeric.min()
    metadata["Maximum"] = numeric.max()
    display(metadata)


def examine_feature_distributions(data, columns):
    """Show a histogram and a boxplot for each selected feature."""
    fig, axes = plt.subplots(
        2, len(columns), figsize=(3 * len(columns), 6), squeeze=False
    )

    for column, histogram, boxplot in zip(columns, axes[0], axes[1]):
        values = data[column].dropna()

        histogram.hist(values, bins=25, color="steelblue", edgecolor="white")
        histogram.set_title(column)

        boxplot.boxplot(values)
        boxplot.set_xticks([])

    axes[0, 0].set_ylabel("Number of loans")
    axes[1, 0].set_ylabel("Feature value")
    fig.tight_layout()
    plt.savefig("figures/feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.show()

get_metadata(X_train)

columns = ["person_age", "person_emp_length", "person_income",
           "loan_amnt", "loan_int_rate"]

examine_feature_distributions(X_train, columns)

counts = y_train.value_counts().reindex([0, 1], fill_value=0)

loan_summary = pd.DataFrame({
    "Count": counts,
    "Percentage (%)": (100 * counts / len(y_train)).round(2),
})
loan_summary.index = ["No default (0)", "Default (1)"]

display(loan_summary)

def clean_unusual_ages(data):
    """Treat age 144 as missing."""
    cleaned = data.copy()
    cleaned["person_age"] = cleaned["person_age"].replace(144, float("nan"))
    return cleaned


def make_credit_preprocessor(data):
    """Set up age cleaning, median filling, and category encoding."""
    numeric_columns = data.select_dtypes(include="number").columns
    categorical_columns = data.select_dtypes(exclude="number").columns

    column_processing = ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), numeric_columns),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
    ])

    return Pipeline([
        ("clean_ages", FunctionTransformer(clean_unusual_ages)),
        ("process_columns", column_processing),
    ])

credit_preprocessor = make_credit_preprocessor(X_train)
display(credit_preprocessor)

# Apply the preprocessing to the training data for this check
preprocessing_check = clone(credit_preprocessor)
X_train_prepared = preprocessing_check.fit_transform(X_train)

print("Before preprocessing:", X_train.shape)
print("After preprocessing: ", X_train_prepared.shape)

# Show the actual values learned for the three columns with blanks
column_processing = preprocessing_check.named_steps["process_columns"]
numeric_columns = column_processing.transformers_[0][2]
fill_values = pd.Series(
    column_processing.named_transformers_["numbers"].statistics_,
    index=numeric_columns,
    name="Training median",
)
display(fill_values.loc[["person_age", "person_emp_length", "loan_int_rate"]])

# Use the preprocessor you already fitted on the training data
column_processor = preprocessing_check.named_steps["process_columns"]

# Pick one training loan from each grade A, B, and C
examples = (
    X_train[X_train["loan_grade"].isin(["A", "B", "C"])]
    .drop_duplicates(subset="loan_grade")
    .sort_values("loan_grade")
)

# Apply the fitted preprocessing and label the output columns
prepared = preprocessing_check.transform(examples)
if hasattr(prepared, "toarray"):
    prepared = prepared.toarray()

preview = pd.DataFrame(
    prepared,
    columns=column_processor.get_feature_names_out(),
    index=examples.index,
)

# Show only the original grade and its encoded columns
grade_preview = preview.filter(like="categories__loan_grade_").astype(int)
grade_preview.columns = grade_preview.columns.str.replace("categories__", "", regex=False)
grade_preview.insert(0, "Original grade", examples["loan_grade"])

display(grade_preview)

numeric_processing_scaled = Pipeline([
    ("fill_missing", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
credit_preprocessor_scaled = clone(credit_preprocessor).set_params(
    process_columns__numbers=numeric_processing_scaled
)
display(credit_preprocessor_scaled)

# Learn the scaling rules from the full training set
scaling_check = clone(credit_preprocessor_scaled).fit(X_train)

# Apply those rules to ten example loans
examples = X_train.head(10)
scaled = scaling_check.transform(examples)
if hasattr(scaled, "toarray"):
    scaled = scaled.toarray()

column_names = scaling_check.named_steps["process_columns"].get_feature_names_out()
scaled_examples = pd.DataFrame(scaled, columns=column_names, index=examples.index)

display(pd.DataFrame({
    "Original income": examples["person_income"],
    "Scaled income": scaled_examples["numbers__person_income"].round(3),
    "Original loan amount": examples["loan_amnt"],
    "Scaled loan amount": scaled_examples["numbers__loan_amnt"].round(3),
}))

credit_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

credit_scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "balanced_accuracy": "balanced_accuracy",
    "roc_auc": "roc_auc",
}

def create_pipeline(preprocessor, classifier):
    return Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("classifier", clone(classifier)),
    ])

def grid_search(pipeline, parameters, X_train, y_train):
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameters,
        scoring=credit_scoring,
        refit="f1",
        cv=credit_cv,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)

    print("Best parameters:", search.best_params_)
    print("Best CV F1-score:", round(search.best_score_, 4))

    return search

def get_cv_results(search):
    results = pd.DataFrame(search.cv_results_)

    summary = results[[
        "params",
        "mean_test_precision",
        "mean_test_recall",
        "mean_test_f1",
        "std_test_f1",
        "mean_test_balanced_accuracy",
        "mean_test_roc_auc",
        "mean_fit_time",
        "mean_score_time",
    ]].copy()

    summary.columns = [
        "Parameters",
        "Precision",
        "Recall",
        "F1-score",
        "F1 Std",
        "Balanced Accuracy",
        "ROC-AUC",
        "Fit Time (s)",
        "Score Time (s)",
    ]

    return summary.round(4)

def plot_results(results, model_name):
    settings = results["Parameters"].apply(lambda p: ", ".join(f"{k.split(chr(95)*2)[-1]}={v}" for k, v in p.items()))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(settings, results["F1-score"], marker="o")
    axes[0].set_ylabel("Mean F1-score")

    axes[1].plot(settings, results["Fit Time (s)"], marker="o")
    axes[1].set_ylabel("Training time (seconds)")

    for ax in axes:
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle(model_name)
    plt.tight_layout()
    filename = {"Logistic Regression": "logistic_parameters", "k-NN": "knn_parameters"}[model_name]
    plt.savefig(f"figures/{filename}.png", dpi=150, bbox_inches="tight")
    plt.show()

def predict_holdout(search, X_test):
    best_model = search.best_estimator_

    start = perf_counter()
    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)[:, 1]
    end = perf_counter()

    prediction_time = end - start

    print("Prediction time:", round(prediction_time, 4), "seconds")

    return predictions, probabilities

def evaluate_model(y_test, predictions, probabilities, model_name):
    results = {
        "Classifier": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions),
        "F1-score": f1_score(y_test, predictions),
        "Balanced Accuracy": balanced_accuracy_score(y_test, predictions),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
    }

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["No Default", "Default"],
        cmap="Blues",
    )

    plt.title(model_name)
    filename = {"Logistic Regression": "logistic", "k-NN": "knn", "CatBoost": "catboost"}[model_name]
    plt.savefig(f"figures/{filename}_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()

    return results

def run_experiment(model_name, preprocessor, classifier, parameters):
    pipeline = create_pipeline(preprocessor, classifier)

    search = grid_search(pipeline, parameters, X_train, y_train)

    results = get_cv_results(search)
    display(results)

    if model_name != "CatBoost":
        plot_results(results, model_name)

    return search, results

logistic_parameters = {
    "classifier__C": [0.001, 0.01, 0.1, 1, 10, 100]
}

logistic_search, logistic_results = run_experiment(
    model_name="Logistic Regression",
    preprocessor=credit_preprocessor_scaled,
    classifier=LogisticRegression(max_iter=1000),
    parameters=logistic_parameters,
)

knn_parameters = {
    "classifier__n_neighbors": [1, 3, 5, 11, 21, 51]
}

knn_search, knn_results = run_experiment(
    model_name="k-NN",
    preprocessor=credit_preprocessor_scaled,
    classifier=KNeighborsClassifier(),
    parameters=knn_parameters,
)

catboost_parameters = [
    {
        "classifier__depth": [2, 4, 6, 8, 10, 12],
        "classifier__learning_rate": [0.1],
    },
    {
        "classifier__depth": [6],
        "classifier__learning_rate": [0.001, 0.01, 0.03, 0.05, 0.2],
    },
]

catboost_search, catboost_results = run_experiment(
    model_name="CatBoost",
    preprocessor=credit_preprocessor,
    classifier=CatBoostClassifier(
        iterations=200,
        random_seed=42,
        verbose=0,
        allow_writing_files=False,
    ),
    parameters=catboost_parameters,
)

# Extract parameter values from the results
catboost_plot = catboost_results.copy()

catboost_plot["Depth"] = catboost_plot["Parameters"].apply(
    lambda p: p["classifier__depth"]
)

catboost_plot["Learning Rate"] = catboost_plot["Parameters"].apply(
    lambda p: p["classifier__learning_rate"]
)

# Select results for each experiment
depth_results = catboost_plot[
    catboost_plot["Learning Rate"] == 0.1
].sort_values("Depth")

lr_results = catboost_plot[
    catboost_plot["Depth"] == 6
].sort_values("Learning Rate")

# Create four graphs
fig, axes = plt.subplots(2, 2, figsize=(10, 7))

depth_results.plot(
    x="Depth", y="F1-score", marker="o",
    ax=axes[0, 0], legend=False
)
axes[0, 0].set_title("Effect of Tree Depth")
axes[0, 0].set_ylabel("Mean F1-score")

depth_results.plot(
    x="Depth", y="Fit Time (s)", marker="o",
    ax=axes[0, 1], legend=False
)
axes[0, 1].set_title("Tree Depth vs Training Time")

lr_results.plot(
    x="Learning Rate", y="F1-score", marker="o",
    ax=axes[1, 0], legend=False
)
axes[1, 0].set_title("Effect of Learning Rate")
axes[1, 0].set_ylabel("Mean F1-score")

lr_results.plot(
    x="Learning Rate", y="Fit Time (s)", marker="o",
    ax=axes[1, 1], legend=False
)
axes[1, 1].set_title("Learning Rate vs Training Time")

for ax in axes[0]:
    ax.set_xticks(depth_results["Depth"])
for ax in axes[1]:
    ax.set_xscale("log")
    ax.set_xticks(lr_results["Learning Rate"], labels=[str(v) for v in lr_results["Learning Rate"]])
for ax in axes[:, 1]:
    ax.set_ylabel("Training time (seconds)")
plt.tight_layout()
plt.savefig("figures/catboost_parameters.png", dpi=150, bbox_inches="tight")
plt.show()

# Get the best configuration of each classifier
best_logistic = logistic_results.iloc[logistic_search.best_index_]
best_knn = knn_results.iloc[knn_search.best_index_]
best_catboost = catboost_results.iloc[catboost_search.best_index_]

# Combine the three results into one table
comparison = pd.DataFrame(
    [best_logistic, best_knn, best_catboost],
    index=["Logistic Regression", "k-NN", "CatBoost"]
)

display(comparison)

# Compare evaluation scores
comparison[
    ["Precision", "Recall", "F1-score", "Balanced Accuracy", "ROC-AUC"]
].plot(kind="bar", figsize=(10, 5))

plt.title("Cross-Validation Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("figures/cv_classifier_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# Logistic Regression
logistic_predictions, logistic_probabilities = predict_holdout(logistic_search, X_test)

logistic_holdout = evaluate_model(
    y_test, logistic_predictions, logistic_probabilities, "Logistic Regression"
)

# k-NN
knn_predictions, knn_probabilities = predict_holdout(knn_search, X_test)

knn_holdout = evaluate_model(
    y_test, knn_predictions, knn_probabilities, "k-NN"
)

# CatBoost
catboost_predictions, catboost_probabilities = predict_holdout(catboost_search, X_test)

catboost_holdout = evaluate_model(
    y_test, catboost_predictions, catboost_probabilities, "CatBoost"
)

# Compare holdout results
holdout_results = pd.DataFrame([
    logistic_holdout, knn_holdout, catboost_holdout
])

display(holdout_results.round(4))

fig, ax = plt.subplots(figsize=(7, 5))
for name, probabilities in [("Logistic Regression", logistic_probabilities), ("k-NN", knn_probabilities), ("CatBoost", catboost_probabilities)]:
    RocCurveDisplay.from_predictions(y_test, probabilities, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "--", color="gray", label="Random ranking")
ax.set_title("Holdout ROC curves")
ax.legend()
plt.tight_layout()
plt.savefig("figures/holdout_roc_curves.png", dpi=150, bbox_inches="tight")
plt.show()

validation_comparison = pd.DataFrame({
    "Classifier": comparison.index,
    "CV F1-score": [logistic_search.best_score_, knn_search.best_score_, catboost_search.best_score_],
    "Holdout F1-score": holdout_results.set_index("Classifier").loc[comparison.index, "F1-score"].values,
    "CV ROC-AUC": comparison["ROC-AUC"].values,
    "Holdout ROC-AUC": holdout_results.set_index("Classifier").loc[comparison.index, "ROC-AUC"].values,
})

for metric in ["F1-score", "ROC-AUC"]:
    validation_comparison[metric + " Difference"] = (
        validation_comparison["Holdout " + metric] - validation_comparison["CV " + metric]
    )

display(validation_comparison.round(4))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, metric in zip(axes, ["F1-score", "ROC-AUC"]):
    validation_comparison.set_index("Classifier")[["CV " + metric, "Holdout " + metric]].plot(kind="bar", ax=ax, rot=0)
    ax.set_title("Cross-Validation vs Holdout " + metric)
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig("figures/cv_vs_holdout.png", dpi=150, bbox_inches="tight")
plt.show()

def compare_scaling(model_name, classifier):
    rows = []

    for scaling, preprocessor in [
        ("With Scaling", credit_preprocessor_scaled),
        ("Without Scaling", credit_preprocessor),
    ]:
        pipeline = create_pipeline(preprocessor, classifier)

        scores = cross_validate(
            pipeline, X_train, y_train,
            cv=credit_cv,
            scoring=credit_scoring,
        )

        rows.append({
            "Classifier": model_name,
            "Scaling": scaling,
            "Precision": scores["test_precision"].mean(),
            "Recall": scores["test_recall"].mean(),
            "F1-score": scores["test_f1"].mean(),
            "Balanced Accuracy": scores["test_balanced_accuracy"].mean(),
            "ROC-AUC": scores["test_roc_auc"].mean(),
        })

    return pd.DataFrame(rows)


# Compare all three classifiers
scaling_results = pd.concat([
    compare_scaling("Logistic Regression", logistic_search.best_estimator_.named_steps["classifier"]),
    compare_scaling("k-NN", knn_search.best_estimator_.named_steps["classifier"]),
    compare_scaling("CatBoost", catboost_search.best_estimator_.named_steps["classifier"]),
], ignore_index=True)

display(scaling_results.round(4))

# Plot the effect of scaling
scaling_results.pivot(
    index="Classifier",
    columns="Scaling",
    values="F1-score"
).plot(kind="bar", figsize=(10, 5))

plt.title("Effect of Scaling on Classification Performance")
plt.ylabel("Mean F1-score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("figures/scaling_f1.png", dpi=150, bbox_inches="tight")
plt.show()

scaling_results.pivot(index="Classifier", columns="Scaling", values="ROC-AUC").plot(kind="bar", figsize=(10, 5), rot=0)
plt.title("Effect of Scaling on ROC-AUC")
plt.ylabel("Mean ROC-AUC")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("figures/scaling_roc_auc.png", dpi=150, bbox_inches="tight")
plt.show()

def compare_runtime(model_name, preprocessor, classifier):
    rows = []

    for size in [5000, 10000, 20000]:

        X_subset, _, y_subset, _ = train_test_split(
            X_train, y_train,
            train_size=size,
            random_state=42,
            stratify=y_train,
        )

        pipeline = create_pipeline(preprocessor, classifier)

        scores = cross_validate(
            pipeline, X_subset, y_subset,
            cv=credit_cv,
            scoring=credit_scoring,
        )

        rows.append({
            "Classifier": model_name,
            "Dataset Size": size,
            "Training Time (s)": scores["fit_time"].mean(),
            "F1-score": scores["test_f1"].mean(),
            "ROC-AUC": scores["test_roc_auc"].mean(),
            "Score Time (s)": scores["score_time"].mean(),
        })

    return pd.DataFrame(rows)


runtime_results = pd.concat([
    compare_runtime(
        "Logistic Regression", credit_preprocessor_scaled,
        logistic_search.best_estimator_.named_steps["classifier"]
    ),
    compare_runtime(
        "k-NN", credit_preprocessor_scaled,
        knn_search.best_estimator_.named_steps["classifier"]
    ),
    compare_runtime(
        "CatBoost", credit_preprocessor,
        catboost_search.best_estimator_.named_steps["classifier"]
    ),
], ignore_index=True)

display(runtime_results.round(4))

runtime_results.pivot(
    index="Dataset Size",
    columns="Classifier",
    values="Training Time (s)"
).plot(marker="o", figsize=(9, 5))

plt.title("Effect of Dataset Size on Training Time")
plt.ylabel("Mean training time (seconds)")
plt.xlabel("Available training samples")
plt.grid(alpha=0.3)
plt.savefig("figures/runtime_vs_size.png", dpi=150, bbox_inches="tight")
plt.show()

def verify_results(model_name, y_test, predictions):
    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    balanced_accuracy = (recall + tn / (tn + fp)) / 2

    return {
        "Classifier": model_name,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "Balanced Accuracy": balanced_accuracy,
    }


verification_results = pd.DataFrame([
    verify_results("Logistic Regression", y_test, logistic_predictions),
    verify_results("k-NN", y_test, knn_predictions),
    verify_results("CatBoost", y_test, catboost_predictions),
])

display(verification_results.round(4))

# Check against the previously calculated scores
metrics = ["Accuracy", "Precision", "Recall", "F1-score", "Balanced Accuracy"]

assert verification_results[metrics].round(4).equals(
    holdout_results[metrics].round(4)
)

print("Verification successful: All calculated scores match.")

# Verify ROC-AUC independently using ranks of the predicted probabilities.
for name, probabilities in [("Logistic Regression", logistic_probabilities), ("k-NN", knn_probabilities), ("CatBoost", catboost_probabilities)]:
    ranks = pd.Series(probabilities, index=y_test.index).rank(method="average")
    positives = (y_test == 1).sum()
    negatives = (y_test == 0).sum()
    auc = (ranks[y_test == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    reported = holdout_results.set_index("Classifier").loc[name, "ROC-AUC"]
    assert abs(auc - reported) < 1e-10
    print(name, "verified ROC-AUC:", round(auc, 4))

loan_predictions = X_test[
    ["person_age", "person_income", "loan_amnt", "loan_grade"]
].copy()

loan_predictions["Actual Default"] = y_test
loan_predictions["Predicted Default"] = catboost_predictions

loan_predictions["Default Probability"] = catboost_probabilities
display(loan_predictions.head(10))

loan_summary.to_csv("results/loan_outcomes.csv")
logistic_results.to_csv("results/logistic_parameters.csv", index=False)
knn_results.to_csv("results/knn_parameters.csv", index=False)
catboost_results.to_csv("results/catboost_parameters.csv", index=False)
comparison.to_csv("results/best_cv_models.csv")
holdout_results.to_csv("results/holdout_comparison.csv", index=False)
validation_comparison.to_csv("results/cv_vs_holdout.csv", index=False)
scaling_results.to_csv("results/scaling_comparison.csv", index=False)
runtime_results.to_csv("results/runtime_vs_size.csv", index=False)
verification_results.to_csv("results/verification.csv", index=False)
