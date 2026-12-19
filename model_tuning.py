import joblib
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import pandas as pd
from churun_pipeline import build_pipeline

# Load training data
X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv").squeeze("columns")

# Display training data information
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("\nTarget distribution:")
print(y_train.value_counts())

# Get Ali's pipeline
pipeline = build_pipeline()

print("\nPipeline:")
print(pipeline)
# Create stratified 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Create dummy baseline
dummy = DummyClassifier(strategy="most_frequent")

# Evaluate dummy classifier
dummy_scores = cross_val_score(
    dummy,
    X_train,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

print("\nDummy Classifier Results:")
print("Fold scores:", dummy_scores)
print("Mean ROC-AUC:", dummy_scores.mean())
PARAM_GRID = [
    {
        "model": [
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        ],
        "model__C": [0.01, 0.1, 1, 10]
    },
    {
        "model": [
            RandomForestClassifier(
                class_weight="balanced",
                random_state=42
            )
        ],
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 6, 12],
        "model__min_samples_leaf": [1, 5]
    }
]

print("\nParameter grid created successfully!")
# Create GridSearchCV
search = GridSearchCV(
    estimator=pipeline,
    param_grid=PARAM_GRID,
    scoring="roc_auc",
    cv=cv,
    n_jobs=1,
    verbose=2,
    refit=True,
    error_score="raise"
)
# Train and tune the models
print("\nStarting GridSearchCV...")

search.fit(X_train, y_train)

# Get the best pipeline
best_model = search.best_estimator_

# Display results
print("\nGridSearchCV completed!")

print("\nBest Model:")
print(best_model.named_steps["model"])

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest CV ROC-AUC:")
print(search.best_score_)
# Convert CV results into a DataFrame
results = pd.DataFrame(search.cv_results_)

# Select important columns
cv_table = results[
    [
        "rank_test_score",
        "params",
        "mean_test_score",
        "std_test_score"
    ]
].copy()

# Sort according to model ranking
cv_table = cv_table.sort_values("rank_test_score")

# Rename columns
cv_table = cv_table.rename(columns={
    "rank_test_score": "Rank",
    "params": "Parameters",
    "mean_test_score": "Mean ROC-AUC",
    "std_test_score": "Std ROC-AUC"
})

# Display results
print("\nCross-Validation Results:")
print(cv_table.to_string(index=False))

# Save results in CSV file
cv_table.to_csv("cv_results.csv", index=False)

print("\nCV results saved successfully!")
# Save the best trained pipeline
joblib.dump(best_model, "best_model.joblib")

print("\nBest trained pipeline saved successfully!")

# Verify that the saved pipeline can be loaded
loaded_model = joblib.load("best_model.joblib")

print("\nLoaded Model:")
print(loaded_model.named_steps["model"])