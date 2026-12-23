"""Abdullah's final evaluation. Use only in an isolated, trusted environment."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import train_test_split

COMMIT = "87e4b6873913e3c2f615821e1a913c3a7765ba38"
MODEL_HASH = "1a8be3a6ea86e10d6baa364f5e7008d96624908f784363795eae57c5bc818df1"
DATA_HASH = "59d5f15b72d45cffa00636b6937ac2519849e3662603371d4d9f29583be1514e"


def verified_split(root):
    # Pin the full data too. A change to a test row could leave training unchanged.
    raw = (root / "cleaned_churn_data.csv").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != DATA_HASH:
        raise ValueError("Cleaned data differs from the reviewed snapshot.")
    data = pd.read_csv(io.BytesIO(raw))
    train, test = train_test_split(data, test_size=0.20, random_state=42,
                                   stratify=data["Churn"])
    train = train.reset_index(drop=True)
    # Exact comparison includes column names, types, row order and labels.
    if not train.drop(columns="Churn").equals(pd.read_csv(root / "X_train.csv")):
        raise ValueError("Training features or order differ. Stop before scoring.")
    if not train[["Churn"]].equals(pd.read_csv(root / "y_train.csv")):
        raise ValueError("Training labels or order differ. Stop before scoring.")
    return test.drop(columns="Churn"), test["Churn"]


def evaluate(root, out):
    if out.exists():
        raise FileExistsError(f"Check existing results in {out}. No repeat scoring.")
    if sklearn.__version__ != "1.10.0":
        raise RuntimeError("Use scikit-learn 1.10.0, matching the saved pipeline.")
    features, truth = verified_split(root)
    # Joblib can execute code. Only load the reviewed bytes in isolation.
    saved = (root / "best_model.joblib").read_bytes()
    if hashlib.sha256(saved).hexdigest() != MODEL_HASH:
        raise ValueError("Unexpected model. Do not load it.")
    pipeline = joblib.load(io.BytesIO(saved))
    if list(pipeline.feature_names_in_) != list(features) or list(pipeline.classes_) != [0, 1]:
        raise ValueError("Unexpected feature schema or class order.")

    # Reserve the output directory before the single prediction pass.
    out.mkdir()
    probabilities = pipeline.predict_proba(features)
    # Same decision rule as forest.predict, including ties going to class 0.
    predicted = pipeline.classes_[np.argmax(probabilities, axis=1)]
    report = classification_report(truth, predicted, output_dict=True, zero_division=0)
    counts = confusion_matrix(truth, predicted, labels=[0, 1])
    metrics = dict(commit=COMMIT, model_sha256=MODEL_HASH, sklearn=sklearn.__version__,
                   test_rows=len(truth), positive_class=1,
                   roc_auc=roc_auc_score(truth, probabilities[:, 1]),
                   precision=report["1"]["precision"], recall=report["1"]["recall"],
                   f1=report["1"]["f1-score"], confusion_matrix=counts.tolist(),
                   classification_report=report)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    table = classification_report(truth, predicted, target_names=["Stayed", "Churned"],
                                  digits=4, zero_division=0)
    (out / "classification_report.txt").write_text(table, encoding="utf8")
    # The original already includes fitted preprocessing and the classifier.
    (out / "churn_pipeline.joblib").write_bytes(saved)
    plot = ConfusionMatrixDisplay(counts, display_labels=["Stayed", "Churned"])
    plot.plot(cmap="Blues", values_format="d", colorbar=False)
    plot.ax_.set_title("Customer churn | Held-out customers", pad=14)
    plt.savefig(out / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close()
    print(f"ROC-AUC {metrics['roc_auc']:.4f}", table, counts, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Path to the team repository")
    evaluate(parser.parse_args().repo, Path("evaluation_results"))
