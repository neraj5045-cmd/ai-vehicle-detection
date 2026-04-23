"""
train_model.py — Train Eye State Classification Model
=======================================================
Trains a machine learning model to classify eye state (open vs. closed)
using geometric features extracted from facial landmarks.

This script:
  1. Generates a synthetic dataset (or loads a real one if available)
  2. Trains multiple classifiers (SVM, Random Forest, Logistic Regression)
  3. Compares ML accuracy with rule-based EAR threshold
  4. Saves the best model to ml/model.pkl

Usage:
    python -m ml.train_model

Or from the project root:
    python ml/train_model.py
"""

import os
import sys
import pickle
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.preprocess import generate_synthetic_dataset, get_feature_names
from utils.config import ML_MODEL_PATH


def train_and_evaluate():
    """
    Train multiple models, evaluate them, and save the best one.
    """
    print("=" * 65)
    print("  EYE STATE CLASSIFIER - TRAINING PIPELINE")
    print("=" * 65)

    # ── Step 1: Generate / Load Dataset ──────────────────────────
    print("\n[1/5] Generating synthetic dataset...")
    X, y = generate_synthetic_dataset(n_samples=3000, random_state=42)
    print(f"  Dataset size: {len(y)} samples")
    print(f"  Features:     {X.shape[1]} ({', '.join(get_feature_names())})")
    print(f"  Open eyes:    {int(np.sum(y == 0))} samples")
    print(f"  Closed eyes:  {int(np.sum(y == 1))} samples")

    # ── Step 2: Split Data ───────────────────────────────────────
    print("\n[2/5] Splitting into train/test sets (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Training: {len(y_train)} samples")
    print(f"  Testing:  {len(y_test)} samples")

    # ── Step 3: Train Multiple Models ────────────────────────────
    print("\n[3/5] Training classifiers...")

    models = {
        "SVM (RBF Kernel)": Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42))
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=1.0, random_state=42, max_iter=1000))
        ]),
    }

    results = {}
    best_model_name = None
    best_accuracy = 0

    for name, model in models.items():
        print(f"\n  Training: {name}...")

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")

        # Fit on full training set
        model.fit(X_train, y_train)

        # Evaluate on test set
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        results[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "model": model,
        }

        if acc > best_accuracy:
            best_accuracy = acc
            best_model_name = name

        print(f"    CV Accuracy:   {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
        print(f"    Test Accuracy: {acc:.4f}")
        print(f"    Precision:     {prec:.4f}")
        print(f"    Recall:        {rec:.4f}")
        print(f"    F1 Score:      {f1:.4f}")

    # ── Step 4: Compare with Rule-Based EAR ──────────────────────
    print("\n[4/5] Comparing with rule-based EAR threshold...")
    threshold = 0.25
    y_pred_rule = (X_test[:, 0] < threshold).astype(int)  # Feature 0 = avg_ear
    rule_acc = accuracy_score(y_test, y_pred_rule)
    rule_f1 = f1_score(y_test, y_pred_rule)

    print(f"\n  Rule-Based EAR (threshold={threshold}):")
    print(f"    Accuracy: {rule_acc:.4f}")
    print(f"    F1 Score: {rule_f1:.4f}")

    print(f"\n  Best ML Model: {best_model_name}")
    print(f"    Accuracy: {best_accuracy:.4f}")
    print(f"    Improvement over rule-based: {(best_accuracy - rule_acc)*100:+.2f}%")

    # ── Step 5: Save Best Model ──────────────────────────────────
    print(f"\n[5/5] Saving best model ({best_model_name})...")
    os.makedirs(os.path.dirname(ML_MODEL_PATH), exist_ok=True)
    with open(ML_MODEL_PATH, "wb") as f:
        pickle.dump(results[best_model_name]["model"], f)
    print(f"  Saved to: {ML_MODEL_PATH}")

    # ── Summary Table ────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  RESULTS SUMMARY")
    print("=" * 65)
    print(f"  {'Model':<25} {'Accuracy':>10} {'F1':>10} {'CV Mean':>10}")
    print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10}")

    print(f"  {'Rule-Based EAR':<25} {rule_acc:>10.4f} {rule_f1:>10.4f} {'N/A':>10}")
    for name, r in results.items():
        marker = " *" if name == best_model_name else ""
        print(f"  {name:<25} {r['accuracy']:>10.4f} {r['f1']:>10.4f} {r['cv_mean']:>10.4f}{marker}")

    print(f"\n  * = Best model (saved to model.pkl)")
    print("=" * 65)

    # ── Confusion Matrix for Best Model ──────────────────────────
    best_model = results[best_model_name]["model"]
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    print(f"\n  Confusion Matrix ({best_model_name}):")
    print(f"                  Predicted Open  Predicted Closed")
    print(f"  Actual Open     {cm[0][0]:>14}  {cm[0][1]:>16}")
    print(f"  Actual Closed   {cm[1][0]:>14}  {cm[1][1]:>16}")

    print(f"\n  Full Classification Report:")
    print(classification_report(y_test, y_pred_best, target_names=["Open", "Closed"]))

    return best_model


if __name__ == "__main__":
    train_and_evaluate()
