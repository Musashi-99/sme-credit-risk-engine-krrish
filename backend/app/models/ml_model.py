"""
ML Model: XGBoost-based SME default prediction with SHAP explainability.
"""

import os
import pickle
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve
import shap

from app.data.synthetic import generate_sme_records, get_feature_columns, get_dataframe

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
METRICS_PATH = os.path.join(os.path.dirname(__file__), "metrics.pkl")

_model = None
_explainer = None
_metrics = None
_optimal_threshold = 0.5


def train_model():
    """Train XGBoost model on synthetic SME data with hyperparameter tuning."""
    global _model, _explainer, _metrics, _optimal_threshold

    print("Generating 5000 synthetic records...")
    records = generate_sme_records(n=5000, seed=42)
    df = pd.DataFrame(records)
    feature_cols = get_feature_columns()

    X = df[feature_cols]
    y = df["is_default"]
    
    # Check default rate
    default_rate = y.mean()
    print(f"Dataset Default Rate: {default_rate*100:.2f}%")

    # Train/Test split
    # Since we are using StratifiedKFold in RandomizedSearchCV, we shouldn't use train_test_split for GridSearchCV itself, but we should keep a hold-out test set for final metrics.
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Class imbalance handling
    scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)

    xgb_estimator = xgb.XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        use_label_encoder=False,
        scale_pos_weight=scale_pos_weight
    )

    # Hyperparameter grids
    param_grid = {
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'n_estimators': [100, 200, 300],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9]
    }

    # Stratified 5-Fold cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    print("Running RandomizedSearchCV...")
    random_search = RandomizedSearchCV(
        estimator=xgb_estimator,
        param_distributions=param_grid,
        n_iter=15,
        scoring='roc_auc',
        cv=cv,
        verbose=1,
        random_state=42,
        n_jobs=-1
    )

    random_search.fit(X_train, y_train)
    best_model = random_search.best_estimator_

    # Predict probabilities for train and test (for thresholding and overfitting check)
    y_train_proba = best_model.predict_proba(X_train)[:, 1]
    y_test_proba = best_model.predict_proba(X_test)[:, 1]

    # Implement threshold optimization
    best_threshold = 0.5
    best_f1 = 0
    for thresh in np.arange(0.1, 0.9, 0.05):
        thresh_preds = (y_test_proba >= thresh).astype(int)
        f1 = f1_score(y_test, thresh_preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh

    _optimal_threshold = round(float(best_threshold), 2)
    y_pred = (y_test_proba >= best_threshold).astype(int)

    # Calculate metrics
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, thresholds = roc_curve(y_test, y_test_proba)

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_test_proba), 4),
        "train_roc_auc": round(roc_auc_score(y_train, y_train_proba), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score": round(best_f1, 4),
        "optimal_threshold": _optimal_threshold,
        "confusion_matrix": cm.tolist(),
        "roc_curve": {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist()
        },
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_features": len(feature_cols),
        "feature_names": feature_cols,
    }

    # Feature Importance
    importance = best_model.feature_importances_
    sorted_idx = np.argsort(importance)[::-1]
    feature_importance = [
        {"feature": feature_cols[i], "importance": round(float(importance[i]), 4)}
        for i in sorted_idx
    ]
    metrics["feature_importance"] = feature_importance

    # Save model and metrics
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_model, f)
    with open(METRICS_PATH, "wb") as f:
        pickle.dump(metrics, f)

    _model = best_model
    _explainer = shap.TreeExplainer(best_model)
    _metrics = metrics

    print("\n" + "="*40)
    print("MODEL EVALUATION SUMMARY")
    print("="*40)
    print(f"Optimal Threshold : {_optimal_threshold}")
    print(f"ROC-AUC           : {metrics['roc_auc']:.4f}")
    print(f"Train ROC-AUC     : {metrics['train_roc_auc']:.4f}")
    print(f"F1 Score          : {metrics['f1_score']:.4f}")
    print(f"Precision         : {metrics['precision']:.4f}")
    print(f"Recall            : {metrics['recall']:.4f}")
    print(f"Confusion Matrix  :\n{cm}")
    print("="*40)

    return metrics


def get_model():
    """Load or train the model."""
    global _model, _explainer
    if _model is not None:
        return _model

    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
        _explainer = shap.TreeExplainer(_model)
    else:
        train_model()

    return _model


def get_metrics():
    """Get model performance metrics."""
    global _metrics
    if _metrics is not None:
        return _metrics

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "rb") as f:
            _metrics = pickle.load(f)
        return _metrics

    train_model()
    return _metrics


def predict_default(features: dict) -> dict:
    """
    Predict default probability for a single SME.

    Args:
        features: dict with keys matching feature_columns

    Returns:
        dict with default_probability and risk_category
    """
    model = get_model()
    metrics = get_metrics()
    feature_cols = get_feature_columns()
    threshold = metrics.get('optimal_threshold', 0.5)

    X = pd.DataFrame([features])[feature_cols]
    proba = model.predict_proba(X)[0][1]
    proba = round(float(proba), 4)

    if proba < (threshold * 0.5):
        category = "Low"
    elif proba < threshold:
        category = "Medium"
    else:
        category = "High"

    return {
        "default_probability": proba,
        "risk_category": category,
    }


def get_shap_explanation(features: dict) -> dict:
    """
    Get SHAP feature contributions for a single SME prediction.

    Returns:
        dict with feature names, shap_values, and base_value
    """
    global _explainer
    model = get_model()
    if _explainer is None:
        _explainer = shap.TreeExplainer(model)

    feature_cols = get_feature_columns()
    X = pd.DataFrame([features])[feature_cols]

    shap_values = _explainer.shap_values(X)

    # Handle both binary and multi-class output shapes
    if isinstance(shap_values, list):
        sv = shap_values[1][0]  # class 1 (default)
    elif len(shap_values.shape) == 3:
        sv = shap_values[0, :, 1]
    else:
        sv = shap_values[0]

    contributions = []
    for i, col in enumerate(feature_cols):
        contributions.append({
            "feature": col,
            "value": round(float(X.iloc[0][col]), 4),
            "shap_value": round(float(sv[i]), 4),
        })

    # Sort by absolute SHAP value descending
    contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    base_value = float(_explainer.expected_value)
    if isinstance(_explainer.expected_value, np.ndarray):
        base_value = float(_explainer.expected_value[1])

    return {
        "contributions": contributions,
        "base_value": round(base_value, 4),
    }
