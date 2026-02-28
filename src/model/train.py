"""
train.py — Machine Learning pipeline for building the LOL3 prediction engine.
Generates features, trains models, evaluates calibration, and saves artifacts.
"""

import os
import joblib
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score

from src.data_pipeline.data_loader import get_data, load_processed_matchups
from src.features.elo import compute_all_elo
from src.features.stats import build_rolling_features, build_matchup_dataset, ROLLING_METRICS


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARTIFACTS_DIR = os.path.join(ROOT, "model_artifacts")


def prepare_data():
    print("Looking for pre-computed matchups from offline pipeline...")
    matchups = load_processed_matchups()
    if not matchups.empty:
        print("Found processed matchups.parquet! Bypassing manual ETL.")
        return matchups
        
    print("Pre-calculated pipeline not found. Loading raw game data...")
    df = get_data()
    # Team DF is used for stats rolling
    team_df = df[(df["position"] == "team") & (df["result"].notna())].copy()
    
    print("Computing ELO history (pre-match logic)...")
    # Pass the FULL df (players + teams) so ELO can build rosters
    elo_dict, elo_history = compute_all_elo(df, by_league=True)
    
    print("Computing rolling statistical features...")
    features_df = build_rolling_features(team_df, elo_df=elo_history, window=10)
    
    print("Building matchup dataset...")
    matchups = build_matchup_dataset(features_df, elo_history)
    matchups.fillna(0, inplace=True)
    
    return matchups

def encode_draft_features(matchups: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    print("\nEncoding one-hot draft features...")
    champs = set()
    for i in range(1, 6):
        champs.update(matchups[f"blue_pick{i}"].dropna().unique())
        champs.update(matchups[f"red_pick{i}"].dropna().unique())
        
    champ_cols = []
    # Drop empty/nan if present
    champs = {c for c in champs if isinstance(c, str)}
    
    for c in champs:
        col_name = f"champ_{c}"
        champ_cols.append(col_name)
        
        blue_count = sum(matchups[f"blue_pick{i}"] == c for i in range(1, 6))
        red_count = sum(matchups[f"red_pick{i}"] == c for i in range(1, 6))
        
        matchups[col_name] = blue_count - red_count
        
    return matchups, champ_cols

def evaluate_model(name, model, X_test, y_test):
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)[:, 1]
    else:
        probs = model.predict(X_test)
        
    preds = (probs > 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    brier = brier_score_loss(y_test, probs)
    ll = log_loss(y_test, probs)
    print(f"--- {name} ---")
    print(f"Accuracy:    {acc:.3f}")
    print(f"Brier Score: {brier:.4f}")
    print(f"Log Loss:    {ll:.4f}")
    return brier


def train_and_save_model(matchups: pd.DataFrame, feature_cols: list, prefix: str):
    print(f"\n========== Training {prefix.upper()} Model ==========")
    
    for c in feature_cols:
        if c not in matchups.columns:
            print(f"Warning: {c} not found in output, omitting.")
    
    X = matchups[feature_cols]
    y = matchups["target_blue_win"]
    
    split_idx = int(len(matchups) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}\n")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    best_model = None
    best_brier = 999
    best_name = ""
    
    # Model 1: LR
    lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)
    lr.fit(X_train_scaled, y_train)
    brier_lr = evaluate_model("Logistic Regression", lr, X_test_scaled, y_test)
    if brier_lr < best_brier:
        best_brier = brier_lr
        best_model = lr
        best_name = "LogisticRegression"
    
    lr_calib = CalibratedClassifierCV(LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000), method='sigmoid', cv=5)
    lr_calib.fit(X_train_scaled, y_train)
    brier_lr_c = evaluate_model("Platt-Scaled Logistic Regression", lr_calib, X_test_scaled, y_test)
    if brier_lr_c < best_brier:
        best_brier = brier_lr_c
        best_model = lr_calib
        best_name = "Calibrated_LogisticRegression"
        
    if XGBClassifier is not None:
        xgb = XGBClassifier(eval_metric="logloss", max_depth=3, learning_rate=0.05, n_estimators=100)
        xgb.fit(X_train_scaled, y_train)
        brier_xgb = evaluate_model("XGBoost", xgb, X_test_scaled, y_test)
        
        xgb_calib = CalibratedClassifierCV(xgb, method='isotonic', cv=5)
        xgb_calib.fit(X_train_scaled, y_train)
        brier_xgb_c = evaluate_model("Isotonic-Scaled XGBoost", xgb_calib, X_test_scaled, y_test)
        
        if brier_xgb < best_brier:
            best_brier = brier_xgb
            best_model = xgb
            best_name = "XGBoost"
        if brier_xgb_c < best_brier:
            best_brier = brier_xgb_c
            best_model = xgb_calib
            best_name = "Calibrated_XGBoost"

    print(f"\nSaving {prefix} model: {best_name} (Brier: {best_brier:.4f})")
    joblib.dump(best_model, os.path.join(ARTIFACTS_DIR, f"{prefix}_model.pkl"))
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, f"{prefix}_scaler.pkl"))
    joblib.dump(feature_cols, os.path.join(ARTIFACTS_DIR, f"{prefix}_features.pkl"))
    
    if "LogisticRegression" in best_name:
        if hasattr(best_model, "coef_"):
            coefs = best_model.coef_[0]
            imp = sorted(zip(feature_cols, coefs), key=lambda x: abs(x[1]), reverse=True)
            print(f"\n{prefix} LR Weights (Top 10):")
            for f, w in imp[:10]:
                print(f"{w:8.3f} : {f}")


def train_pipeline():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    matchups = prepare_data()
    matchups.sort_values("date", inplace=True)
    print(f"\nTotal matchups parsed: {len(matchups)}")
    
    # 1. Base Model (Pre-Match)
    base_feature_cols = ["elo_diff"] + [f"diff_rolling_{m}" for m in ROLLING_METRICS] + ["diff_rolling_conversion_ratio", "diff_rolling_unique_champions"]
    train_and_save_model(matchups, base_feature_cols, "best")
    
    # 2. Draft Model (Live Draft)
    matchups, champ_cols = encode_draft_features(matchups)
    draft_feature_cols = base_feature_cols + champ_cols
    train_and_save_model(matchups, draft_feature_cols, "draft")

if __name__ == "__main__":
    train_pipeline()
