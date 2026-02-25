"""
backtest.py — Step-forward backtesting engine for the LOL3 ML pipeline.

Loads the legacy 2025 dataset and runs a pure historical sweep.
By relying on `stats.py` (which strictly shifts rolling averages) and
`elo.py` (which explicitly stores pre-match ELO updates), we can safely
evaluate the model's out-of-sample accuracy and calibration on an entire
season without data leakage.
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import brier_score_loss, accuracy_score

from src.features.elo import compute_all_elo
from src.features.stats import build_rolling_features, build_matchup_dataset, ROLLING_METRICS

ROOT = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(ROOT, "model_artifacts")
DATA_DIR = os.path.join(ROOT, "Data", "csv")
CSV_2025 = os.path.join(DATA_DIR, "2025_LoL_esports_match_data_from_OraclesElixir.csv")

def run_backtest(target_league="LEC"):
    print(f"Loading ML Artifacts...")
    try:
        model = joblib.load(os.path.join(ARTIFACTS_DIR, "best_model.pkl"))
        scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
        feature_cols = joblib.load(os.path.join(ARTIFACTS_DIR, "features.pkl"))
    except FileNotFoundError:
        print("Model artifacts not found. Please run train.py first.")
        return

    print(f"Loading 2025 Historical Data...")
    df = pd.read_csv(CSV_2025, low_memory=False)
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Filter to teams and the specific league
    team_df = df[(df["position"] == "team") & (df["league"] == target_league) & (df["result"].notna())].copy()
    
    if team_df.empty:
        print(f"No match data found for {target_league} in 2025.")
        return

    print(f"Total {target_league} team-rows found: {len(team_df)}")

    # Step-forward ELO initialization (all teams start at 1500)
    print("Computing Chronological ELO...")
    elo_dict, elo_history_df = compute_all_elo(team_df, by_league=False)

    # Step-forward Rolling Features (shifted by 1 to prevent leakage)
    print("Computing Rolling Features...")
    features_df = build_rolling_features(team_df, window=10)

    # Build row-wise matchups matching exactly the information available prior to each match instance
    print("Aligning Matchups...")
    matchups = build_matchup_dataset(features_df, elo_history_df)
    
    # We must drop rows that do not have all feature columns cleanly mapped yet (e.g. game 1 of season where previous data = NaN)
    # The rolling feature code fills early NA with 0, which is handled appropriately.
    X_ab = matchups[feature_cols].copy()
    
    # Generate side-neutral predictions!
    # X_ab evaluates Team A as Blue, Team B as Red
    # X_ba evaluates Team B as Blue, Team A as Red (which is just the mathematical inversion of difference metrics)
    X_ba = -X_ab
    
    X_scaled_ab = scaler.transform(X_ab)
    X_scaled_ba = scaler.transform(X_ba)
    
    print("Running Inferences...")
    if hasattr(model, "predict_proba"):
        prob_a_as_blue = model.predict_proba(X_scaled_ab)[:, 1]
        prob_b_as_blue = model.predict_proba(X_scaled_ba)[:, 1]
    else:
        # Fallback
        pred_a = model.predict(X_scaled_ab)
        pred_b = model.predict(X_scaled_ba)
        prob_a_as_blue = np.where(pred_a == 1, 0.9, 0.1)
        prob_b_as_blue = np.where(pred_b == 1, 0.9, 0.1)
        
    # Blue Side Win Probability (Neutralized)
    probs = (prob_a_as_blue + (1.0 - prob_b_as_blue)) / 2.0
    
    y_true = matchups["target_blue_win"].values
    
    brier = brier_score_loss(y_true, probs)
    preds = (probs > 0.5).astype(int)
    acc = accuracy_score(y_true, preds)
    
    print(f"\n=============================================")
    print(f"   BACKTEST RESULTS: 2025 {target_league}")
    print(f"=============================================")
    print(f"Total Matches:    {len(matchups)}")
    print(f"Overall Accuracy: {acc:.2%}")
    print(f"Brier Score:      {brier:.4f}")
    
    # Calibration analysis (Binning probabilities)
    print("\n--- Calibration Breakdown ---")
    print("How often do our N% favorites actually win?")
    
    # We will look at the explicit "Favorite" probability regardless of whether they are Blue or Red
    fav_probs = np.maximum(probs, 1.0 - probs)
    # True if the favorite won
    fav_wins = (fav_probs == probs) == (y_true == 1)
    
    bins = [0.5, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 1.0]
    
    print(f"{'Prob Range':<15} | {'N Matches':<10} | {'Predicted Win %':<17} | {'Actual Win %'}")
    print("-" * 65)
    for i in range(len(bins)-1):
        low, high = bins[i], bins[i+1]
        mask = (fav_probs >= low) & (fav_probs < high)
        n = mask.sum()
        if n > 0:
            pred_mean = fav_probs[mask].mean()
            act_mean = fav_wins[mask].mean()
            print(f"{low*100:.0f}% - {high*100:.0f}%   | {n:<10} | {pred_mean:.1%}           | {act_mean:.1%}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_backtest(sys.argv[1])
    else:
        run_backtest("LEC")
