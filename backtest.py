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
from src.data_pipeline.data_loader import get_data

def run_backtest(target_league="LEC"):
    print(f"Loading ML Artifacts...")
    try:
        model = joblib.load(os.path.join(ARTIFACTS_DIR, "best_model.pkl"))
        scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "best_scaler.pkl"))
        feature_cols = joblib.load(os.path.join(ARTIFACTS_DIR, "best_features.pkl"))
    except FileNotFoundError:
        print("Model artifacts not found. Please run train.py first.")
        return

    print(f"Loading Historical Data...")
    df = get_data()

    # Filter to teams and the specific league
    team_df = df[(df["position"] == "team") & (df["league"] == target_league) & (df["result"].notna())].copy()
    
    if team_df.empty:
        print(f"No match data found for {target_league} in 2025.")
        return

    print(f"Total {target_league} team-rows found: {len(team_df)}")

    # Step-forward ELO initialization (all teams start at 1500)
    print("Computing Chronological ELO...")
    elo_dict, elo_history_df = compute_all_elo(df, by_league=True)

    # Step-forward Rolling Features (shifted by 1 to prevent leakage)
    print("Computing Rolling Features...")
    features_df = build_rolling_features(team_df, elo_df=elo_history_df, window=10)

    # Build row-wise matchups matching exactly the information available prior to each match instance
    print("Aligning Matchups...")
    matchups = build_matchup_dataset(features_df, elo_history_df)
    
    # We must drop rows that do not have all feature columns cleanly mapped yet (e.g. game 1 of season where previous data = NaN)
    # The rolling feature code fills early NA with 0, which is handled appropriately.
    
    # Filter final evaluation to target year (2025)
    # We still build ELO / Features using 2024 to warm up the stats, but we only SCORE on 2025
    matchups["date"] = pd.to_datetime(matchups["date"])
    matchups = matchups[matchups["date"].dt.year == 2025].copy()
    
    if matchups.empty:
        print(f"No match data found for {target_league} in 2025.")
        return
        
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

    # ==========================================
    # Bo3 Series Calibration
    # ==========================================
    matchups["pred_map_prob_blue"] = probs
    matchups["date_str"] = pd.to_datetime(matchups["date"]).dt.date.astype(str)
    
    def make_series_id(row):
        teams = tuple(sorted([row["blue_team"], row["red_team"]]))
        return f"{row['date_str']}_{teams[0]}_{teams[1]}"
        
    matchups["series_id"] = matchups.apply(make_series_id, axis=1)
    
    series_results = []
    
    # Filter for Best of 3s (where total maps played on the day between two teams is 2 or 3)
    # Note: LPL plays standard Bo3s. EWC played Bo3s. Let's just assume series length logic.
    for sid, group in matchups.groupby("series_id"):
        group = group.sort_values("date")
        
        # Use Game 1 pre-match evaluation as the baseline for the entire series
        game1 = group.iloc[0]
        team_a = game1["blue_team"]
        team_b = game1["red_team"]
        
        p_map_a = game1["pred_map_prob_blue"]
        
        # Apply the explicit Bo3 binomial formula: p^2 * (3 - 2p)
        # TEMPORARY: Disabled for bin output
        # p_bo3_a = (p_map_a ** 2) * (3 - 2 * p_map_a)
        p_bo3_a = p_map_a
        
        a_wins = 0
        b_wins = 0
        for _, row in group.iterrows():
            if row["blue_team"] == team_a:
                if row["target_blue_win"] == 1:
                    a_wins += 1
                else:
                    b_wins += 1
            else:
                if row["target_blue_win"] == 0:
                    a_wins += 1
                else:
                    b_wins += 1
                    
        total_games = a_wins + b_wins
        # For a Bo3, a team must win 2 games
        if a_wins == b_wins:
            continue # Ties (e.g. Bo2) don't resolve a winner
            
        a_won_series = 1 if a_wins > b_wins else 0
        
        series_results.append({
            "series_id": sid,
            "team_a": team_a,
            "team_b": team_b,
            "pred_bo3_prob_a": p_bo3_a,
            "a_won_series": a_won_series,
            "total_games": total_games
        })
        
    series_df = pd.DataFrame(series_results)
    
    print("\n\n=============================================")
    print("   Bo3 SERIES CALIBRATION")
    print("=============================================")
    print("How often do our predicted Bo3 series favorites actually win?")
    
    if not series_df.empty:
        series_fav_probs = np.maximum(series_df["pred_bo3_prob_a"], 1.0 - series_df["pred_bo3_prob_a"])
        # If pred_bo3_prob_a >= 0.5, Team A is favored. If a_won_series == 1, Team A won.
        series_fav_wins = (series_df["pred_bo3_prob_a"] >= 0.5) == (series_df["a_won_series"] == 1)
        
        bins = [0.5, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.0]
        
        print(f"\n{'Prob Range':<15} | {'N Series':<10} | {'Pred Bo3 Win %':<17} | {'Actual Series Win %'}")
        print("-" * 68)
        for i in range(len(bins)-1):
            low, high = bins[i], bins[i+1]
            mask = (series_fav_probs >= low) & (series_fav_probs < high)
            n = mask.sum()
            if n > 0:
                pred_mean = series_fav_probs[mask].mean()
                act_mean = series_fav_wins[mask].mean()
                diff = act_mean - pred_mean
                # Add highlighting if the model is underestimating the favorite
                indicator = "Over-performed!" if diff > 0 else ""
                print(f"{low*100:.0f}% - {high*100:.0f}%   | {n:<10} | {pred_mean:.1%}           | {act_mean:.1%} {indicator}")
                
        series_brier = brier_score_loss(series_df["a_won_series"], series_df["pred_bo3_prob_a"])
        series_acc = accuracy_score(series_df["a_won_series"], (series_df["pred_bo3_prob_a"] > 0.5).astype(int))
        print(f"\nOverall Series Accuracy: {series_acc:.2%}")
        print(f"Overall Series Brier:    {series_brier:.4f}")
        
        # Calculate total EDGE (Actual - Predicted) for favorites
        total_pred_wins = series_fav_probs.sum()
        total_actual_wins = series_fav_wins.sum()
        print(f"\nTotal Favored Series: {len(series_df)}")
        print(f"Expected Favorite Wins: {total_pred_wins:.1f}")
        print(f"Actual Favorite Wins:   {total_actual_wins}")
    else:
        print("No valid series found.")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_backtest(sys.argv[1])
    else:
        run_backtest("LEC")
