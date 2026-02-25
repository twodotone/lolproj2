"""
diag_matchup.py

Dumps the raw features fed into the ML model for 
a specific matchup to understand the prediction.
"""
import sys
import pandas as pd
import joblib
import os

from src.data_pipeline.data_loader import get_data
from src.features.elo import compute_all_elo
from src.features.stats import build_rolling_features, ROLLING_METRICS

# Setup paths
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT)

ARTIFACTS_DIR = os.path.join(ROOT, "model_artifacts")

def main():
    if len(sys.argv) < 3:
        print("Usage: python diag_matchup.py 'Team A' 'Team B'")
        return

    team_a = sys.argv[1]
    team_b = sys.argv[2]

    print("Loading ML artifacts...")
    model = joblib.load(os.path.join(ARTIFACTS_DIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    feature_cols = joblib.load(os.path.join(ARTIFACTS_DIR, "features.pkl"))

    print("Loading data...")
    df = get_data()
    team_df = df[df["position"] == "team"].copy()
    
    print("Computing ELO...")
    elo_dict, elo_history = compute_all_elo(team_df, by_league=True)
    
    print("Computing Rolling Features...")
    features_df = build_rolling_features(team_df, elo_df=elo_history, window=10)

    blue_elo = elo_dict.get(team_a, 1500)
    red_elo = elo_dict.get(team_b, 1500)
    
    print(f"\n--- ELO ---")
    print(f"{team_a}: {blue_elo:.1f}")
    print(f"{team_b}: {red_elo:.1f}")
    
    a_rows = features_df[features_df["teamname"] == team_a]
    b_rows = features_df[features_df["teamname"] == team_b]
    
    if a_rows.empty or b_rows.empty:
        print(f"Could not find data for one or both teams in the dataset.")
        return
        
    latest_a = a_rows.iloc[-1]
    latest_b = b_rows.iloc[-1]
    
    row_ab = {
        "elo_diff": blue_elo - red_elo,
        "diff_rolling_winrate": latest_a["rolling_winrate"] - latest_b["rolling_winrate"],
    }
    
    row_ba = {
        "elo_diff": red_elo - blue_elo,
        "diff_rolling_winrate": latest_b["rolling_winrate"] - latest_a["rolling_winrate"],
    }
    
    import numpy as np
    val_a_conversion = latest_a["rolling_winrate"] / (np.maximum(latest_a.get("rolling_golddiffat15", 0), 100.0) / 1000.0)
    val_b_conversion = latest_b["rolling_winrate"] / (np.maximum(latest_b.get("rolling_golddiffat15", 0), 100.0) / 1000.0)
    
    row_ab["diff_rolling_conversion_ratio"] = val_a_conversion - val_b_conversion
    row_ba["diff_rolling_conversion_ratio"] = val_b_conversion - val_a_conversion
    
    print(f"\n--- Raw Rolling Metrics (Last 10 Games) ---")
    print(f"{'Metric':<25} | {team_a:<15} | {team_b:<15} | {'Diff'}")
    print("-" * 75)
    
    print(f"{'Win Rate':<25} | {latest_a['rolling_winrate']:<15.2f} | {latest_b['rolling_winrate']:<15.2f} | {row_ab['diff_rolling_winrate']:.2f}")
    print(f"{'Conversion Ratio':<25} | {val_a_conversion:<15.2f} | {val_b_conversion:<15.2f} | {row_ab['diff_rolling_conversion_ratio']:.2f}")
    
    for metric in ROLLING_METRICS:
        val_a = latest_a.get(f"rolling_{metric}", 0)
        val_b = latest_b.get(f"rolling_{metric}", 0)
        row_ab[f"diff_rolling_{metric}"] = val_a - val_b
        row_ba[f"diff_rolling_{metric}"] = val_b - val_a
        print(f"{metric:<25} | {val_a:<15.2f} | {val_b:<15.2f} | {val_a - val_b:.2f}")
    
    # Check feature importance & influence
    X_ab = pd.DataFrame([row_ab])[feature_cols]
    X_ba = pd.DataFrame([row_ba])[feature_cols]
    
    X_scaled_ab = scaler.transform(X_ab)
    X_scaled_ba = scaler.transform(X_ba)
    
    prob_a_as_blue = model.predict_proba(X_scaled_ab)[0, 1]
    prob_b_as_blue = model.predict_proba(X_scaled_ba)[0, 1]
    
    prob_a = (prob_a_as_blue + (1.0 - prob_b_as_blue)) / 2.0
    
    print(f"\n--- Model Prediction Breakdown ---")
    print(f"{team_a} Win Prob: {prob_a:.1%}")
    print(f"{team_b} Win Prob: {1 - prob_a:.1%}")
    
    if hasattr(model, "coef_"):
        coefs = model.coef_[0]
        # Calculate impact of each feature based on the primary orientation (Team A as Blue) for simplicity of debugging
        scaled_vals = X_scaled_ab[0]
        impacts = []
        for i, (col, w, val) in enumerate(zip(feature_cols, coefs, scaled_vals)):
            impacts.append((col, w, val, w * val))
            
        impacts.sort(key=lambda x: x[3], reverse=True)
        
        print(f"\nFeature Impact for Team A as Blue (Positive = Pushes {team_a}, Negative = Pushes {team_b}):")
        print(f"{'Feature':<30} | {'Weight'} | {'Scaled Val'} | {'Impact Score'}")
        print("-" * 75)
        for col, w, val, imp in impacts:
            if abs(imp) > 0.05:
                print(f"{col:<30} | {w:>6.3f} | {val:>10.3f} | {imp:>12.3f}")

if __name__ == "__main__":
    main()
