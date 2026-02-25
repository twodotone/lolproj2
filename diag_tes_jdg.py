"""
diag_tes_jdg.py

Dumps the raw features fed into the ML model for 
Top Esports vs JD Gaming to understand the prediction.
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
    print("Loading ML artifacts...")
    model = joblib.load(os.path.join(ARTIFACTS_DIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    feature_cols = joblib.load(os.path.join(ARTIFACTS_DIR, "features.pkl"))

    print("Loading data...")
    df = get_data()
    team_df = df[df["position"] == "team"].copy()
    
    print("Computing ELO...")
    elo_dict, _ = compute_all_elo(team_df, by_league=True)
    
    print("Computing Rolling Features...")
    features_df = build_rolling_features(team_df, window=10)

    team_a = "Top Esports"
    team_b = "JD Gaming"
    
    blue_elo = elo_dict.get(team_a, 1500)
    red_elo = elo_dict.get(team_b, 1500)
    
    print(f"\n--- ELO ---")
    print(f"Top Esports: {blue_elo:.1f}")
    print(f"JD Gaming:   {red_elo:.1f}")
    
    latest_a = features_df[features_df["teamname"] == team_a].iloc[-1]
    latest_b = features_df[features_df["teamname"] == team_b].iloc[-1]
    
    row = {
        "elo_diff": blue_elo - red_elo,
        "diff_rolling_winrate": latest_a["rolling_winrate"] - latest_b["rolling_winrate"],
    }
    
    print(f"\n--- Raw Rolling Metrics (Last 10 Games) ---")
    print(f"{'Metric':<25} | {'TES':<10} | {'JDG':<10} | {'Diff'}")
    print("-" * 65)
    
    print(f"{'Win Rate':<25} | {latest_a['rolling_winrate']:<10.2f} | {latest_b['rolling_winrate']:<10.2f} | {row['diff_rolling_winrate']:.2f}")
    
    for metric in ROLLING_METRICS:
        val_a = latest_a.get(f"rolling_{metric}", 0)
        val_b = latest_b.get(f"rolling_{metric}", 0)
        diff = val_a - val_b
        row[f"diff_rolling_{metric}"] = diff
        print(f"{metric:<25} | {val_a:<10.2f} | {val_b:<10.2f} | {diff:.2f}")
    
    # Check feature importance & influence
    X = pd.DataFrame([row])[feature_cols]
    X_scaled = scaler.transform(X)
    
    prob_a = model.predict_proba(X_scaled)[0, 1]
    
    print(f"\n--- Model Prediction Breakdown ---")
    print(f"TES Win Prob: {prob_a:.1%}")
    print(f"JDG Win Prob: {1 - prob_a:.1%}")
    
    if hasattr(model, "coef_"):
        coefs = model.coef_[0]
        # Calculate impact of each feature for this specific prediction
        # impact = weight * scaled_feature_value
        scaled_vals = X_scaled[0]
        impacts = []
        for i, (col, w, val) in enumerate(zip(feature_cols, coefs, scaled_vals)):
            impacts.append((col, w, val, w * val))
            
        impacts.sort(key=lambda x: x[3], reverse=True)
        
        print("\nFeature Impact for this prediction (Positive = Pushes TES, Negative = Pushes JDG):")
        print(f"{'Feature':<30} | {'Weight'} | {'Scaled Val'} | {'Impact Score'}")
        print("-" * 75)
        for col, w, val, imp in impacts:
            if abs(imp) > 0.05:
                print(f"{col:<30} | {w:>6.3f} | {val:>10.3f} | {imp:>12.3f}")

if __name__ == "__main__":
    main()
