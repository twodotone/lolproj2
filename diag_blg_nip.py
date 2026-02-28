import os
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_pipeline.data_loader import get_data
from src.features.elo import compute_all_elo
from src.features.stats import build_rolling_features

def run_diagnostic():
    print("Loading 2025 Data...")
    df = get_data()
    team_df = df[df["position"] == "team"].copy()
    
    # 1. ELO
    print("Computing ELO...")
    elo_dict, _ = compute_all_elo(team_df, by_league=True)
    
    # 2. Features
    print("Computing Rolling Features...")
    features_df = build_rolling_features(team_df, window=10)
    
    team_a = "Bilibili Gaming"
    team_b = "Ninjas in Pyjamas"
    
    print(f"\n======================================")
    print(f"      {team_a} vs {team_b}")
    print(f"======================================")
    
    print("\n--- 1. ELO Rating ---")
    print(f"{team_a}: {elo_dict.get(team_a, 1500):.1f}")
    print(f"{team_b}: {elo_dict.get(team_b, 1500):.1f}")
    
    # Extract specific rows
    latest_a = features_df[features_df["teamname"] == team_a].iloc[-1]
    latest_b = features_df[features_df["teamname"] == team_b].iloc[-1]
    
    print("\n--- 2. Rolling Form (Win Rate) ---")
    print(f"{team_a}: {latest_a['rolling_winrate']:.1%}")
    print(f"{team_b}: {latest_b['rolling_winrate']:.1%}")
    
    print("\n--- 3. Gold Difference at 15 Minutes ---")
    print(f"{team_a}: {latest_a.get('rolling_golddiffat15', 0):.0f} gold")
    print(f"{team_b}: {latest_b.get('rolling_golddiffat15', 0):.0f} gold")
    
    print("\n--- 4. Champion Pool Depth (Versatility) ---")
    print(f"{team_a}: {latest_a.get('rolling_unique_champions', 0):.0f} unique champions played")
    print(f"{team_b}: {latest_b.get('rolling_unique_champions', 0):.0f} unique champions played")
    
    print("\n--- 5. Conversion Ratio (Macro Execution) ---")
    gold15_a = max(latest_a.get("rolling_golddiffat15", 0), 100) / 1000.0
    gold15_b = max(latest_b.get("rolling_golddiffat15", 0), 100) / 1000.0
    ca = latest_a['rolling_winrate'] / gold15_a
    cb = latest_b['rolling_winrate'] / gold15_b
    print(f"{team_a}: {ca:.2f}")
    print(f"{team_b}: {cb:.2f}")

if __name__ == "__main__":
    run_diagnostic()
