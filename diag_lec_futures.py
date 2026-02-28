import os
import sys
import pandas as pd
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_pipeline.data_loader import get_data
from src.features.elo import compute_all_elo
from src.features.stats import build_rolling_features
from src.inference.matchup_analysis import generate_scouting_report

def run_simulation():
    df = get_data()
    team_df = df[df["position"] == "team"].copy()
    elo_dict, elo_history = compute_all_elo(team_df, by_league=True)
    features_df = build_rolling_features(team_df, window=10)
    
    # Standardizing names from OE dataset
    teams = ["G2 Esports", "Karmine Corp", "Movistar KOI", "GiantX"]
    
    print("=== Current ELO Standings ===")
    for t in teams:
        print(f"{t}: {elo_dict.get(t, 1500):.1f}")
        
    print("\n=== Matchup Projections (Bo5) ===")
    
    # Store all Bo5 probabilities in a dictionary
    probs = {}
    for i in range(len(teams)):
        for j in range(len(teams)):
            if i != j:
                t1 = teams[i]
                t2 = teams[j]
                report = generate_scouting_report(t1, t2, team_df, elo_dict, features_df, match_format="Bo5")
                probs[f"{t1}_beat_{t2}"] = report["win_prob_a"]
                
    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            t1 = teams[i]
            t2 = teams[j]
            print(f"{t1} vs {t2} (Bo5):")
            print(f"  {t1}: {probs[f'{t1}_beat_{t2}']:.1%}")
            print(f"  {t2}: {probs[f'{t2}_beat_{t1}']:.1%}")
            
    print("\n=== Tournament Win Probability (Assumed Semifinals: G2 vs GX, KC vs KOI) ===")
    # Assume 1v4 (G2 vs GX) and 2v3 (KC vs KOI) for standard semifinals
    
    # Semi 1: G2 vs GX
    p_g2_finals = probs["G2 Esports_beat_GiantX"]
    p_gx_finals = probs["GiantX_beat_G2 Esports"]
    
    # Semi 2: KC vs KOI
    p_kc_finals = probs["Karmine Corp_beat_Movistar KOI"]
    p_koi_finals = probs["Movistar KOI_beat_Karmine Corp"]
    
    # Finals
    p_g2_wins_tourney = p_g2_finals * (p_kc_finals * probs["G2 Esports_beat_Karmine Corp"] + p_koi_finals * probs["G2 Esports_beat_Movistar KOI"])
    p_kc_wins_tourney = p_kc_finals * (p_g2_finals * probs["Karmine Corp_beat_G2 Esports"] + p_gx_finals * probs["Karmine Corp_beat_GiantX"])
    p_koi_wins_tourney = p_koi_finals * (p_g2_finals * probs["Movistar KOI_beat_G2 Esports"] + p_gx_finals * probs["Movistar KOI_beat_GiantX"])
    p_gx_wins_tourney = p_gx_finals * (p_kc_finals * probs["GiantX_beat_Karmine Corp"] + p_koi_finals * probs["GiantX_beat_Movistar KOI"])
    
    results = {
        "G2 Esports": p_g2_wins_tourney,
        "Karmine Corp": p_kc_wins_tourney,
        "Movistar KOI": p_koi_wins_tourney,
        "GiantX": p_gx_wins_tourney
    }
    
    # Print Value vs Polymarket
    # Polymarket Quotes: G2 (62c), KC (27.2c), KOI (11.8c), GiantX (3.2c)
    pm = {
        "G2 Esports": 0.62,
        "Karmine Corp": 0.272,
        "Movistar KOI": 0.118,
        "GiantX": 0.032
    }
    
    total_model_prob = sum(results.values())
    
    for t in teams:
        model_prob = results[t] / total_model_prob # Normalize slightly just in case
        market_prob = pm[t]
        edge = model_prob - market_prob
        print(f"{t}: Model={model_prob:.1%} | Market={market_prob:.1%} | Edge={edge:+.1%}")

if __name__ == "__main__":
    run_simulation()
