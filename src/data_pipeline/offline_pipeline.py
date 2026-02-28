"""
offline_pipeline.py — Batch ETL job to process LoL data offline.
Run this script to pre-calculate ELO and ML features instead of computing them live in the Streamlit app.
"""
import os
import joblib
import pandas as pd

from src.data_pipeline.data_loader import get_data, ROOT
from src.features.elo import compute_all_elo
from src.features.stats import build_rolling_features, build_matchup_dataset

PROCESSED_DIR = os.path.join(ROOT, "Data", "processed")

def run_pipeline():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    print("🚀 LOL3 Offline Pipeline Started...")
    
    print("1/6 Fetching / Loading Raw Data CSVs...")
    # force_csv=True ensures we pull from the latest raw text files, not a stale parquet
    df = get_data(force_csv=True)
    
    print("2/6 Generating Base Team DataFrames...")
    team_df = df[df["position"] == "team"].copy()
    
    print("3/6 Computing Player and Team ELOs...")
    # We pass the full df so ELO logic can trace rosters properly
    elo_dict, elo_history = compute_all_elo(df, by_league=True)
    
    print("4/6 Computing Rolling Statistical Features (EMA)...")
    # Features need the team dataframe and the pre-match ELO tracking
    features_df = build_rolling_features(team_df, elo_df=elo_history, window=10)
    
    print("5/6 Building Matchup Dataset for ML Training...")
    # Create the X/y pairs for the logistic regression models
    matchups = build_matchup_dataset(features_df, elo_history)
    matchups.fillna(0, inplace=True)
    
    print("6/6 Saving Artifacts to Disk...")
    # raw_data.pkl speeds up all basic frontend operations (standings, schedules)
    df.to_pickle(os.path.join(PROCESSED_DIR, "raw_data.pkl"))
    
    # Store ELOS and Features for `app.py` live matchup inference
    joblib.dump(elo_dict, os.path.join(PROCESSED_DIR, "elo_dict.pkl"))
    features_df.to_pickle(os.path.join(PROCESSED_DIR, "features_df.pkl"))
    
    # Store Matchups for `train.py`
    matchups.to_pickle(os.path.join(PROCESSED_DIR, "matchups.pkl"))
    
    print(f"✅ Offline Pipeline Complete! Artifacts saved to {PROCESSED_DIR}")

if __name__ == "__main__":
    run_pipeline()
