import pandas as pd
from src.data_pipeline.data_loader import get_data
from src.features.elo import compute_all_elo
from src.features.stats import build_rolling_features

df = get_data()
tg = df[df['position'] == 'team']

# The problem might be compute_all_elo is now run on the WHOLE df (players + teams)
# but in train.py, are we passing the full dataframe or just the team rows?
print("Running Elo...")
_, e_hist = compute_all_elo(df.head(100), by_league=False)

print("\te_hist cols:", e_hist.columns.tolist())
try:
    print("\tAttempting subset:", e_hist[["gameid", "team", "opponent_pre_match_elo"]].head(1))
except Exception as e:
    print("\tSubset Error:", e)

print("\n\nTesting Build Rolling Features...")
try:
    build_rolling_features(tg.head(200), e_hist, 10)
    print("Success!")
except Exception as e:
    import traceback
    traceback.print_exc()
