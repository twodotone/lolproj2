import pandas as pd
from src.data_pipeline.data_loader import get_data, load_processed_features

df = get_data()
team_df = df[df['position'] == 'team'].copy()

# Find the gameid for KC vs GiantX
kc_games = team_df[team_df['teamname'] == 'Karmine Corp']
gx_games = team_df[team_df['teamname'].str.contains('GIANTX', case=False, na=False)]

mutual_games = set(kc_games['gameid']).intersection(set(gx_games['gameid']))

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

if not mutual_games:
    print("No recent KC vs GiantX matches found in dataset.")
else:
    mg_df = team_df[team_df['gameid'].isin(mutual_games)].sort_values(['date', 'gameid', 'teamname'])
    cols = ['date', 'teamname', 'result', 'side', 'gamelength', 'teamkills', 'teamdeaths', 'golddiffat15', 'dragons', 'barons', 'towers', 'firstblood']
    print("--- KC vs GIANTX Matches ---")
    print(mg_df.dropna(subset=['result'])[cols].tail(10).to_string(index=False))

features = load_processed_features()
kc_feat = features[features['teamname'] == 'Karmine Corp']
mkoi_feat = features[features['teamname'].str.contains('MKOI|Movistar|KOI', case=False, na=False) & (features['league'] == 'LEC')]

if not kc_feat.empty and not mkoi_feat.empty:
    kc_last = kc_feat.iloc[-1]
    mkoi_last = mkoi_feat.iloc[-1]
    
    print("\n--- KC Recent Rolling Stats ---")
    print(kc_last[['date', 'rolling_winrate', 'rolling_golddiffat15', 'rolling_dragons', 'rolling_barons', 'rolling_towers', 'rolling_team kpm', 'rolling_firstblood']])
    
    print("\n--- MKOI Recent Rolling Stats ---")
    print(mkoi_last[['date', 'rolling_winrate', 'rolling_golddiffat15', 'rolling_dragons', 'rolling_barons', 'rolling_towers', 'rolling_team kpm', 'rolling_firstblood']])
