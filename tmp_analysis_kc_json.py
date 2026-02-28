import pandas as pd
import json
from src.data_pipeline.data_loader import get_data, load_processed_features

df = get_data()
team_df = df[df['position'] == 'team'].copy()

kc_games = team_df[team_df['teamname'] == 'Karmine Corp']
gx_games = team_df[team_df['teamname'].str.contains('GIANTX', case=False, na=False)]

mutual_games = set(kc_games['gameid']).intersection(set(gx_games['gameid']))

mg_df = team_df[team_df['gameid'].isin(mutual_games)].sort_values(['date', 'gameid', 'teamname'])
cols = ['date', 'teamname', 'result', 'side', 'gamelength', 'teamkills', 'teamdeaths', 'golddiffat15', 'dragons', 'barons', 'towers', 'firstblood']

features = load_processed_features()
kc_feat = features[features['teamname'] == 'Karmine Corp']
mkoi_feat = features[features['teamname'].str.contains('MKOI|Movistar|KOI', case=False, na=False) & (features['league'] == 'LEC')]

out = {}
if not mutual_games:
    out['kc_vs_gx'] = []
else:
    out['kc_vs_gx'] = mg_df.dropna(subset=['result'])[cols].tail(10).to_dict('records')

if not kc_feat.empty and not mkoi_feat.empty:
    kc_last = kc_feat.iloc[-1]
    mkoi_last = mkoi_feat.iloc[-1]
    out['kc_stats'] = kc_last[['date', 'rolling_winrate', 'rolling_golddiffat15', 'rolling_dragons', 'rolling_barons', 'rolling_towers', 'rolling_team kpm', 'rolling_firstblood']].to_dict()
    out['mkoi_stats'] = mkoi_last[['date', 'rolling_winrate', 'rolling_golddiffat15', 'rolling_dragons', 'rolling_barons', 'rolling_towers', 'rolling_team kpm', 'rolling_firstblood']].to_dict()

with open('tmp_kc_out.json', 'w') as f:
    json.dump(out, f, default=str, indent=2)
