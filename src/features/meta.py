import pandas as pd
import numpy as np
from itertools import combinations

def get_champion_tier_list(team_df: pd.DataFrame, min_presence_pct: float = 0.05) -> pd.DataFrame:
    """
    Analyzes pick/ban rates and win rates to define the current meta tiers.
    team_df: filtered dataframe of team rows (e.g. recent patches or all data)
    """
    total_games = team_df["gameid"].nunique()
    if total_games == 0:
        return pd.DataFrame()
        
    temp_df = team_df.drop(columns=["champion"], errors="ignore")
    picks = pd.melt(temp_df, id_vars=['gameid', 'result'], value_vars=[f'pick{i}' for i in range(1, 6)], value_name='champion').dropna(subset=['champion'])
    bans = pd.melt(temp_df, id_vars=['gameid'], value_vars=[f'ban{i}' for i in range(1, 6)], value_name='champion').dropna(subset=['champion'])
    
    # Calculate Picks & Wins
    pick_stats = picks.groupby('champion').agg(
        picks=('gameid', 'count'),
        wins=('result', 'sum')
    ).reset_index()
    
    # Calculate Bans
    ban_stats = bans.groupby('champion').agg(
        bans=('gameid', 'count')
    ).reset_index()
    
    # Merge
    stats = pd.merge(pick_stats, ban_stats, on='champion', how='outer').fillna(0)
    stats['picks'] = stats['picks'].astype(int)
    stats['wins'] = stats['wins'].astype(int)
    stats['bans'] = stats['bans'].astype(int)
    
    stats['presence'] = (stats['picks'] + stats['bans']) / total_games
    stats['win_rate'] = np.where(stats['picks'] > 0, stats['wins'] / stats['picks'], 0.0)
    
    # Filter by minimum presence
    stats = stats[stats['presence'] >= min_presence_pct].copy()
    
    def assign_tier(row):
        # S-Tier: High Presence (>30%) and High WR (>52%)
        if row['presence'] >= 0.30 and row['win_rate'] >= 0.52:
            return "S"
        # F-Tier (Trap): High Presence (>20%) and Low WR (<48%)
        elif row['presence'] >= 0.20 and row['win_rate'] <= 0.48:
            return "F"
        else:
            return "A" if row['win_rate'] >= 0.50 else "B"
            
    stats['tier'] = stats.apply(assign_tier, axis=1)
    
    # Sort S -> A -> B -> F
    tier_order = {"S": 1, "A": 2, "B": 3, "F": 4}
    stats["_order"] = stats["tier"].map(tier_order)
    stats = stats.sort_values(by=['_order', 'presence'], ascending=[True, False]).drop(columns=["_order"])
    return stats.reset_index(drop=True)


def get_duo_synergies(team_df: pd.DataFrame, min_games: int = 10) -> pd.DataFrame:
    """
    Calculates WR for every 2-champion pair picked by the same team.
    """
    picks_cols = [f'pick{i}' for i in range(1, 6)]
    # Drop rows without at least 2 picks
    picks_df = team_df[['gameid', 'result'] + picks_cols]
    
    pair_records = []
    
    for _, row in picks_df.iterrows():
        champs = [row[col] for col in picks_cols if isinstance(row[col], str) and row[col]]
        champs = sorted(champs) # Sort so A-B is same as B-A
        res = row['result']
        for pair in combinations(champs, 2):
            pair_records.append({
                'champ1': pair[0],
                'champ2': pair[1],
                'win': res
            })
            
    if not pair_records:
        return pd.DataFrame()
        
    pairs_df = pd.DataFrame(pair_records)
    synergy = pairs_df.groupby(['champ1', 'champ2']).agg(
        games=('win', 'count'),
        wins=('win', 'sum')
    ).reset_index()
    
    synergy['win_rate'] = synergy['wins'] / synergy['games']
    
    # Filter min games
    synergy = synergy[synergy['games'] >= min_games].copy()
    return synergy.sort_values(by=['win_rate', 'games'], ascending=[False, False]).reset_index(drop=True)
