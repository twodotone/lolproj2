"""
stats.py — Rolling statistical feature generation for the LOL3 ML pipeline.

Calculates pre-match rolling averages for key performance indicators.
Strictly shifts windows by 1 to ensure no future data leakage.
"""

import pandas as pd
import numpy as np


# Core metrics to generate rolling features for
ROLLING_METRICS = [
    "golddiffat15",
    "kills",
    "deaths",
    "dragons",
    "barons",
    "towers",
    "firstblood",
    "firstdragon",
    "firsttower",
    "earned gpm",
    "team kpm"
]

def build_rolling_features(games_df: pd.DataFrame, elo_df: pd.DataFrame = None, window: int = 10) -> pd.DataFrame:
    """
    Generate rolling statistical features for teams BEFORE a match occurs.
    
    Parameters
    ----------
    games_df : DataFrame
        Team-level rows (position == 'team') sorted chronologically.
    elo_df : DataFrame
        Output history_df from compute_all_elo to get opponent pre_match_elo for SoS multiplier.
    window : int
        Span for Exponential Moving Average.
        
    Returns
    -------
    DataFrame
        The original DataFrame with new `rolling_{metric}` columns appended.
    """
    df = games_df.copy()
    
    # Extract opponent ELO to apply Strength of Schedule (SoS) multiplier
    if elo_df is not None:
        df = pd.merge(
            df,
            elo_df[["gameid", "team", "opponent_pre_match_elo"]],
            left_on=["gameid", "teamname"],
            right_on=["gameid", "team"],
            how="left"
        )
        df["opponent_pre_match_elo"] = df["opponent_pre_match_elo"].fillna(1500)
    else:
        df["opponent_pre_match_elo"] = 1500
        
    # Apply SoS Multiplier to volume metrics
    df["sos_multiplier"] = df["opponent_pre_match_elo"] / 1500.0
    for metric in ROLLING_METRICS:
        if metric in df.columns:
            # We multiply the raw stat by the SoS Multiplier
            df[metric] = df[metric] * df["sos_multiplier"]
            
    # Ensure chronological order
    df = df.sort_values(by=["date", "gameid"]).reset_index(drop=True)
    
    # Store calculated columns to append later
    rolling_cols = {}
    for metric in ROLLING_METRICS:
        if metric in df.columns:
            rolling_cols[f"rolling_{metric}"] = pd.Series(index=df.index, dtype=float)
            
    # Also track rolling win rate (form)
    rolling_cols["rolling_winrate"] = pd.Series(index=df.index, dtype=float)
    rolling_cols["rolling_unique_champions"] = pd.Series(index=df.index, dtype=float)
    
    df = pd.concat([df, pd.DataFrame(rolling_cols)], axis=1)
    
    # Calculate group-by rolling averages per team
    grouped = df.groupby("teamname")
    
    for team, group in grouped:
        # Sort just in case
        group = group.sort_values("date")
        
        # We use shift(1) to strictly exclude the current row from its own EMA
        # This prevents data leakage (using game N's stats to predict game N)
        for metric in ROLLING_METRICS:
            if metric in group.columns:
                # Calculate Exponential Moving Average (EMA)
                roll_val = group[metric].shift(1).ewm(span=window, min_periods=1).mean()
                df.update(pd.DataFrame({f"rolling_{metric}": roll_val}))
                
        # Calculate recent win rate using EMA
        if "result" in group.columns:
            roll_wr = group["result"].shift(1).ewm(span=window, min_periods=1).mean()
            df.update(pd.DataFrame({"rolling_winrate": roll_wr}))
            
        # Calculate Champion Pool Depth over the shifted window
        pick_cols = [f"pick{i}" for i in range(1, 6)]
        if all(c in group.columns for c in pick_cols):
            champs_series = group[pick_cols].apply(lambda r: set(c for c in r if isinstance(c, str)), axis=1).values
            unique_counts = []
            for i in range(len(champs_series)):
                start = max(0, i - window)
                s = set()
                # Use only previous games (0 to i-1)
                for c_set in champs_series[start:i]:
                    s.update(c_set)
                unique_counts.append(len(s))
            df.update(pd.DataFrame({"rolling_unique_champions": pd.Series(unique_counts, index=group.index)}))
            
    # Fill NA for the very first game a team plays (no history)
    for col in rolling_cols.keys():
        if col in df.columns:
            df[col] = df[col].fillna(0)
            
    return df


def build_matchup_dataset(features_df: pd.DataFrame, elo_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot team-level rows into a matchup-level dataset for ML training.
    
    features_df: Output of build_rolling_features
    elo_df: Output history_df from compute_all_elo (contains pre_match_elo)
    """
    # Merge ELO into features
    df = pd.merge(
        features_df, 
        elo_df[["gameid", "team", "pre_match_elo", "opponent_pre_match_elo"]],
        left_on=["gameid", "teamname"],
        right_on=["gameid", "team"],
        how="left"
    )
    
    # Split into blue and red side
    blue = df[df["side"] == "Blue"].set_index("gameid")
    red = df[df["side"] == "Red"].set_index("gameid")
    
    common = blue.index.intersection(red.index)
    
    # Base columns
    matchups = pd.DataFrame({
        "date": blue.loc[common, "date"],
        "league": blue.loc[common, "league"],
        "blue_team": blue.loc[common, "teamname"],
        "red_team": red.loc[common, "teamname"],
        "target_blue_win": blue.loc[common, "result"].astype(int),
        
        # ELO features
        "blue_elo": blue.loc[common, "pre_match_elo"],
        "red_elo": red.loc[common, "pre_match_elo"],
        "elo_diff": blue.loc[common, "pre_match_elo"] - red.loc[common, "pre_match_elo"],
    }, index=common)
    
    # Draft features
    for i in range(1, 6):
        col = f"pick{i}"
        if col in blue.columns:
            matchups[f"blue_pick{i}"] = blue.loc[common, col]
            matchups[f"red_pick{i}"] = red.loc[common, col]
    
    # Add rolling stat differences (Blue - Red)
    for metric in ROLLING_METRICS:
        col = f"rolling_{metric}"
        diff_col = f"diff_{col}"
        if col in blue.columns:
            matchups[col + "_blue"] = blue.loc[common, col]
            matchups[col + "_red"] = red.loc[common, col]
            matchups[diff_col] = blue.loc[common, col] - red.loc[common, col]
            
    # Form difference
    matchups["diff_rolling_winrate"] = blue.loc[common, "rolling_winrate"] - red.loc[common, "rolling_winrate"]
    matchups["diff_rolling_unique_champions"] = blue.loc[common, "rolling_unique_champions"] - red.loc[common, "rolling_unique_champions"]
    
    # Closing factor: Conversion Ratio (Win Rate / max(0.1, Early Gold Lead in thousands))
    # This prevents teams with massive early game stats + terrible win rate from being favored
    blue_gold15 = np.maximum(blue.loc[common, "rolling_golddiffat15"], 100.0) / 1000.0
    red_gold15 = np.maximum(red.loc[common, "rolling_golddiffat15"], 100.0) / 1000.0
    
    matchups["rolling_conversion_ratio_blue"] = blue.loc[common, "rolling_winrate"] / blue_gold15
    matchups["rolling_conversion_ratio_red"] = red.loc[common, "rolling_winrate"] / red_gold15
    matchups["diff_rolling_conversion_ratio"] = matchups["rolling_conversion_ratio_blue"] - matchups["rolling_conversion_ratio_red"]
    
    # Drop rows missing ELO (can happen for very malformed data)
    matchups = matchups.dropna(subset=["blue_elo", "red_elo"]).reset_index(drop=True)
    
    return matchups
