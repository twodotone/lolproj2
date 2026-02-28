"""
elo.py — ELO rating engine tuned for LoL esports.

Refactored for LOL3 Machine Learning Pipeline:
  • Explicitly calculates and records `pre_match_elo` to prevent data leakage.
  • Output history DataFrame is suitable for joining against historical games.
"""

import math
import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STARTING_ELO = 1500
BASE_K = 16

# ---------------------------------------------------------------------------
# Core ELO math
# ---------------------------------------------------------------------------
def expected_win_prob(elo_a: float, elo_b: float) -> float:
    """Standard logistic expected-score formula."""
    return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400))


def _margin_multiplier(winner_gold: float, loser_gold: float,
                       game_length: float) -> float:
    """
    Scale K by how dominant the victory was.
    Uses gold differential as a % of average gold, capped to avoid runaway.
    """
    if pd.isna(winner_gold) or pd.isna(loser_gold) or winner_gold + loser_gold == 0:
        return 1.0
    gold_diff_pct = abs(winner_gold - loser_gold) / ((winner_gold + loser_gold) / 2)
    # Shorter games with big gold leads = more dominant
    length_factor = 1.0
    if not pd.isna(game_length) and game_length > 0:
        # Normalize around 30 min (1800s); shorter = slightly higher multiplier
        length_factor = max(0.8, min(1.3, 1800 / max(game_length, 600)))
    return max(1.0, min(2.5, (1 + math.log(1 + gold_diff_pct * 3)) * length_factor))


# ---------------------------------------------------------------------------
# Compute ELO for a set of games
# ---------------------------------------------------------------------------
def compute_elo(games_df: pd.DataFrame) -> tuple[dict[str, float], list[dict]]:
    """
    Walk through games chronologically and compute ELO updates for PLAYERS.
    A team's pre_match_elo is the average of its 5 starting players.
    Applies a soft reset between calendar years.

    Parameters
    ----------
    games_df : DataFrame
        Includes ALL rows (players and teams) with columns:
        gameid, date, teamname, playername, position, side, result, totalgold, gamelength

    Returns
    -------
    elo_dict : {player_name: current_elo}
    elo_history : list of dicts with team, pre_match_elo, post_match_elo, date, gameid for ML
    """
    # Track individual player ELOs
    elos: dict[str, float] = {}
    history: list[dict] = []
    
    # We need player rows to get Rosters, and team rows to get gold totals and results
    # Sort chronologically
    df_sorted = games_df.sort_values("date")
    grouped = df_sorted.groupby("gameid")
    
    current_year = None

    for gameid, group in grouped:
        # A full game should have 12 rows (10 players, 2 teams)
        team_rows = group[group["position"] == "team"]
        player_rows = group[group["position"] != "team"]
        
        if len(team_rows) != 2 or len(player_rows) != 10:
            continue  # Skip malformed data
            
        date = group["date"].iloc[0]
        game_year = date.year
        
        # Soft Reset Logic
        if current_year is None:
            current_year = game_year
        elif game_year > current_year:
            # New year! Pull everyone 35% toward the 1500 mean
            for p in elos:
                elos[p] = (elos[p] * 0.65) + (STARTING_ELO * 0.35)
            current_year = game_year

        # Separate Team Rows
        team_rows = team_rows.sort_values("side")  # Blue first, Red second
        blue_team_row = team_rows.iloc[0]
        red_team_row = team_rows.iloc[1]

        blue_team_name = blue_team_row["teamname"]
        red_team_name = red_team_row["teamname"]
        
        # Separate Player Rows
        blue_players = player_rows[player_rows["side"] == "Blue"]["playername"].tolist()
        red_players = player_rows[player_rows["side"] == "Red"]["playername"].tolist()
        
        # Initialize new players
        for p in blue_players + red_players:
            if p not in elos:
                elos[p] = STARTING_ELO
                
        # Calculate Team ELO as average of 5 players
        blue_pre_elos = [elos[p] for p in blue_players]
        red_pre_elos = [elos[p] for p in red_players]
        
        team_elo_blue_pre = sum(blue_pre_elos) / 5.0 if blue_pre_elos else STARTING_ELO
        team_elo_red_pre = sum(red_pre_elos) / 5.0 if red_pre_elos else STARTING_ELO

        # Expected
        exp_blue = expected_win_prob(team_elo_blue_pre, team_elo_red_pre)
        exp_red = 1 - exp_blue

        # Actual
        blue_won = blue_team_row["result"] == 1
        actual_blue = 1.0 if blue_won else 0.0
        actual_red = 1.0 - actual_blue

        # Margin-of-victory K multiplier (using Team gold)
        if blue_won:
            mov = _margin_multiplier(blue_team_row.get("totalgold", 0),
                                     red_team_row.get("totalgold", 0),
                                     blue_team_row.get("gamelength", 1800))
        else:
            mov = _margin_multiplier(red_team_row.get("totalgold", 0),
                                     blue_team_row.get("totalgold", 0),
                                     red_team_row.get("gamelength", 1800))

        # We increase K slightly since it distributes to 5 players instead of 1 org
        k = BASE_K * mov * 1.25

        # Update Players independently based on TEAM expectations vs results
        blue_elo_diff = k * (actual_blue - exp_blue)
        red_elo_diff = k * (actual_red - exp_red)
        
        for p in blue_players:
            elos[p] += blue_elo_diff
            
        for p in red_players:
            elos[p] += red_elo_diff

        team_elo_blue_post = team_elo_blue_pre + blue_elo_diff
        team_elo_red_post = team_elo_red_pre + red_elo_diff

        # Record TEAM history with EXPLICIT pre-match rating
        history.append({
            "gameid": gameid,
            "date": date,
            "team": blue_team_name, 
            "opponent": red_team_name,
            "pre_match_elo": round(team_elo_blue_pre, 1),
            "post_match_elo": round(team_elo_blue_post, 1),
            "opponent_pre_match_elo": round(team_elo_red_pre, 1)
        })
        history.append({
            "gameid": gameid,
            "date": date,
            "team": red_team_name, 
            "opponent": blue_team_name,
            "pre_match_elo": round(team_elo_red_pre, 1),
            "post_match_elo": round(team_elo_red_post, 1),
            "opponent_pre_match_elo": round(team_elo_blue_pre, 1)
        })

    return elos, history


def compute_all_elo(games_df: pd.DataFrame, by_league: bool = True
                    ) -> tuple[dict[str, float], pd.DataFrame]:
    """
    Compute ELO ratings, optionally per-league.

    Returns
    -------
    elo_dict : {team_name: current_elo}
    history_df : DataFrame with columns [gameid, date, team, opponent, pre_match_elo, post_match_elo, opponent_pre_match_elo, league]
    """
    all_elos: dict[str, float] = {}
    all_history: list[dict] = []

    if by_league:
        for league in games_df["league"].unique():
            league_games = games_df[games_df["league"] == league]
            elos, hist = compute_elo(league_games)
            all_elos.update(elos)
            for h in hist:
                h["league"] = league
            all_history.extend(hist)
    else:
        elos, hist = compute_elo(games_df)
        all_elos.update(elos)
        for h in hist:
            h["league"] = "Global"
        all_history.extend(hist)

    history_df = pd.DataFrame(all_history)
    if not history_df.empty:
        history_df.sort_values("date", inplace=True)
        history_df.reset_index(drop=True, inplace=True)

    return all_elos, history_df
