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
BASE_K = 32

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
    Walk through games chronologically and compute ELO updates.

    Parameters
    ----------
    games_df : DataFrame
        Team-level rows (position == 'team') with columns:
        gameid, date, teamname, side, result, totalgold, gamelength

    Returns
    -------
    elo_dict : {team_name: current_elo}
    elo_history : list of dicts with team, pre_match_elo, post_match_elo, date, gameid for ML
    """
    elos: dict[str, float] = {}
    history: list[dict] = []

    # Pair up games: group by gameid
    grouped = games_df.sort_values("date").groupby("gameid")

    for gameid, group in grouped:
        if len(group) != 2:
            continue  # skip malformed

        rows = group.sort_values("side")  # Blue first, Red second
        blue_row = rows.iloc[0]
        red_row = rows.iloc[1]

        blue_team = blue_row["teamname"]
        red_team = red_row["teamname"]

        # Initialize if new
        if blue_team not in elos:
            elos[blue_team] = STARTING_ELO
        if red_team not in elos:
            elos[red_team] = STARTING_ELO

        # PRE-MATCH ELO (The only fair feature for Machine Learning!)
        elo_blue_pre = elos[blue_team]
        elo_red_pre = elos[red_team]

        # Expected
        exp_blue = expected_win_prob(elo_blue_pre, elo_red_pre)
        exp_red = 1 - exp_blue

        # Actual
        blue_won = blue_row["result"] == 1
        actual_blue = 1.0 if blue_won else 0.0
        actual_red = 1.0 - actual_blue

        # Margin-of-victory K multiplier
        if blue_won:
            mov = _margin_multiplier(blue_row.get("totalgold", 0),
                                     red_row.get("totalgold", 0),
                                     blue_row.get("gamelength", 1800))
        else:
            mov = _margin_multiplier(red_row.get("totalgold", 0),
                                     blue_row.get("totalgold", 0),
                                     red_row.get("gamelength", 1800))

        k = BASE_K * mov

        # Update
        elo_blue_post = elo_blue_pre + k * (actual_blue - exp_blue)
        elo_red_post = elo_red_pre + k * (actual_red - exp_red)
        
        elos[blue_team] = elo_blue_post
        elos[red_team] = elo_red_post

        # Record history with EXPLICIT pre-match rating
        date = blue_row["date"]
        
        history.append({
            "gameid": gameid,
            "date": date,
            "team": blue_team, 
            "opponent": red_team,
            "pre_match_elo": round(elo_blue_pre, 1),
            "post_match_elo": round(elo_blue_post, 1),
            "opponent_pre_match_elo": round(elo_red_pre, 1)
        })
        history.append({
            "gameid": gameid,
            "date": date,
            "team": red_team, 
            "opponent": blue_team,
            "pre_match_elo": round(elo_red_pre, 1),
            "post_match_elo": round(elo_red_post, 1),
            "opponent_pre_match_elo": round(elo_blue_pre, 1)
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
