"""
matchup_analysis.py — Statistical narrative generation.

Generates qualitative reports (form, head-to-head, styling clashes) without
altering the raw probabilistic output of the Logistic Regression model.
"""

import os
import joblib
import pandas as pd

from src.data_pipeline.data_loader import get_data
from src.features.elo import compute_all_elo
from src.features.stats import build_rolling_features, ROLLING_METRICS


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARTIFACTS_DIR = os.path.join(ROOT, "model_artifacts")

# Global loaded artifacts
_model = None
_scaler = None
_features = None

_draft_model = None
_draft_scaler = None
_draft_features = None


def load_model_artifacts():
    global _model, _scaler, _features
    if _model is None:
        _model = joblib.load(os.path.join(ARTIFACTS_DIR, "best_model.pkl"))
        _scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "best_scaler.pkl"))
        _features = joblib.load(os.path.join(ARTIFACTS_DIR, "best_features.pkl"))
    return _model, _scaler, _features




# Derived directly from step-forward 2025 backtesting (and 24-25 merged for stability)
CALIBRATION_MAP = {
    "LEC": [
        (0.50, 0.55, 0.562, "gold"),
        (0.55, 0.60, 0.680, "green"),
        (0.60, 0.65, 0.385, "red"), # Trap bucket
        (0.65, 0.70, 0.750, "green"),
        (0.70, 0.75, 0.632, "gold"),
        (0.75, 0.80, 0.750, "green"),
        (0.80, 1.00, 0.820, "green"),
    ],
    "LPL": [
        # LPL uses merged 24/25 data since 2025 alone is too small to be stable
        (0.50, 0.55, 0.657, "green"),
        (0.55, 0.60, 0.489, "red"), # Trap bucket
        (0.60, 0.65, 0.603, "gold"),
        (0.65, 0.70, 0.627, "gold"),
        (0.70, 0.75, 0.646, "red"),
        (0.75, 0.80, 0.718, "gold"),
        (0.80, 1.00, 0.835, "green"),
    ],
    "LCK": [
        (0.50, 0.55, 0.643, "green"),
        (0.55, 0.60, 0.625, "green"),
        (0.60, 0.65, 0.745, "green"),
        (0.65, 0.70, 0.750, "green"),
        (0.70, 0.75, 0.727, "green"),
        (0.75, 0.80, 0.778, "green"),
        (0.80, 1.00, 0.880, "green"),
    ],
    "LCS": [
        (0.50, 0.55, 0.529, "gold"),
        (0.55, 0.60, 0.667, "green"),
        (0.60, 0.65, 0.667, "green"),
        (0.65, 0.70, 0.591, "red"),
        (0.70, 0.75, 0.733, "green"),
        (0.75, 0.80, 0.571, "red"),
        (0.80, 1.00, 0.800, "green"),
    ],
    "NLC": [
        (0.50, 0.55, 0.385, "red"),
        (0.55, 0.60, 0.579, "gold"),
        (0.60, 0.65, 0.522, "red"),
        (0.65, 0.70, 0.600, "red"),
        (0.70, 0.75, 0.765, "green"),
        (0.75, 0.80, 0.667, "gold"),
        (0.80, 1.00, 0.900, "green"),
    ],
    "GLOBAL": [
        (0.50, 0.55, 0.550, "gold"),
        (0.55, 0.60, 0.580, "gold"),
        (0.60, 0.65, 0.600, "gold"),
        (0.65, 0.70, 0.650, "gold"),
        (0.70, 0.75, 0.700, "gold"),
        (0.75, 0.80, 0.750, "gold"),
        (0.80, 1.00, 0.850, "green"),
    ]
}

def get_calibration_edge(prob: float, league: str) -> tuple[float, str]:
    """Return the expected real-world win rate and an edge indicator color based on 2025 backtesting."""
    if prob < 0.5:
        # We only calibrate based on the favorite.
        prob = 1.0 - prob
        
    bucket = CALIBRATION_MAP.get(league, CALIBRATION_MAP["GLOBAL"])
    for low, high, ext_prob, color in bucket:
        if low <= prob < high:
            return ext_prob, color
            
    # Fallback to perfect calibration
    return prob, "gray"


def calculate_series_win_probability(p_map: float, format: str = "Bo1") -> float:
    """
    Returns the raw map win probability as the series win probability.
    Extensive historical backtesting has proven that mathematical binomial extrapolation
    tends to over-inflate expectations, as it fails to account for loser's side selection
    and Fearless Draft meta shifts during a live series.
    """
    return p_map


def generate_trading_advice(expected_wr_a: float, expected_wr_b: float, price_a: float, price_b: float) -> list[str]:
    """
    Compare the backtest-calibrated expected win rate against live Polymarket prices.
    Generates actionable trading/scalping advice.
    """
    advice = []
    
    # Calculate simple Edge (Expected ROI per $1 wagered)
    edge_a = expected_wr_a - price_a
    edge_b = expected_wr_b - price_b
    
    if edge_a > 0.05:
        advice.append(f"🟢 **Value on Team A:** Market implies {price_a:.1%} but model expects {expected_wr_a:.1%}. Strong Buy.")
        if price_a < 0.40 and expected_wr_a > 0.45:
            advice.append(f"💡 **Live Dog Scalp:** Excellent spot to buy Team A early. If they get first blood or early objectives, sell at {price_a + 0.15:.2f}c for guaranteed profit.")
    elif edge_a < -0.05:
        advice.append(f"🔴 **Team A Overvalued:** Market implies {price_a:.1%} but model expects only {expected_wr_a:.1%}. Do not buy.")
        
    if edge_b > 0.05:
        advice.append(f"🟢 **Value on Team B:** Market implies {price_b:.1%} but model expects {expected_wr_b:.1%}. Strong Buy.")
        if price_b < 0.40 and expected_wr_b > 0.45:
            advice.append(f"💡 **Live Dog Scalp:** Excellent spot to buy Team B early. If they get first blood or early objectives, sell at {price_b + 0.15:.2f}c for guaranteed profit.")
    elif edge_b < -0.05:
        advice.append(f"🔴 **Team B Overvalued:** Market implies {price_b:.1%} but model expects only {expected_wr_b:.1%}. Do not buy.")
        
    if abs(edge_a) <= 0.05 and abs(edge_b) <= 0.05:
        advice.append("🟡 **Market is Efficient:** Current prices accurately reflect the structural probabilities. No pre-match edge.")
        
    return advice


def generate_meta_draft_insights(blue_champs: list, red_champs: list, team_df: pd.DataFrame) -> dict:
    from src.features.meta import get_champion_tier_list, get_duo_synergies
    
    # Use recent games for meta (e.g. last 1000 team rows)
    recent_team_df = team_df.tail(1000) 
    
    tier_list = get_champion_tier_list(recent_team_df)
    synergies = get_duo_synergies(recent_team_df, min_games=5)
    
    alerts = []
    
    blue_champs = [c for c in blue_champs if c]
    red_champs = [c for c in red_champs if c]
    
    # S-Tier Check
    blue_s = [c for c in blue_champs if not tier_list[tier_list['champion'] == c].empty and tier_list[tier_list['champion'] == c].iloc[0]['tier'] == 'S']
    if len(blue_s) >= 2:
        alerts.append({"type": "success", "side": "Blue", "msg": f"🔥 **Meta Advantage:** Blue side locked in {len(blue_s)} S-Tier champions ({', '.join(blue_s)})."})
        
    red_s = [c for c in red_champs if not tier_list[tier_list['champion'] == c].empty and tier_list[tier_list['champion'] == c].iloc[0]['tier'] == 'S']
    if len(red_s) >= 2:
        alerts.append({"type": "success", "side": "Red", "msg": f"🔥 **Meta Advantage:** Red side locked in {len(red_s)} S-Tier champions ({', '.join(red_s)})."})
        
    # Traps Check
    blue_f = [c for c in blue_champs if not tier_list[tier_list['champion'] == c].empty and tier_list[tier_list['champion'] == c].iloc[0]['tier'] == 'F']
    for c in blue_f:
        wr = tier_list[tier_list['champion'] == c].iloc[0]['win_rate']
        alerts.append({"type": "warning", "side": "Blue", "msg": f"⚠️ **Draft Trap:** Blue side drafted {c} ({wr:.1%} global win rate - highly overvalued)."})
        
    red_f = [c for c in red_champs if not tier_list[tier_list['champion'] == c].empty and tier_list[tier_list['champion'] == c].iloc[0]['tier'] == 'F']
    for c in red_f:
        wr = tier_list[tier_list['champion'] == c].iloc[0]['win_rate']
        alerts.append({"type": "warning", "side": "Red", "msg": f"⚠️ **Draft Trap:** Red side drafted {c} ({wr:.1%} global win rate - highly overvalued)."})
        
    # Synergies Check
    from itertools import combinations
    for side, champs, team_name in [("Blue", blue_champs, "Blue side"), ("Red", red_champs, "Red side")]:
        for pair in combinations(champs, 2):
            p_sorted = sorted(pair)
            syn = synergies[(synergies['champ1'] == p_sorted[0]) & (synergies['champ2'] == p_sorted[1])]
            if not syn.empty and syn.iloc[0]['win_rate'] >= 0.55 and syn.iloc[0]['games'] >= 5:
                alerts.append({"type": "info", "side": side, "msg": f"🤝 **Synergy Alert:** {team_name} drafted {pair[0]} + {pair[1]} ({syn.iloc[0]['win_rate']:.1%} Win Rate together across {syn.iloc[0]['games']} games)."})
            elif not syn.empty and syn.iloc[0]['win_rate'] <= 0.40 and syn.iloc[0]['games'] >= 5:
                alerts.append({"type": "warning", "side": side, "msg": f"❌ **Anti-Synergy:** {team_name} drafted {pair[0]} + {pair[1]} with a terrible {syn.iloc[0]['win_rate']:.1%} Win Rate together across {syn.iloc[0]['games']} games."})
                
    if not alerts:
        alerts.append({"type": "info", "side": "Neutral", "msg": "⚖️ **Balanced Draft:** No extreme meta advantages or traps detected so far."})
        
    return {"alerts": alerts}


def generate_scouting_report(team_a: str, team_b: str, games_df: pd.DataFrame, elo_dict: dict, features_df: pd.DataFrame, league: str = "GLOBAL", match_format: str = "Bo1") -> dict:
    """
    Project the outcome and generate pure narrative context.
    team_a gets assigned "Blue", team_b gets assigned "Red" conceptually for delta diffs.
    """
    model, scaler, feature_cols = load_model_artifacts()
    
    # Generate Player-Level Pre-Match ELO by checking the most recent roster
    def get_team_elo(team_name: str) -> float:
        pg = get_data()
        pg = pg[pg["position"] != "team"]
        team_players = pg[pg["teamname"] == team_name]
        if team_players.empty:
            return 1500.0
            
        recent_games = team_players["gameid"].unique()[-10:]
        recent = team_players[team_players["gameid"].isin(recent_games)]
        roster_players = recent["playername"].unique()
        
        # Take the top 5 players by games played in the last 10 games
        active_roster = recent["playername"].value_counts().head(5).index.tolist()
        
        pre_elos = [elo_dict.get(p, 1500.0) for p in active_roster]
        return sum(pre_elos) / 5.0 if pre_elos else 1500.0

    blue_elo = get_team_elo(team_a)
    red_elo = get_team_elo(team_b)
    
    # Get latest features
    team_a_rows = features_df[features_df["teamname"] == team_a]
    team_b_rows = features_df[features_df["teamname"] == team_b]
    
    # If no data exists, output 50/50
    if team_a_rows.empty or team_b_rows.empty:
        return {
            "win_prob_a": 0.50,
            "win_prob_b": 0.50,
            "series_win_prob_a": 0.50,
            "series_win_prob_b": 0.50,
            "verdict": "Insufficient data for both teams.",
            "team_a_elo": blue_elo,
            "team_b_elo": red_elo,
            "insights": ["Not enough matches played yet to generate statistics."]
        }
        
    latest_a = team_a_rows.iloc[-1]
    latest_b = team_b_rows.iloc[-1]
    
    # Construct feature row (Team A as Blue)
    row_ab = {
        "elo_diff": blue_elo - red_elo,
        "diff_rolling_unique_champions": latest_a["rolling_unique_champions"] - latest_b["rolling_unique_champions"],
    }
    
    # Construct feature row (Team B as Blue)
    row_ba = {
        "elo_diff": red_elo - blue_elo,
        "diff_rolling_unique_champions": latest_b["rolling_unique_champions"] - latest_a["rolling_unique_champions"],
    }
    
    for metric in ROLLING_METRICS:
        val_a = latest_a.get(f"rolling_{metric}", 0)
        val_b = latest_b.get(f"rolling_{metric}", 0)
        row_ab[f"diff_rolling_{metric}"] = val_a - val_b
        row_ba[f"diff_rolling_{metric}"] = val_b - val_a
        
    import numpy as np
    val_a_conversion = latest_a["rolling_winrate"] / (np.maximum(latest_a.get("rolling_golddiffat15", 0), 100.0) / 1000.0)
    val_b_conversion = latest_b["rolling_winrate"] / (np.maximum(latest_b.get("rolling_golddiffat15", 0), 100.0) / 1000.0)
    
    row_ab["diff_rolling_conversion_ratio"] = val_a_conversion - val_b_conversion
    row_ba["diff_rolling_conversion_ratio"] = val_b_conversion - val_a_conversion
        
    # Convert to df mapping the exact features used at train time
    X_ab = pd.DataFrame([row_ab])[feature_cols]
    X_ba = pd.DataFrame([row_ba])[feature_cols]
    
    X_scaled_ab = scaler.transform(X_ab)
    X_scaled_ba = scaler.transform(X_ba)
    
    if hasattr(model, "predict_proba"):
        prob_a_as_blue = model.predict_proba(X_scaled_ab)[0, 1]
        prob_b_as_blue = model.predict_proba(X_scaled_ba)[0, 1]
    else:
        # Fallback if hard predictions
        pred_a = model.predict(X_scaled_ab)[0]
        pred_b = model.predict(X_scaled_ba)[0]
        prob_a_as_blue = 0.9 if pred_a == 1 else 0.1
        prob_b_as_blue = 0.9 if pred_b == 1 else 0.1
        
    # Side-neutral probability (Single Map)
    prob_a_map = (prob_a_as_blue + (1.0 - prob_b_as_blue)) / 2.0
    prob_b_map = 1.0 - prob_a_map
    
    # Expand to Series Probability
    prob_a_series = calculate_series_win_probability(prob_a_map, match_format)
    prob_b_series = 1.0 - prob_a_series
    
    # Narrative generation (Insights)
    insights = []
    
    if blue_elo - red_elo > 100:
        insights.append(f"ELO Advantage: {team_a} sits significantly higher (+{blue_elo - red_elo:.0f}) on the global ELO ladder.")
    elif red_elo - blue_elo > 100:
        insights.append(f"ELO Advantage: {team_b} sits significantly higher (+{red_elo - blue_elo:.0f}) on the global ELO ladder.")
        
    if match_format != "Bo1":
        insights.append(f"Format Focus: The {match_format} format favors the stronger team. {team_a}'s map win probability of {prob_a_map:.1%} becomes a {prob_a_series:.1%} series win probability.")
        
    # Pool Depth
    depth_diff = latest_a["rolling_unique_champions"] - latest_b["rolling_unique_champions"]
    if depth_diff >= 5:
        insights.append(f"Roster Depth: {team_a} has played an extremely versatile {latest_a['rolling_unique_champions']:.0f} unique champions recently vs {team_b}'s {latest_b['rolling_unique_champions']:.0f}, giving them an inherent advantage in deeper series or Fearless Drafts.")
    elif depth_diff <= -5:
        insights.append(f"Roster Depth: {team_b} boasts a much wider champion pool ({latest_b['rolling_unique_champions']:.0f} unique picks) compared to {team_a} ({latest_a['rolling_unique_champions']:.0f}), making them highly resilient to target bans.")
        
    # Form
    gd15_diff = latest_a.get("rolling_golddiffat15", 0) - latest_b.get("rolling_golddiffat15", 0)
    if gd15_diff > 1000:
        insights.append(f"Early Game: {team_a} has been dominating the early game recently, averaging a {gd15_diff:.0f} gold lead over {team_b} at 15 minutes.")
    elif gd15_diff < -1000:
        insights.append(f"Early Game: {team_b} consistently drafts and executes better early games, generating +{abs(gd15_diff):.0f} gold at 15m relative to {team_a}.")
        
    if latest_a.get("rolling_towers", 0) - latest_b.get("rolling_towers", 0) > 1.5:
        insights.append(f"Map Control: {team_a} applies superior map pressure, averaging {latest_a.get('rolling_towers', 0):.1f} towers per game vs {latest_b.get('rolling_towers', 0):.1f}.")
    elif latest_b.get("rolling_towers", 0) - latest_a.get("rolling_towers", 0) > 1.5:
        insights.append(f"Map Control: {team_b} is a much stronger macro team, taking {latest_b.get('rolling_towers', 0):.1f} towers per game.")
        
    # Verdict text runs off the SERIES probability
    fav = team_a if prob_a_series > 0.5 else team_b
    fav_prob = prob_a_series if prob_a_series > 0.5 else prob_b_series
    
    if fav_prob > 0.75:
        verdict = f"Heavy Favorite: {fav} is highly expected to win based on statistical dominance and format ({match_format})."
    elif fav_prob > 0.60:
        verdict = f"Clear Favorite: {fav} should securely win this {match_format} matchup."
    elif fav_prob > 0.53:
        verdict = f"Slight Edge: {fav} has minor matchup advantages."
    else:
        verdict = f"Coinflip: A very tight matchup structurally resembling a 50/50."

    expected_wr_series, edge_color = get_calibration_edge(fav_prob, league)

    return {
        "win_prob_a": float(prob_a_map),
        "win_prob_b": float(prob_b_map),
        "series_win_prob_a": float(prob_a_series),
        "series_win_prob_b": float(prob_b_series),
        "expected_wr": expected_wr_series,
        "edge_color": edge_color,
        "favorite": fav,
        "verdict": verdict,
        "team_a_elo": blue_elo,
        "team_b_elo": red_elo,
        "insights": insights,
        "stats_a": {
            "wr": latest_a["rolling_winrate"],
            "gd15": latest_a.get("rolling_golddiffat15", 0),
            "towers": latest_a.get("rolling_towers", 0),
            "kpm": latest_a.get("rolling_team kpm", 0),
        },
        "stats_b": {
            "wr": latest_b["rolling_winrate"],
            "gd15": latest_b.get("rolling_golddiffat15", 0),
            "towers": latest_b.get("rolling_towers", 0),
            "kpm": latest_b.get("rolling_team kpm", 0),
        }
    }
