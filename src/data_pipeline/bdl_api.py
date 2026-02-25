"""
bdl_api.py — Client for the Ball Don't Lie League of Legends API.

Docs: https://lol.balldontlie.io
Provides teams, tournaments, matches, champion stats, and (paid tier)
detailed match map / player stats.

All public methods return pd.DataFrame and are cached via Streamlit.
"""

import os
import time
import logging
from typing import Optional

import requests
import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_URL = "https://api.balldontlie.io/lol/v1"
DEFAULT_PER_PAGE = 100  # max allowed by API


def _get_api_key() -> str:
    """Resolve BDL API key from Streamlit secrets or environment variable."""
    try:
        return st.secrets["BDL_API_KEY"]
    except Exception:
        key = os.environ.get("BDL_API_KEY", "")
        if not key:
            logger.warning("BDL_API_KEY not set — Ball Don't Lie API calls will fail.")
        return key


# ---------------------------------------------------------------------------
# Low-level HTTP helper
# ---------------------------------------------------------------------------
def _paginated_get(
    endpoint: str,
    params: Optional[dict] = None,
    max_pages: int = 20,
) -> list[dict]:
    """
    Fetch all pages from a BDL endpoint using cursor-based pagination.

    Returns the combined list of items from ``data`` across all pages.
    Handles 403 gracefully (paid-tier endpoint on free account).
    """
    api_key = _get_api_key()
    if not api_key:
        return []

    headers = {"Authorization": api_key}
    all_items: list[dict] = []
    params = dict(params or {})
    params.setdefault("per_page", DEFAULT_PER_PAGE)

    for _ in range(max_pages):
        try:
            resp = requests.get(
                f"{BASE_URL}/{endpoint}",
                headers=headers,
                params=params,
                timeout=15,
            )

            if resp.status_code == 429:
                # Rate-limited — back off and retry
                retry_after = int(resp.headers.get("Retry-After", 5))
                logger.info("BDL rate-limited, sleeping %ds", retry_after)
                time.sleep(retry_after)
                continue

            if resp.status_code == 403:
                logger.info("BDL 403 on %s — likely paid-tier endpoint.", endpoint)
                return all_items

            resp.raise_for_status()
            body = resp.json()

        except requests.RequestException as exc:
            logger.error("BDL API error on %s: %s", endpoint, exc)
            break

        data = body.get("data", [])
        all_items.extend(data)

        # Check for next page
        meta = body.get("meta", {})
        next_cursor = meta.get("next_cursor")
        if next_cursor is None:
            break
        params["cursor"] = next_cursor

    return all_items


# ---------------------------------------------------------------------------
# Flattening helpers
# ---------------------------------------------------------------------------
def _flatten_match(m: dict) -> dict:
    """Flatten a match record from the API into a flat dict for DataFrame."""
    tournament = m.get("tournament") or {}
    team1 = m.get("team1") or {}
    team2 = m.get("team2") or {}
    winner = m.get("winner") or {}
    return {
        "match_id": m.get("id"),
        "slug": m.get("slug"),
        "start_date": m.get("start_date"),
        "end_date": m.get("end_date"),
        "status": m.get("status"),
        "bo_type": m.get("bo_type"),
        "team1_id": team1.get("id"),
        "team1_name": team1.get("name"),
        "team2_id": team2.get("id"),
        "team2_name": team2.get("name"),
        "team1_score": m.get("team1_score"),
        "team2_score": m.get("team2_score"),
        "winner_id": winner.get("id"),
        "winner_name": winner.get("name"),
        "tournament_id": tournament.get("id"),
        "tournament_name": tournament.get("name"),
        "tournament_slug": tournament.get("slug"),
        "tournament_tier": tournament.get("tier"),
        "tournament_status": tournament.get("status"),
    }


def _flatten_team(t: dict) -> dict:
    """Flatten a team record."""
    region = t.get("region") or {}
    return {
        "team_id": t.get("id"),
        "name": t.get("name"),
        "slug": t.get("slug"),
        "country": t.get("country"),
        "region_id": region.get("id"),
        "region_name": region.get("name"),
    }


def _flatten_tournament(t: dict) -> dict:
    """Flatten a tournament record."""
    return {
        "tournament_id": t.get("id"),
        "name": t.get("name"),
        "slug": t.get("slug"),
        "start_date": t.get("start_date"),
        "end_date": t.get("end_date"),
        "prize": t.get("prize"),
        "tier": t.get("tier"),
        "status": t.get("status"),
    }


def _flatten_team_match_map_stats(s: dict) -> dict:
    """Flatten team match map stats."""
    team = s.get("team") or {}
    enemy = s.get("enemy_team") or {}
    return {
        "id": s.get("id"),
        "match_map_id": s.get("match_map_id"),
        "team_id": team.get("id"),
        "team_name": team.get("name"),
        "enemy_team_id": enemy.get("id"),
        "enemy_team_name": enemy.get("name"),
        "side": s.get("side"),
        "kills": s.get("kills"),
        "deaths": s.get("deaths"),
        "assists": s.get("assists"),
        "creep_score": s.get("creep_score"),
        "gold_earned": s.get("gold_earned"),
        "total_damage_dealt_to_champions": s.get("total_damage_dealt_to_champions"),
        "baron_kills": s.get("baron_kills"),
        "dragon_kills": s.get("dragon_kills"),
        "herald_kills": s.get("herald_kills"),
        "first_blood": s.get("first_blood"),
        "first_tower": s.get("first_tower"),
        "first_baron": s.get("first_baron"),
        "first_dragon": s.get("first_dragon"),
    }


def _flatten_champion_stats(c: dict) -> dict:
    """Flatten champion stats record."""
    champ = c.get("champion") or {}
    return {
        "champion_id": champ.get("id"),
        "champion_name": champ.get("name"),
        "games_count": c.get("games_count"),
        "picks_count": c.get("picks_count"),
        "picks_rate": c.get("picks_rate"),
        "wins_count": c.get("wins_count"),
        "loses_count": c.get("loses_count"),
        "win_rate": c.get("win_rate"),
        "ban_rate": c.get("ban_rate"),
        "avg_kills": c.get("avg_kills"),
        "avg_deaths": c.get("avg_deaths"),
        "avg_assists": c.get("avg_assists"),
        "kda": c.get("kda"),
        "kp": c.get("kp"),
        "avg_damage_dealt_to_champions": c.get("avg_damage_dealt_to_champions"),
        "avg_gold_earned": c.get("avg_gold_earned"),
        "avg_gold_per_min": c.get("avg_gold_per_min"),
        "avg_creep_score": c.get("avg_creep_score"),
    }


# ---------------------------------------------------------------------------
# Public API methods (cached)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner="Fetching BDL teams…")
def get_teams() -> pd.DataFrame:
    """Get all professional LoL teams."""
    items = _paginated_get("teams")
    if not items:
        return pd.DataFrame()
    return pd.DataFrame([_flatten_team(t) for t in items])


@st.cache_data(ttl=1800, show_spinner="Fetching BDL tournaments…")
def get_tournaments(status: Optional[str] = None) -> pd.DataFrame:
    """
    Get all tournaments, optionally filtered by status.

    Parameters
    ----------
    status : str, optional
        One of ``"upcoming"``, ``"running"``, ``"finished"``.
    """
    items = _paginated_get("tournaments")
    if not items:
        return pd.DataFrame()
    df = pd.DataFrame([_flatten_tournament(t) for t in items])
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce", utc=True)
    df["end_date"] = pd.to_datetime(df["end_date"], errors="coerce", utc=True)
    if status:
        df = df[df["status"] == status]
    return df.reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner="Fetching BDL matches…")
def get_matches(
    tournament_id: Optional[int] = None,
    team_id: Optional[int] = None,
    status: Optional[str] = None,
) -> pd.DataFrame:
    """
    Get all matches, optionally filtered.

    Parameters
    ----------
    tournament_id : int, optional
        Filter to a specific tournament.
    team_id : int, optional
        Filter to matches involving a team.
    status : str, optional
        ``"upcoming"``, ``"running"``, ``"finished"``.
    """
    params: dict = {}
    if tournament_id:
        params["tournament_id"] = tournament_id
    if team_id:
        params["team_id"] = team_id
    items = _paginated_get("matches", params=params)
    if not items:
        return pd.DataFrame()
    df = pd.DataFrame([_flatten_match(m) for m in items])
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce", utc=True)
    df["end_date"] = pd.to_datetime(df["end_date"], errors="coerce", utc=True)
    if status:
        df = df[df["status"] == status]
    df.sort_values("start_date", inplace=True)
    return df.reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner="Fetching BDL tournament teams…")
def get_tournament_teams(tournament_id: int) -> pd.DataFrame:
    """Get all teams in a specific tournament."""
    items = _paginated_get("tournament_teams", params={"tournament_id": tournament_id})
    if not items:
        return pd.DataFrame()
    rows = []
    for item in items:
        team = item.get("team") or {}
        rows.append({
            "tournament_id": item.get("tournament_id"),
            "team_id": team.get("id"),
            "team_name": team.get("name"),
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=1800, show_spinner="Fetching BDL roster…")
def get_tournament_roster(tournament_id: int, team_id: int) -> pd.DataFrame:
    """Get a team's roster for a specific tournament."""
    items = _paginated_get(
        "tournament_roster",
        params={"tournament_id": tournament_id, "team_id": team_id},
    )
    if not items:
        return pd.DataFrame()
    rows = []
    for item in items:
        player = item.get("player") or {}
        rows.append({
            "tournament_id": item.get("tournament_id"),
            "team_id": item.get("team_id"),
            "player_id": player.get("id"),
            "player_nickname": player.get("nickname"),
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600, show_spinner="Fetching BDL champion stats…")
def get_champion_stats() -> pd.DataFrame:
    """Get champion statistics across all professional games."""
    items = _paginated_get("champion_stats")
    if not items:
        return pd.DataFrame()
    return pd.DataFrame([_flatten_champion_stats(c) for c in items])


# --- Paid-tier endpoints (graceful degradation) ---

@st.cache_data(ttl=1800, show_spinner="Fetching BDL match maps…")
def get_match_maps(match_id: int) -> pd.DataFrame:
    """Get individual games (maps) within a match. Paid tier only."""
    items = _paginated_get("match_maps", params={"match_id": match_id})
    if not items:
        return pd.DataFrame()
    rows = []
    for m in items:
        winner = m.get("winner") or {}
        loser = m.get("loser") or {}
        rows.append({
            "match_map_id": m.get("id"),
            "match_id": m.get("match_id"),
            "game_number": m.get("game_number"),
            "winner_id": winner.get("id"),
            "winner_name": winner.get("name"),
            "loser_id": loser.get("id"),
            "loser_name": loser.get("name"),
            "duration": m.get("duration"),
            "status": m.get("status"),
            "begin_at": m.get("begin_at"),
            "end_at": m.get("end_at"),
        })
    df = pd.DataFrame(rows)
    df["begin_at"] = pd.to_datetime(df["begin_at"], errors="coerce", utc=True)
    df["end_at"] = pd.to_datetime(df["end_at"], errors="coerce", utc=True)
    return df


@st.cache_data(ttl=1800, show_spinner="Fetching BDL team match stats…")
def get_team_match_map_stats(match_map_id: int) -> pd.DataFrame:
    """Get team-level stats for a game. Paid tier only."""
    items = _paginated_get(
        "team_match_map_stats", params={"match_map_id": match_map_id}
    )
    if not items:
        return pd.DataFrame()
    return pd.DataFrame([_flatten_team_match_map_stats(s) for s in items])


@st.cache_data(ttl=1800, show_spinner="Fetching BDL player stats…")
def get_player_match_map_stats(match_map_id: int) -> pd.DataFrame:
    """Get player-level stats for a game. Paid tier only."""
    items = _paginated_get(
        "player_match_map_stats", params={"match_map_id": match_map_id}
    )
    if not items:
        return pd.DataFrame()
    # Flatten — this is a rich nested structure
    rows = []
    for s in items:
        player = s.get("player") or {}
        team = s.get("team") or {}
        champ = s.get("champion") or {}
        rows.append({
            "id": s.get("id"),
            "match_map_id": s.get("match_map_id"),
            "player_id": player.get("id"),
            "player_nickname": player.get("nickname"),
            "team_id": team.get("id"),
            "team_name": team.get("name"),
            "champion_id": champ.get("id"),
            "champion_name": champ.get("name"),
            "role": s.get("role"),
            "level": s.get("level"),
            "kills": s.get("kills"),
            "deaths": s.get("deaths"),
            "assists": s.get("assists"),
            "kill_participation": s.get("kill_participation"),
            "creep_score": s.get("creep_score"),
            "gold_earned": s.get("gold_earned"),
            "gold_per_min": s.get("gold_per_min"),
            "total_damage_dealt_to_champions": s.get("total_damage_dealt_to_champions"),
            "wards_placed": s.get("wards_placed"),
            "kills_wards": s.get("kills_wards"),
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600, show_spinner="Fetching BDL player overall stats…")
def get_player_overall_stats(player_id: Optional[int] = None) -> pd.DataFrame:
    """Get career stats for players. Paid tier only."""
    params: dict = {}
    if player_id:
        params["player_id"] = player_id
    items = _paginated_get("player_overall_stats", params=params)
    if not items:
        return pd.DataFrame()
    rows = []
    for s in items:
        player = s.get("player") or {}
        rows.append({
            "id": s.get("id"),
            "player_id": player.get("id"),
            "player_nickname": player.get("nickname"),
            "maps_played": s.get("maps_played"),
            "total_kills": s.get("total_kills"),
            "avg_kills": s.get("avg_kills"),
            "total_deaths": s.get("total_deaths"),
            "avg_deaths": s.get("avg_deaths"),
            "total_assists": s.get("total_assists"),
            "avg_assists": s.get("avg_assists"),
            "kp": s.get("kp"),
            "total_damage": s.get("total_damage"),
            "avg_damage": s.get("avg_damage"),
            "avg_gold_per_min": s.get("avg_gold_per_min"),
            "avg_creep_score": s.get("avg_creep_score"),
        })
    return pd.DataFrame(rows)
