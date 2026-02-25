"""
schedule_fetcher.py — Fetch upcoming LoL esports schedules from the LoL Esports API.

Uses the public lolesports API (free, no auth key required beyond the static token).
Fetches future/upcoming matches for any league and caches results for 30 minutes.
"""

import urllib.request
import json
from datetime import datetime, timezone
from typing import Optional

import streamlit as st
import pandas as pd

# ---------------------------------------------------------------------------
# API Config
# ---------------------------------------------------------------------------
API_KEY = "0TvQnueqKa5mxJntVWt0w4LpLfEkrV1Ta8rQBb9Z"
BASE_URL = "https://esports-api.lolesports.com/persisted/gw"
HEADERS = {"x-api-key": API_KEY}

# League ID mapping (official lolesports API IDs)
LEAGUE_IDS = {
    "LCS":   "98767991299243165",
    "LEC":   "98767991302996019",
    "LCK":   "98767991310872058",
    "LPL":   "98767991314006698",
    "CBLOL": "98767991332355509",
    "LJL":   "98767991349978712",
    "TCL":   "98767991343597634",
    "LFL":   "105266103462388553",
    "LCP":   "113476371197627891",
    "NLC":   "105266098308571975",
    "LIT":   "105266094998946936",
    "ROL":   "107407335299756365",
    "EBL":   "105266111679554379",
    "HLL":   "105266108767593290",
    "AL":    "109545772895506419",
    "LCKC":  "98767991335774713",
    "HW":    "105266106309666619",  # Hitpoint Masters
    "CCWS":  "113673877956508505",  # Rift Legends (closest match)
}


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
def _api_get(endpoint: str, params: str = "") -> Optional[dict]:
    """Make a GET request to the LoL Esports API."""
    url = f"{BASE_URL}/{endpoint}?hl=en-US{params}"
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        resp = urllib.request.urlopen(req, timeout=10)
        return json.loads(resp.read())
    except Exception as e:
        st.warning(f"Failed to fetch schedule data: {e}")
        return None


# ---------------------------------------------------------------------------
# Schedule fetching
# ---------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner="Fetching upcoming matches…")
def fetch_league_schedule(league: str) -> pd.DataFrame:
    """
    Fetch the full schedule (completed + upcoming) for a league from the API.
    Returns a DataFrame with columns:
        date, block, team_a, team_b, state, match_id, league
    """
    league_id = LEAGUE_IDS.get(league)
    if not league_id:
        return pd.DataFrame()

    all_events = []
    page_token = None

    # Fetch all pages (API paginates)
    for _ in range(5):  # max 5 pages to avoid infinite loops
        params = f"&leagueId={league_id}"
        if page_token:
            params += f"&pageToken={page_token}"

        data = _api_get("getSchedule", params)
        if not data:
            break

        schedule = data.get("data", {}).get("schedule", {})
        events = schedule.get("events", [])
        pages = schedule.get("pages", {})

        for event in events:
            if event.get("type") != "match":
                continue

            match = event.get("match", {})
            teams = match.get("teams", [])
            team_a = teams[0].get("name", "TBD") if len(teams) > 0 else "TBD"
            team_b = teams[1].get("name", "TBD") if len(teams) > 1 else "TBD"
            team_a_code = teams[0].get("code", "") if len(teams) > 0 else ""
            team_b_code = teams[1].get("code", "") if len(teams) > 1 else ""

            # Win info for completed matches
            team_a_wins = 0
            team_b_wins = 0
            if teams and len(teams) >= 2:
                r0 = teams[0].get("result")
                r1 = teams[1].get("result")
                if r0:
                    team_a_wins = r0.get("gameWins", 0)
                if r1:
                    team_b_wins = r1.get("gameWins", 0)

            all_events.append({
                "date": event.get("startTime", ""),
                "block": event.get("blockName", ""),
                "team_a": team_a,
                "team_b": team_b,
                "team_a_code": team_a_code,
                "team_b_code": team_b_code,
                "team_a_wins": team_a_wins,
                "team_b_wins": team_b_wins,
                "state": event.get("state", ""),
                "match_id": match.get("id", ""),
                "league": league,
                "strategy_type": match.get("strategy", {}).get("type", ""),
                "strategy_count": match.get("strategy", {}).get("count", 1),
            })

        # Check for next page
        newer = pages.get("newer")
        if newer and newer != page_token:
            page_token = newer
        else:
            break

    if not all_events:
        return pd.DataFrame()

    df = pd.DataFrame(all_events)
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def get_upcoming_matches(league: str) -> pd.DataFrame:
    """Get only upcoming (unstarted/inProgress) matches for a league."""
    sched = fetch_league_schedule(league)
    if sched.empty:
        return sched
    return sched[sched["state"].isin(["unstarted", "inProgress"])].copy()


def get_completed_matches(league: str) -> pd.DataFrame:
    """Get only completed matches from the API schedule."""
    sched = fetch_league_schedule(league)
    if sched.empty:
        return sched
    return sched[sched["state"] == "completed"].copy()


def get_available_leagues() -> list[str]:
    """Return leagues that have API schedule support."""
    return sorted(LEAGUE_IDS.keys())


# ---------------------------------------------------------------------------
# Team name normalization
# ---------------------------------------------------------------------------
# Comprehensive mapping: LoL Esports API names → Oracle's Elixir names.
# The API often uses abbreviated, branded, or reformatted team names that
# don't match the OE dataset. This map bridges the gap.
TEAM_NAME_MAP = {
    # --- LCK ---
    "T1": "T1",
    "Gen.G": "Gen.G",
    "GenG": "Gen.G",
    "Gen.G Esports": "Gen.G",
    "Hanwha Life Esports": "Hanwha Life Esports",
    "HLE": "Hanwha Life Esports",
    "Dplus KIA": "Dplus Kia",
    "Dplus Kia": "Dplus Kia",
    "DK": "Dplus Kia",
    "KT Rolster": "KT Rolster",
    "kt Rolster": "KT Rolster",
    "KT": "KT Rolster",
    "FEARX": "BNK FEARX",
    "FearX": "BNK FEARX",
    "BNK FearX": "BNK FEARX",
    "BNK FEARX": "BNK FEARX",
    "Kwangdong Freecs": "DN SOOPers",    # rebranded 2025→DN SOOPers
    "KDF": "DN SOOPers",
    "DN SOOPers": "DN SOOPers",
    "OKSavingsBank BRION": "HANJIN BRION",
    "BRION": "HANJIN BRION",
    "BRO": "HANJIN BRION",
    "HANJIN BRION": "HANJIN BRION",
    "DRX": "DRX",
    "Nongshim RedForce": "Nongshim RedForce",
    "NS RedForce": "Nongshim RedForce",
    # --- LCK CL (Challengers) ---
    "T1 Esports Academy": "T1 Esports Academy",
    "kt Challengers": "KT Rolster Challengers",
    "KT Rolster Challengers": "KT Rolster Challengers",
    "Gen.G Global Academy": "Gen.G Global Academy",
    "GenG Academy": "Gen.G Global Academy",
    "Hanwha Life Esports Challengers": "Hanwha Life Esports Challengers",
    "HLE Challengers": "Hanwha Life Esports Challengers",
    "Dplus Kia Challengers": "Dplus Kia Challengers",
    "DRX Challengers": "DRX Challengers",
    "HANJIN BRION Challengers": "HANJIN BRION Challengers",
    "BNK FEARX Youth": "BNK FEARX Youth",
    "FearX Youth": "BNK FEARX Youth",
    "DN SOOPers Challengers": "DN SOOPers Challengers",
    "Nongshim Esports Academy": "Nongshim Esports Academy",
    # --- LPL ---
    "Bilibili Gaming": "Bilibili Gaming",
    "BLG": "Bilibili Gaming",
    "Top Esports": "Top Esports",
    "TES": "Top Esports",
    "JD Gaming": "JD Gaming",
    "JDG Intel": "JD Gaming",
    "JDG": "JD Gaming",
    "EDward Gaming": "EDward Gaming",
    "EDG": "EDward Gaming",
    "Weibo Gaming": "Weibo Gaming",
    "WBG": "Weibo Gaming",
    "LNG Esports": "LNG Esports",
    "LNG": "LNG Esports",
    "FunPlus Phoenix": "FunPlus Phoenix",
    "Funplus Phoenix": "FunPlus Phoenix",
    "FPX": "FunPlus Phoenix",
    "Royal Never Give Up": "Royal Never Give Up",
    "RNG": "Royal Never Give Up",
    "Invictus Gaming": "Invictus Gaming",
    "IG": "Invictus Gaming",
    "Oh My God": "Oh My God",
    "OMG": "Oh My God",
    "ThunderTalk Gaming": "ThunderTalk Gaming",
    "TT": "ThunderTalk Gaming",
    "TT Gaming": "ThunderTalk Gaming",
    "Ultra Prime": "Ultra Prime",
    "UP": "Ultra Prime",
    "Rare Atom": "Rare Atom",
    "RA": "Rare Atom",
    "Anyone's Legend": "Anyone's Legend",
    "AL": "Anyone's Legend",
    "Team WE": "Team WE",
    "WE": "Team WE",
    "LGD Gaming": "LGD Gaming",
    "LGD": "LGD Gaming",
    # --- LEC ---
    "G2 Esports": "G2 Esports",
    "G2": "G2 Esports",
    "Fnatic": "Fnatic",
    "FNC": "Fnatic",
    "MAD Lions KOI": "Movistar KOI",
    "MAD Lions": "Movistar KOI",
    "Movistar KOI": "Movistar KOI",
    "Team Vitality": "Team Vitality",
    "VIT": "Team Vitality",
    "Rogue": "Rogue",
    "RGE": "Rogue",
    "SK Gaming": "SK Gaming",
    "SK": "SK Gaming",
    "Team BDS": "Team BDS",
    "BDS": "Team BDS",
    "Team Heretics": "Team Heretics",
    "TH": "Team Heretics",
    "Karmine Corp": "Karmine Corp",
    "KC": "Karmine Corp",
    "GIANTX": "GiantX",
    "GiantX": "GiantX",
    "GX": "GiantX",
    # --- LCS / Americas ---
    "Cloud9": "Cloud9",
    "Cloud9 Kia": "Cloud9",
    "C9": "Cloud9",
    "Team Liquid": "Team Liquid",
    "TL": "Team Liquid",
    "100 Thieves": "100 Thieves",
    "100T": "100 Thieves",
    "FlyQuest": "FlyQuest",
    "FLY": "FlyQuest",
    "NRG": "NRG",
    "Dignitas": "Dignitas",
    "DIG": "Dignitas",
    "Shopify Rebellion": "Shopify Rebellion",
    "SR": "Shopify Rebellion",
    "Lyon Gaming": "LYON",
    "LYON": "LYON",
    "Leviatán": "Leviatan",
    "Leviatan": "Leviatan",
    "LOUD": "LOUD",
    "paiN Gaming": "paiN Gaming",
    "FURIA": "FURIA",
    "RED Canids": "RED Canids",
    "Isurus": "Isurus",
    "Sentinels": "Sentinels",
    "Disguised": "Disguised",
    # --- Other ---
    "Ninjas in Pyjamas": "Ninjas in Pyjamas",
    "NIP": "Ninjas in Pyjamas",
    "GAM Esports": "GAM Esports",
    "PSG Talon": "PSG Talon",
}

# Build a case-insensitive lookup for faster matching
_TEAM_MAP_LOWER = {k.lower(): v for k, v in TEAM_NAME_MAP.items()}

# Cache for dynamic matching results (API name → OE name)
_dynamic_match_cache: dict[str, str] = {}


def normalize_team_name(api_name: str, oe_teams: list[str] | None = None) -> str:
    """Normalize API team names to match Oracle's Elixir names.

    Uses a multi-level matching strategy:
      1. Explicit map lookup (exact)
      2. Case-insensitive map lookup
      3. Dynamic fuzzy match against known OE team names:
         a. Case-insensitive exact match
         b. Substring containment (API name in OE name or vice versa)
         c. Word overlap scoring
      4. Falls back to the original API name if nothing matches
    """
    # Level 1: Exact map lookup
    if api_name in TEAM_NAME_MAP:
        return TEAM_NAME_MAP[api_name]

    # Level 2: Case-insensitive map lookup
    lower = api_name.lower().strip()
    if lower in _TEAM_MAP_LOWER:
        return _TEAM_MAP_LOWER[lower]

    # Level 3: Check dynamic cache
    if api_name in _dynamic_match_cache:
        return _dynamic_match_cache[api_name]

    # Level 4: Fuzzy match against OE team names (if provided)
    if oe_teams:
        match = _fuzzy_match(api_name, oe_teams)
        if match:
            _dynamic_match_cache[api_name] = match
            return match

    return api_name


def _fuzzy_match(api_name: str, oe_teams: list[str]) -> str | None:
    """Try to fuzzy-match an API team name to an Oracle's Elixir team name.

    Returns the best match or None.
    """
    api_lower = api_name.lower().strip()
    api_words = set(api_lower.replace("-", " ").split())

    # Remove common noise words that don't help matching
    noise = {"esports", "gaming", "team", "esport", "e-sports"}
    api_words_clean = api_words - noise

    best_match = None
    best_score = 0.0

    for oe_name in oe_teams:
        oe_lower = oe_name.lower().strip()

        # 4a: Case-insensitive exact match
        if api_lower == oe_lower:
            return oe_name

        # 4b: Substring containment (both directions)
        # "FEARX" in "BNK FEARX" or "BNK FEARX" in "FEARX Youth"
        if len(api_lower) >= 3 and api_lower in oe_lower:
            # Prefer longer substring matches
            score = len(api_lower) / len(oe_lower)
            if score > best_score:
                best_score = score
                best_match = oe_name
                if score > 0.8:  # very good match, stop early
                    return oe_name
            continue

        if len(oe_lower) >= 3 and oe_lower in api_lower:
            score = len(oe_lower) / len(api_lower)
            if score > best_score:
                best_score = score
                best_match = oe_name
            continue

        # 4c: Word overlap scoring (Jaccard-like)
        oe_words = set(oe_lower.replace("-", " ").split())
        oe_words_clean = oe_words - noise
        if not api_words_clean or not oe_words_clean:
            continue

        overlap = api_words_clean & oe_words_clean
        if overlap:
            # Score = overlap / union, weighted by overlap size
            union = api_words_clean | oe_words_clean
            score = len(overlap) / len(union)
            # Bonus for matching the "core" word (longest word in name)
            longest_api = max(api_words_clean, key=len) if api_words_clean else ""
            if longest_api in oe_words_clean:
                score += 0.3
            if score > best_score:
                best_score = score
                best_match = oe_name

    # Only return if confidence is reasonable (>40% overlap)
    if best_score >= 0.4:
        return best_match
    return None
