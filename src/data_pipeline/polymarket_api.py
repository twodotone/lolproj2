"""
polymarket_api.py — Fetches live odds from Polymarket for League of Legends matches.

Since Polymarket limits search by slug and uses team ticker abbreviations (like FOX1 for FearX),
we query their broader 'League of Legends' tag (ID: 65) and parse the active event titles to map
to our official Oracle's Elixir team names.
"""

import requests
import re
import json
import streamlit as st
from typing import Dict, List, Optional

POLYMARKET_GAMMA_API = "https://gamma-api.polymarket.com/events"
LOL_TAG_ID = "65" 

@st.cache_data(ttl=300, show_spinner=False)
def fetch_live_lol_markets() -> List[Dict]:
    """
    Fetch all active League of Legends markets from Polymarket.
    Returns a list of dictionaries containing match details and current odds.
    """
    params = {
        "tag_id": LOL_TAG_ID,
        "limit": 1000,
        "active": "true",
        "closed": "false"
    }
    
    try:
        response = requests.get(POLYMARKET_GAMMA_API, params=params, timeout=10)
        response.raise_for_status()
        events = response.json()
    except Exception as e:
        print(f"Error fetching Polymarket odds: {e}")
        return []
        
    markets_data = []
    
    for event in events:
        title = event.get("title", "")
        # Polymarket LoL titles usually look like: "LoL: BNK FEARX vs Dplus KIA (BO5) - LCK Cup Playoffs"
        if "LoL:" not in title and "League of Legends:" not in title and "vs" not in title.lower():
            continue
            
        # Attempt to parse Team A and Team B from the title
        # For "LoL: Team A vs Team B (BO5)..."
        match = re.search(r"vs\s+(.*?)(?:\s+\(BO|\s+-|$)", title, flags=re.IGNORECASE)
        team_b_raw = match.group(1).strip() if match else ""
        
        match_a = re.search(r"(?:LoL:\s+|League of Legends:\s+)?(.*?)\s+vs", title, flags=re.IGNORECASE)
        team_a_raw = match_a.group(1).strip() if match_a else ""
        
        # Clean up tags like "LoL: " if regex missed
        team_a_raw = team_a_raw.replace("LoL:", "").replace("League of Legends:", "").strip()
        
        if not team_a_raw or not team_b_raw:
            continue
            
        # Get odds from the primary market (Match Winner)
        event_markets = event.get("markets", [])
        if not event_markets:
            continue
            
        # Usually the first market is the overall winner
        primary_market = event_markets[0]
        outcomes = json.loads(primary_market.get("outcomes", "[]")) if isinstance(primary_market.get("outcomes"), str) else primary_market.get("outcomes", [])
        
        raw_prices = primary_market.get("outcomePrices", [])
        prices = json.loads(raw_prices) if isinstance(raw_prices, str) else raw_prices
        
        if len(outcomes) >= 2 and len(prices) >= 2:
            markets_data.append({
                "polymarket_id": event.get("id"),
                "slug": event.get("slug"),
                "title": title,
                "team_a_raw": team_a_raw,
                "team_b_raw": team_b_raw,
                "team_a_probability": float(prices[0]),
                "team_b_probability": float(prices[1]),
                "volume": event.get("volume", 0),
                "url": f"https://polymarket.com/event/{event.get('slug')}"
            })
            
    return markets_data


def get_polymarket_odds_for_matchup(team_a: str, team_b: str) -> Optional[Dict]:
    """
    Given two team names (Oracle's Elixir format), attempt to find them in the active Polymarket odds.
    Uses fuzzy matching / keyword matching since naming conventions differ.
    """
    live_markets = fetch_live_lol_markets()
    if not live_markets:
        return None
        
    a_lower = team_a.lower()
    b_lower = team_b.lower()
    
    for market in live_markets:
        ma_lower = market["team_a_raw"].lower()
        mb_lower = market["team_b_raw"].lower()
        
        # Determine if there's a soft string overlap (e.g. "FearX" in "BNK FEARX")
        a_in_ma = any(part in ma_lower for part in a_lower.split() if len(part) > 3) or a_lower in ma_lower or ma_lower in a_lower
        a_in_mb = any(part in mb_lower for part in a_lower.split() if len(part) > 3) or a_lower in mb_lower or mb_lower in a_lower
        
        b_in_ma = any(part in ma_lower for part in b_lower.split() if len(part) > 3) or b_lower in ma_lower or ma_lower in b_lower
        b_in_mb = any(part in mb_lower for part in b_lower.split() if len(part) > 3) or b_lower in mb_lower or mb_lower in b_lower
        
        # Direct Match
        if (a_in_ma and b_in_mb):
            return {
                "url": market["url"],
                "team_a_prob": market["team_a_probability"],
                "team_b_prob": market["team_b_probability"],
                "volume": market["volume"]
            }
            
        # Inverse Match
        elif (a_in_mb and b_in_ma):
            return {
                "url": market["url"],
                "team_a_prob": market["team_b_probability"], 
                "team_b_prob": market["team_a_probability"],
                "volume": market["volume"]
            }
            
    return None
