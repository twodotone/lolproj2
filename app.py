import streamlit as st
import pandas as pd
import datetime
import plotly.graph_objects as go

from src.data_pipeline.data_loader import get_data, get_all_teams, load_processed_elo, load_processed_features
from src.features.elo import compute_all_elo
from src.features.stats import build_rolling_features
from src.inference.matchup_analysis import generate_scouting_report, generate_trading_advice
from src.data_pipeline.schedule_fetcher import get_available_leagues, get_upcoming_matches, normalize_team_name
from src.data_pipeline.polymarket_api import get_polymarket_odds_for_matchup

st.set_page_config(page_title="LOL3 Engine", layout="wide", page_icon="⚔️")

st.title("⚔️ LOL3 Engine Dashboard")
st.markdown("Rigorous ML-based predictions for LoL Esports. Powered by Logistic Regression.")

@st.cache_data(ttl=3600)  # Extended TTL since data is pre-computed offline
def init_data():
    df = get_data()
    team_df = df[df["position"] == "team"].copy()
    
    elo_dict = load_processed_elo()
    features_df = load_processed_features()
    
    # Fallback to live computation if offline pipeline hasn't run yet
    if not elo_dict or features_df.empty:
        st.warning("Offline data not found. Computing live (this will take a while). Run `python -m src.data_pipeline.offline_pipeline` for faster loads.")
        elo_dict, elo_history = compute_all_elo(df, by_league=True)
        features_df = build_rolling_features(team_df, elo_df=elo_history, window=10)
        
    return df, team_df, elo_dict, features_df

with st.spinner("Initializing LOL3 Data Pipeline..."):
    df, team_df, elo_dict, features_df = init_data()

tabs = ["📅 Upcoming Calendar", "🔮 Custom Matchup", "🏆 Power Rankings", "🎮 Live Draft Simulator"]
active_tab = st.radio("Navigation", tabs, horizontal=True, label_visibility="collapsed")

if active_tab == tabs[0]:
    league = st.selectbox("Select League", get_available_leagues(), index=get_available_leagues().index("LCK"))
    
    if st.button("Refresh Matches"):
        st.cache_data.clear()
    
    st.header(f"Upcoming {league} Matches")
    schedule = get_upcoming_matches(league)
    all_teams = get_all_teams()
    
    if schedule.empty:
        st.info("No upcoming matches found.")
    else:
        for idx, row in schedule.iterrows():
            team_a_api = row["team_a"]
            team_b_api = row["team_b"]
            
            # The API doesn't perfectly match OE, but for the calendar we try
            team_a = normalize_team_name(team_a_api, oe_teams=all_teams)
            team_b = normalize_team_name(team_b_api, oe_teams=all_teams)
            
            report = generate_scouting_report(team_a, team_b, team_df, elo_dict, features_df, league=league)
            
            prob_a = report["win_prob_a"]
            prob_b = report["win_prob_b"]
            fav = report.get("favorite", team_a)
            exp_wr = report.get("expected_wr", max(prob_a, prob_b))
            edge_color = report.get("edge_color", "gray")
            
            pm_data = get_polymarket_odds_for_matchup(team_a, team_b)
            
            with st.container():
                col1, col2, col3 = st.columns([2, 5, 4])
                
                with col1:
                    st.markdown(f"**{row['date'].strftime('%b %d, %H:%M')}**")
                    
                with col2:
                    # Progress bar for probabilities
                    st.markdown(f"<h3 style='text-align: center;'>{team_a} ({prob_a:.1%}) vs {team_b} ({prob_b:.1%})</h3>", unsafe_allow_html=True)
                    st.progress(prob_a)
                    st.markdown(f"**Verdict:** {report['verdict']}")
                    for insight in report["insights"]:
                        st.markdown(f"- {insight}")
                        
                with col3:
                    st.metric(f"{team_a} ELO", f"{report['team_a_elo']:.0f}")
                    st.metric(f"{team_b} ELO", f"{report['team_b_elo']:.0f}")
                    
                    # Edge Indicator
                    color_map = {
                        "green": "🟢 **Good Edge**",
                        "gold": "🟡 **Neutral / Variable**",
                        "red": "🔴 **Trap (Favorite Overvalued)**",
                        "gray": "⚪ **Unknown Calibration**"
                    }
                    st.markdown(f"**Expected Real-World WR:** {exp_wr:.1%} ({fav})")
                    st.markdown(f"**Calibration Profile:** {color_map.get(edge_color, edge_color)}")
                    
                    if pm_data:
                        st.markdown("---")
                        st.markdown("### 📈 Live Polymarket Odds")
                        st.markdown(f"**{team_a}:** {pm_data['team_a_prob']:.1%} | **{team_b}:** {pm_data['team_b_prob']:.1%}")
                        st.markdown(f"[Trade on Polymarket (${pm_data['volume']:,.0f} Vol)]({pm_data['url']})")
                        
                        exp_a = exp_wr if fav == team_a else 1.0 - exp_wr
                        exp_b = exp_wr if fav == team_b else 1.0 - exp_wr
                        advice = generate_trading_advice(exp_a, exp_b, pm_data['team_a_prob'], pm_data['team_b_prob'])
                        for a in advice:
                            if "🟢" in a:
                                st.success(a)
                            elif "🔴" in a:
                                st.error(a)
                            elif "💡" in a:
                                st.info(a)
                            else:
                                st.warning(a)
                                
                st.divider()

elif active_tab == tabs[1]:
    st.header("🔮 Custom Matchup Analysis")
    st.markdown("Select any two teams from the historical dataset to generate a hypothetical matchup and see the ML projection.")
    
    all_teams = get_all_teams()
    
    colA, colB, colC = st.columns([3, 3, 2])
    with colA:
        custom_team_a = st.selectbox("Select Team A", all_teams, index=all_teams.index("T1") if "T1" in all_teams else 0)
        pm_price_a = st.number_input("Team A Market Price ($)", min_value=0.01, max_value=0.99, value=0.50, step=0.01)
    with colB:
        custom_team_b = st.selectbox("Select Team B", all_teams, index=all_teams.index("Gen.G") if "Gen.G" in all_teams else 1)
        pm_price_b = st.number_input("Team B Market Price ($)", min_value=0.01, max_value=0.99, value=0.50, step=0.01)
    with colC:
        custom_format = st.selectbox("Match Format", ["Bo1", "Bo3", "Bo5"], index=0)
        
    if st.button("Generate Projection"):
        if custom_team_a == custom_team_b:
            st.error("Please select two different teams.")
        else:
            report_custom = generate_scouting_report(custom_team_a, custom_team_b, team_df, elo_dict, features_df, match_format=custom_format)
            prob_a_map = report_custom["win_prob_a"]
            prob_b_map = report_custom["win_prob_b"]
            prob_a_series = report_custom["series_win_prob_a"]
            prob_b_series = report_custom["series_win_prob_b"]
            fav = report_custom.get("favorite", custom_team_a)
            exp_wr = report_custom.get("expected_wr", max(prob_a_series, prob_b_series))
            edge_color = report_custom.get("edge_color", "gray")
            
            st.markdown("---")
            if custom_format == "Bo1":
                st.markdown(f"<h2 style='text-align: center;'>{custom_team_a} ({prob_a_map:.1%}) vs {custom_team_b} ({prob_b_map:.1%})</h2>", unsafe_allow_html=True)
                st.progress(prob_a_map)
            else:
                st.markdown(f"<h2 style='text-align: center;'>{custom_format} Series Victory</h2>", unsafe_allow_html=True)
                st.markdown(f"<h3 style='text-align: center;'>{custom_team_a} ({prob_a_series:.1%}) vs {custom_team_b} ({prob_b_series:.1%})</h3>", unsafe_allow_html=True)
                st.progress(prob_a_series)
            
            color_map = {
                "green": "🟢 **Good Edge**",
                "gold": "🟡 **Neutral / Variable**",
                "red": "🔴 **Trap (Favorite Overvalued)**",
                "gray": "⚪ **Unknown Calibration**"
            }
            
            st.markdown(f"### Verdict\n**{report_custom['verdict']}**")
            st.markdown(f"**Expected Real-World WR:** {exp_wr:.1%} ({fav})")
            st.markdown(f"**Calibration Profile:** {color_map.get(edge_color, edge_color)}")
            
            # Trading Advice
            st.divider()
            st.markdown("### 📈 Polymarket Edge Analysis")
            exp_a = report_custom["expected_wr"] if fav == custom_team_a else 1.0 - report_custom["expected_wr"]
            exp_b = report_custom["expected_wr"] if fav == custom_team_b else 1.0 - report_custom["expected_wr"]
            
            trading_advice = generate_trading_advice(exp_a, exp_b, pm_price_a, pm_price_b)
            for advice in trading_advice:
                st.info(advice)
            
            st.markdown("### Model Insights")
            for insight in report_custom["insights"]:
                st.markdown(f"- {insight}")
                
            st.markdown("---")
            c1, c2 = st.columns(2)
            with c1:
                st.metric(f"{custom_team_a} Global ELO", f"{report_custom['team_a_elo']:.0f}")
            with c2:
                st.metric(f"{custom_team_b} Global ELO", f"{report_custom['team_b_elo']:.0f}")

elif active_tab == tabs[2]:
    st.header("🏆 League Power Rankings")
    st.markdown("Current ELO standings for each league based on the ML formulation.")
    
    # Get all leagues from the dataset
    all_leagues = sorted(team_df["league"].dropna().unique().tolist())
    rank_league = st.selectbox("Select League to Rank", all_leagues, index=all_leagues.index("LCK") if "LCK" in all_leagues else 0)
    
    # Filter teams to the selected league
    league_teams = team_df[team_df["league"] == rank_league]["teamname"].dropna().unique()
    
    # Helper to calculate Team's Player-Level ELO
    def get_team_elo(team_name: str) -> float:
        pg = get_data()
        pg = pg[pg["position"] != "team"]
        team_players = pg[pg["teamname"] == team_name]
        if team_players.empty:
            return 1500.0
            
        recent_games = team_players["gameid"].unique()[-10:]
        recent = team_players[team_players["gameid"].isin(recent_games)]
        
        # Take the top 5 players by games played in the last 10 games
        active_roster = recent["playername"].value_counts().head(5).index.tolist()
        
        pre_elos = [elo_dict.get(p, 1500.0) for p in active_roster]
        return sum(pre_elos) / 5.0 if pre_elos else 1500.0
    
    # Build standings
    standings_data = []
    for t in league_teams:
        team_avg_elo = get_team_elo(t)
        # Get latest stats for context
        t_rows = features_df[features_df["teamname"] == t]
        recent_wr = t_rows.iloc[-1]["rolling_winrate"] if not t_rows.empty else 0.0
        
        standings_data.append({
            "Team": t,
            "Global ELO": round(team_avg_elo, 1),
            "Recent Win Rate": f"{recent_wr:.1%}"
        })
            
    if standings_data:
        standings_df = pd.DataFrame(standings_data).sort_values(by="Global ELO", ascending=False).reset_index(drop=True)
        standings_df.index += 1  # 1-indexed ranks
        
        # Display as a dataframe with some styling
        st.dataframe(
            standings_df,
            use_container_width=True,
            column_config={
                "Global ELO": st.column_config.NumberColumn(
                    "Global ELO",
                    help="The team's current True Skill rating.",
                    format="%.1f"
                )
            }
        )
    else:
        st.info("No ELO data available for this league yet.")

elif active_tab == tabs[3]:
    st.header("🎮 Live Draft Simulator")
    st.markdown("Select two teams and dynamically draft champions to see the real-time probability shift.")
    all_teams = get_all_teams()
    
    colA, colB = st.columns(2)
    with colA:
        blue_team = st.selectbox("Blue Side Team", all_teams, index=all_teams.index("T1") if "T1" in all_teams else 0)
    with colB:
        red_team = st.selectbox("Red Side Team", all_teams, index=all_teams.index("Gen.G") if "Gen.G" in all_teams else 1)
        
    if blue_team == red_team:
        st.warning("Please select two different teams.")
    else:
        # Load available champions
        all_champs = sorted(set(team_df['pick1'].dropna().unique()) | set(team_df['pick2'].dropna().unique()))
        champ_options = [""] + [c for c in all_champs if isinstance(c, str)]
        
        st.markdown("### Draft")
        c1, c2 = st.columns(2)
        
        blue_champs = []
        red_champs = []
        
        with c1:
            st.markdown(f"**{blue_team} (Blue)**")
            for i in range(1, 6):
                c = st.selectbox(f"B{i}", champ_options, key=f"blue_{i}")
                blue_champs.append(c)
                
        with c2:
            st.markdown(f"**{red_team} (Red)**")
            for i in range(1, 6):
                c = st.selectbox(f"R{i}", champ_options, key=f"red_{i}")
                red_champs.append(c)
                
        from src.inference.matchup_analysis import generate_scouting_report, generate_meta_draft_insights
        
        # Calculate Baseline
        baseline_report = generate_scouting_report(blue_team, red_team, team_df, elo_dict, features_df)
        base_prob = baseline_report["win_prob_a"]
        
        st.markdown("---")
        st.markdown("### Baseline Win Probability (Map 1)")
        c3, c4 = st.columns(2)
        with c3:
            st.metric(f"{blue_team}", f"{base_prob:.1%}")
        with c4:
            st.metric(f"{red_team}", f"{(1-base_prob):.1%}")
            
        st.progress(base_prob)
        
        st.markdown("---")
        st.markdown("### 🧠 Live Meta & Synergy Insights")
        
        if any(blue_champs) or any(red_champs):
            insights = generate_meta_draft_insights(blue_champs, red_champs, team_df)
            
            i1, i2 = st.columns(2)
            with i1:
                st.markdown(f"**{blue_team} (Blue side)**")
                for alert in insights["alerts"]:
                    if alert.get("side") in ["Blue", "Neutral"]:
                        if alert["type"] == "success":
                            st.success(alert["msg"])
                        elif alert["type"] == "warning":
                            st.warning(alert["msg"])
                        else:
                            st.info(alert["msg"])
                            
            with i2:
                st.markdown(f"**{red_team} (Red side)**")
                for alert in insights["alerts"]:
                    if alert.get("side") in ["Red", "Neutral"]:
                        if alert["type"] == "success":
                            st.success(alert["msg"])
                        elif alert["type"] == "warning":
                            st.warning(alert["msg"])
                        else:
                            st.info(alert["msg"])
        else:
            st.info("Pick champions above to generate real-time draft insights.")

