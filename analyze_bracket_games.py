"""
Analyze bracket game statistics to construct the most likely tournament scenario
and provide detailed insights about game outcomes.
"""

import pandas as pd
import numpy as np
from collections import defaultdict

# Load game statistics
print("Loading bracket game statistics...")
try:
    games_df = pd.read_csv('bracket_game_statistics_2026.csv')
except FileNotFoundError:
    print("ERROR: bracket_game_statistics_2026.csv not found.")
    print("Please run hybrid_predictor.py first to generate this file.")
    exit(1)

print(f"Loaded {len(games_df)} unique games\n")

# =============================================================================
# PART 1: CONSTRUCT MOST LIKELY TOURNAMENT SCENARIO
# =============================================================================

print("=" * 80)
print("MOST LIKELY TOURNAMENT SCENARIO")
print("=" * 80 + "\n")

def get_most_likely_winners(games_df):
    """
    For each round, select the most likely winner of each matchup.
    Returns a dict of {round: [(team_a, team_b, winner, prob), ...]}
    """
    round_order = ['R64', 'R32', 'S16', 'E8', 'F4', 'Championship']
    scenario = {}

    for round_name in round_order:
        round_games = games_df[games_df['Round'] == round_name].copy()

        if len(round_games) == 0:
            continue

        # For each game, determine the winner
        round_winners = []
        for _, game in round_games.iterrows():
            team_a = game['Team_A']
            team_b = game['Team_B']
            team_a_wins = game['Team_A_Wins']
            team_b_wins = game['Team_B_Wins']
            total = game['Occurrences']

            # Determine winner
            if team_a_wins > team_b_wins:
                winner = team_a
                win_pct = team_a_wins / total * 100
            else:
                winner = team_b
                win_pct = team_b_wins / total * 100

            round_winners.append({
                'team_a': team_a,
                'team_b': team_b,
                'winner': winner,
                'win_pct': win_pct,
                'occurrences': total
            })

        scenario[round_name] = round_winners

    return scenario

scenario = get_most_likely_winners(games_df)

# Display by round
for round_name in ['R64', 'R32', 'S16', 'E8', 'F4', 'Championship']:
    if round_name not in scenario:
        continue

    round_games = scenario[round_name]
    print(f"\n{round_name} ({len(round_games)} game{'s' if len(round_games) != 1 else ''})")
    print("-" * 80)

    for game in round_games:
        vs = f"{game['team_a']} vs {game['team_b']}"
        print(f"  {vs:<50} → {game['winner']:<20} ({game['win_pct']:.1f}%)")

# Extract champion
if 'Championship' in scenario and len(scenario['Championship']) > 0:
    champion = scenario['Championship'][0]['winner']
    print(f"\n{'='*80}")
    print(f"🏆 MOST LIKELY CHAMPION: {champion}")
    print(f"{'='*80}\n")

# =============================================================================
# PART 2: DETAILED GAME ANALYSIS
# =============================================================================

print("\n" + "=" * 80)
print("GAME ANALYSIS BY ROUND")
print("=" * 80 + "\n")

for round_name in ['R64', 'R32', 'S16', 'E8', 'F4', 'Championship']:
    round_games = games_df[games_df['Round'] == round_name].copy()

    if len(round_games) == 0:
        continue

    # Calculate win probability
    round_games['team_a_win_pct'] = (round_games['Team_A_Wins'] / round_games['Occurrences'] * 100).round(1)
    round_games['competitiveness'] = abs(round_games['Team_A_Wins'] - round_games['Team_B_Wins']) / round_games['Occurrences']

    print(f"\n{round_name}")
    print(f"  Total games in round: {len(round_games)}")
    print(f"  Total matchups across all simulations: {round_games['Occurrences'].sum():,}")

    # Most competitive games (closest to 50-50)
    most_competitive = round_games.nsmallest(3, 'competitiveness')
    print(f"\n  Most Competitive Games (closest to 50-50):")
    for _, game in most_competitive.iterrows():
        print(f"    {game['Team_A']} vs {game['Team_B']}: {game['team_a_win_pct']:.1f}% vs {100-game['team_a_win_pct']:.1f}%")

    # Most one-sided games
    most_lopsided = round_games.nlargest(3, 'competitiveness')
    print(f"\n  Most Lopsided Games (most predictable):")
    for _, game in most_lopsided.iterrows():
        if game['Team_A_Wins'] > game['Team_B_Wins']:
            print(f"    {game['Team_A']} vs {game['Team_B']}: {game['team_a_win_pct']:.1f}% vs {100-game['team_a_win_pct']:.1f}%")
        else:
            print(f"    {game['Team_A']} vs {game['Team_B']}: {game['team_a_win_pct']:.1f}% vs {100-game['team_a_win_pct']:.1f}%")

# =============================================================================
# PART 3: BRACKET UNCERTAINTY
# =============================================================================

print("\n\n" + "=" * 80)
print("BRACKET UNCERTAINTY ANALYSIS")
print("=" * 80 + "\n")

for round_name in ['R64', 'R32', 'S16', 'E8', 'F4', 'Championship']:
    round_games = games_df[games_df['Round'] == round_name].copy()

    if len(round_games) == 0:
        continue

    # How many times does the "favorite" win in this round?
    round_games['favorite_wins'] = (
        (round_games['Team_A_Wins'] > round_games['Team_B_Wins']).astype(int) * round_games['Team_A_Wins'] +
        (round_games['Team_B_Wins'] >= round_games['Team_A_Wins']).astype(int) * round_games['Team_B_Wins']
    )

    favorite_win_rate = round_games['favorite_wins'].sum() / round_games['Occurrences'].sum() * 100

    print(f"{round_name}:")
    print(f"  Favorite win rate: {favorite_win_rate:.1f}%")
    print(f"  Bracket uncertainty: {100 - favorite_win_rate:.1f}%")

# =============================================================================
# PART 4: FINAL FOUR TEAMS
# =============================================================================

print("\n\n" + "=" * 80)
print("FINAL FOUR ANALYSIS")
print("=" * 80 + "\n")

# Find all teams that make it to F4 (winners of E8)
e8_games = games_df[games_df['Round'] == 'E8'].copy()
final_four_teams = set()

for _, game in e8_games.iterrows():
    if game['Team_A_Wins'] > game['Team_B_Wins']:
        final_four_teams.add(game['Team_A'])
    else:
        final_four_teams.add(game['Team_B'])

print(f"Teams in most likely Final Four:")
for i, team in enumerate(sorted(final_four_teams), 1):
    print(f"  {i}. {team}")

# Show F4 matchups
f4_games = games_df[games_df['Round'] == 'F4'].copy()
print(f"\nFinal Four matchups:")
for _, game in f4_games.iterrows():
    winner = game['Team_A'] if game['Team_A_Wins'] > game['Team_B_Wins'] else game['Team_B']
    win_pct = max(game['Team_A_Wins'], game['Team_B_Wins']) / game['Occurrences'] * 100
    print(f"  {game['Team_A']} vs {game['Team_B']} → {winner} ({win_pct:.1f}%)")

# =============================================================================
# PART 5: SUMMARY STATISTICS
# =============================================================================

print("\n\n" + "=" * 80)
print("SUMMARY STATISTICS")
print("=" * 80 + "\n")

print(f"Total unique games: {len(games_df)}")
print(f"Total game occurrences: {games_df['Occurrences'].sum():,}")
print(f"Number of simulations: {games_df[games_df['Round'] == 'R64']['Occurrences'].iloc[0]:,}")

# Breakdown by round
print(f"\nGames by round:")
for round_name in ['R64', 'R32', 'S16', 'E8', 'F4', 'Championship']:
    count = len(games_df[games_df['Round'] == round_name])
    if count > 0:
        print(f"  {round_name}: {count} games")

print("\n" + "=" * 80)
