"""
Improved March Madness Tournament Simulator with proper bracket structure.

Uses the standard NCAA tournament bracket logic:
- 4 regions, each with 16 teams (seeds 1-16)
- Winners advance in a tree structure
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict, Counter
from tqdm import tqdm


class BracketStructure:
    """
    Encodes the standard NCAA tournament bracket structure.
    """
    
    @staticmethod
    def get_r64_pairings():
        """
        Standard R64 seed pairings within each region.
        Returns list of (higher_seed, lower_seed) tuples.
        """
        return [
            (1, 16), (8, 9), (5, 12), (4, 13),
            (6, 11), (3, 14), (7, 10), (2, 15)
        ]
    
    @staticmethod
    def get_bracket_tree():
        """
        Define how winners advance through rounds.
        Returns dict mapping (game_num_in_previous_round) -> (parent_game_in_next_round)
        """
        # In each region, 8 R64 games -> 4 R32 games -> 2 R16 games -> 1 Elite8 game
        return {
            'R64_to_R32': [(0,1,0), (2,3,1), (4,5,2), (6,7,3)],  # Games 0,1 feed game 0 of R32
            'R32_to_R16': [(0,1,0), (2,3,1)],
            'R16_to_E8': [(0,1,0)],
        }


class ImprovedTournamentSimulator:
    """
    Tournament simulator that properly handles bracket structure.
    """

    def __init__(self, matchups_df: pd.DataFrame, predict_function):
        """
        Args:
            matchups_df: CSV data with team info
            predict_function: Function(team1_dict, team2_dict) -> probability team1 wins
        """
        self.matchups_df = matchups_df
        self.predict_function = predict_function
        self.bracket = BracketStructure()
        self.games_played = []  # Track all games in this simulation

        # Build team lookup
        self._build_team_lookup()
        
    def _build_team_lookup(self):
        """Create lookup dicts for team information."""
        self.teams_by_id = {}
        self.teams_by_name = {}

        for _, row in self.matchups_df.iterrows():
            # Use TEAM as identifier (2026 file doesn't have TEAM NO)
            team_name = row['TEAM']
            if team_name not in self.teams_by_name:
                team_dict = row.to_dict()
                self.teams_by_name[team_name] = team_dict
    
    def _get_r64_matchups_by_region(self, year: int):
        """
        Extract R64 matchups organized by region.
        Handles First Four games (play-in games).

        Returns: List of 4 regions, each with 8 matchups
        """
        # Get all teams in the R64 (already in correct order in 2026 file)
        r64_teams = self.matchups_df[
            (self.matchups_df['YEAR'] == year) &
            (self.matchups_df['CURRENT ROUND'] == 64)
        ].reset_index(drop=True)
        
        # Handle First Four - there are 68 teams, need to get to 64
        # First Four typically involves: 4 lowest-seeded at-large teams (11-seeds) 
        # and 4 lowest-seeded automatic qualifiers (16-seeds)
        
        # For now, keep the first occurrence of duplicate seeds
        # This simulates First Four results already being determined
        seed_counts = r64_teams.groupby('SEED').size()
        
        filtered_teams = []
        seen_seeds_in_position = defaultdict(int)
        
        for _, team in r64_teams.iterrows():
            seed = team['SEED']
            
            # Determine how many teams with this seed we should keep
            if seed == 11:
                max_count = 4  # Keep 4 11-seeds (2 from First Four)
            elif seed == 16:
                max_count = 4  # Keep 4 16-seeds (2 from First Four)
            else:
                max_count = 4  # Standard 4 of each seed (one per region)
            
            # Count position within this seed group
            position_in_group = seen_seeds_in_position[seed]
            
            if position_in_group < max_count:
                filtered_teams.append(team.to_dict())
                seen_seeds_in_position[seed] += 1
        
        # Now we should have exactly 64 teams
        teams_list = filtered_teams
        
        if len(teams_list) != 64:
            print(f"Warning: Expected 64 teams, got {len(teams_list)}")
        
        # Group teams into 4 regions of 16 teams each
        # The CSV lists teams in order by BY YEAR NO
        regions = []
        teams_per_region = 16
        
        for region_num in range(4):
            start_idx = region_num * teams_per_region
            end_idx = start_idx + teams_per_region
            
            if end_idx > len(teams_list):
                # If we don't have enough teams, pad with what we have
                region_teams = teams_list[start_idx:]
            else:
                region_teams = teams_list[start_idx:end_idx]
            
            # Create matchups by pairing teams in order
            # Assumes CSV has teams pre-ordered for correct bracket matchups
            region_matchups = []
            for i in range(0, len(region_teams), 2):
                if i + 1 < len(region_teams):
                    region_matchups.append((region_teams[i], region_teams[i + 1]))
            
            regions.append(region_matchups)
        
        return regions
    
    def simulate_game(self, team1: Dict, team2: Dict, round_name: str = "Unknown") -> Dict:
        """Simulate single game, return winner. Tracks game outcome."""
        prob_team1_wins = self.predict_function(team1, team2)

        if np.random.random() < prob_team1_wins:
            winner = team1.copy()
        else:
            winner = team2.copy()

        # Track game
        self.games_played.append({
            'round': round_name,
            'team_a': team1['TEAM'],
            'team_b': team2['TEAM'],
            'winner': winner['TEAM']
        })

        return winner
    
    def simulate_regional_round(self, matchups: List[Tuple[Dict, Dict]], round_name: str = "Unknown") -> List[Dict]:
        """Simulate all games in a round, return winners."""
        winners = []
        for team1, team2 in matchups:
            winner = self.simulate_game(team1, team2, round_name)
            winners.append(winner)
        return winners
    
    def advance_to_next_round(self, winners: List[Dict]) -> List[Tuple[Dict, Dict]]:
        """
        Pair winners from previous round for next round.
        Uses bracket tree structure: winners[0] plays winners[1], winners[2] plays winners[3], etc.
        """
        next_round_matchups = []
        for i in range(0, len(winners), 2):
            if i + 1 < len(winners):
                next_round_matchups.append((winners[i], winners[i + 1]))
        return next_round_matchups
    
    def simulate_region(self, region_matchups: List[Tuple[Dict, Dict]]) -> Dict:
        """
        Simulate one region from R64 through Elite 8.
        Returns the regional champion.
        """
        # Round of 64 (8 games -> 8 winners)
        r64_winners = self.simulate_regional_round(region_matchups, 'R64')

        # Round of 32 (4 games -> 4 winners)
        r32_matchups = self.advance_to_next_round(r64_winners)
        r32_winners = self.simulate_regional_round(r32_matchups, 'R32')

        # Sweet 16 (2 games -> 2 winners)
        r16_matchups = self.advance_to_next_round(r32_winners)
        r16_winners = self.simulate_regional_round(r16_matchups, 'S16')

        # Elite 8 (1 game -> 1 winner = regional champion)
        elite8_matchup = self.advance_to_next_round(r16_winners)
        regional_champion = self.simulate_regional_round(elite8_matchup, 'E8')[0]

        return {
            'champion': regional_champion,
            'runner_up': r16_winners[1] if regional_champion == r16_winners[0] else r16_winners[0],
            'final_four_seeds': r16_winners,
            'elite_eight': r32_winners,
            'sweet_sixteen': r64_winners
        }
    
    def simulate_tournament(self, year: int = 2026) -> Dict:
        """
        Simulate entire tournament.

        Returns dict with champion, runner-up, final four, etc.
        """
        # Reset games for this tournament
        self.games_played = []

        # Get R64 matchups by region
        regions = self._get_r64_matchups_by_region(year)

        # Simulate each region
        regional_results = []
        all_sweet_sixteen = []
        all_elite_eight = []

        for region_matchups in regions:
            result = self.simulate_region(region_matchups)
            regional_results.append(result)
            all_sweet_sixteen.extend([t['TEAM'] for t in result['sweet_sixteen']])
            all_elite_eight.extend([t['TEAM'] for t in result['elite_eight']])

        # Final Four (4 regional champions)
        final_four_teams = [r['champion'] for r in regional_results]

        # National Semifinals (Final Four games)
        semifinal1 = self.simulate_game(final_four_teams[0], final_four_teams[1], 'F4')
        semifinal2 = self.simulate_game(final_four_teams[2], final_four_teams[3], 'F4')

        # Championship Game
        champion = self.simulate_game(semifinal1, semifinal2, 'Championship')
        runner_up = semifinal2 if champion == semifinal1 else semifinal1

        return {
            'champion': champion['TEAM'],
            'runner_up': runner_up['TEAM'],
            'final_four': [t['TEAM'] for t in final_four_teams],
            'elite_eight': all_elite_eight,
            'sweet_sixteen': all_sweet_sixteen
        }


class MonteCarloSimulator:
    """Run Monte Carlo simulations."""

    def __init__(self, tournament_sim: ImprovedTournamentSimulator):
        self.tournament_sim = tournament_sim
        self.game_stats = {}  # Track game statistics across simulations

    def run_simulations(self, n_simulations: int = 10000, year: int = 2026) -> pd.DataFrame:
        """
        Run Monte Carlo simulations and aggregate results.
        Also tracks game-by-game statistics.
        """
        results = defaultdict(lambda: defaultdict(int))
        self.game_stats = {}  # Reset game stats

        for sim_result in tqdm(
            (self.tournament_sim.simulate_tournament(year) for _ in range(n_simulations)),
            total=n_simulations,
            desc="Running simulations"
        ):

            # Aggregate team results
            results[sim_result['champion']]['champion'] += 1
            results[sim_result['runner_up']]['runner_up'] += 1

            for team in sim_result['final_four']:
                results[team]['final_four'] += 1

            for team in sim_result['elite_eight']:
                results[team]['elite_eight'] += 1

            for team in sim_result['sweet_sixteen']:
                results[team]['sweet_sixteen'] += 1

            # Aggregate game statistics
            for game in self.tournament_sim.games_played:
                # Normalize game key (always alphabetically ordered)
                team_a = game['team_a']
                team_b = game['team_b']
                game_key = (game['round'], tuple(sorted([team_a, team_b])))

                if game_key not in self.game_stats:
                    self.game_stats[game_key] = {
                        'occurrences': 0,
                        'team_a': min(team_a, team_b),
                        'team_b': max(team_a, team_b),
                        'round': game['round'],
                        team_a: 0,
                        team_b: 0
                    }

                self.game_stats[game_key]['occurrences'] += 1
                self.game_stats[game_key][game['winner']] += 1

        # Convert to DataFrame
        df_results = []
        for team, counts in results.items():
            df_results.append({
                'Team': team,
                'Champion_Count': counts['champion'],
                'Champion_Pct': f"{counts['champion'] / n_simulations * 100:.1f}%",
                'Runner_Up_Count': counts['runner_up'],
                'Final_Four_Count': counts['final_four'],
                'Final_Four_Pct': f"{counts['final_four'] / n_simulations * 100:.1f}%",
                'Elite_Eight_Count': counts['elite_eight'],
                'Sweet_16_Count': counts['sweet_sixteen']
            })

        df = pd.DataFrame(df_results)
        df = df.sort_values('Champion_Count', ascending=False).reset_index(drop=True)

        return df
    
    def get_game_statistics(self) -> pd.DataFrame:
        """
        Convert game statistics to DataFrame.
        Returns: DataFrame with columns [Round, Team_A, Team_B, Occurrences, Team_A_Wins, Team_B_Wins]
        """
        game_rows = []
        for game_key, stats in self.game_stats.items():
            round_name = game_key[0]
            team_a = stats['team_a']
            team_b = stats['team_b']

            game_rows.append({
                'Round': round_name,
                'Team_A': team_a,
                'Team_B': team_b,
                'Occurrences': stats['occurrences'],
                'Team_A_Wins': stats[team_a],
                'Team_B_Wins': stats[team_b]
            })

        df = pd.DataFrame(game_rows)
        if len(df) > 0:
            # Sort by round then occurrences
            round_order = {'R64': 1, 'R32': 2, 'S16': 3, 'E8': 4, 'F4': 5, 'Championship': 6}
            df['round_sort'] = df['Round'].map(round_order)
            df = df.sort_values(['round_sort', 'Occurrences'], ascending=[True, False])
            df = df.drop('round_sort', axis=1).reset_index(drop=True)

        return df

    def get_most_likely_bracket(self, results_df: pd.DataFrame) -> Dict:
        """
        Construct most likely bracket from simulation results.
        """
        # Champion = team with highest championship probability
        champion = results_df.iloc[0]['Team']

        # Final Four = top 4 by Final Four count
        final_four = results_df.nlargest(4, 'Final_Four_Count')['Team'].tolist()

        # Elite Eight = top 8
        elite_eight = results_df.nlargest(8, 'Elite_Eight_Count')['Team'].tolist()

        # Sweet Sixteen = top 16
        sweet_sixteen = results_df.nlargest(16, 'Sweet_16_Count')['Team'].tolist()

        return {
            'champion': champion,
            'final_four': final_four,
            'elite_eight': elite_eight,
            'sweet_sixteen': sweet_sixteen
        }


# Example usage
if __name__ == "__main__":
    # Simple seed-based prediction
    def predict_win_probability(team1, team2):
        seed1, seed2 = team1['SEED'], team2['SEED']
        seed_diff = seed2 - seed1
        prob = 0.5 + (seed_diff * 0.035)
        return max(0.05, min(0.95, prob))
    
    # Load data
    df = pd.read_csv('/mnt/user-data/uploads/Tournament_Matchups.csv')
    
    # Run simulation
    sim = ImprovedTournamentSimulator(df, predict_win_probability)
    
    print("Testing single simulation...")
    result = sim.simulate_tournament(2026)
    print(f"Champion: {result['champion']}")
    print(f"Final Four: {', '.join(result['final_four'])}")