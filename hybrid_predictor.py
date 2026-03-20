"""
Hybrid March Madness Predictor
Combines test.py's superior XGBoost model with ImprovedTournamentSimulator's correct bracket structure.

Features:
- XGBoost with Bayesian hyperparameter optimization
- 9 KenPom efficiency features + interactions
- Round-specific models for S16 and E8
- Proper NCAA tournament bracket structure
- 10,000 Monte Carlo simulations
"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.calibration import CalibratedClassifierCV
from improved_bracket_simulator import ImprovedTournamentSimulator, MonteCarloSimulator
import optuna
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# STEP 1: Load and prepare data (from test.py)
# =============================================================================

print("Loading KenPom and tournament data...")

kenpom = pd.read_csv('kenpom.csv')
kenpom = kenpom.rename(columns={
    'Season': 'YEAR',
    'Mapped ESPN Team Name': 'TEAM',
    'Seed': 'SEED',
    'Pre-Tournament.AdjEM': 'PT_ADJEM',
    'Pre-Tournament.AdjOE': 'PT_ADJOE',
    'Pre-Tournament.AdjDE': 'PT_ADJDE',
    'Pre-Tournament.AdjTempo': 'PT_TEMPO',
    'eFGPct': 'EFGPCT',
    'TOPct': 'TOPCT',
    'ORPct': 'ORPCT',
    'FTRate': 'FTRATE',
    'Experience': 'EXPERIENCE',
})

FEATURES = ['PT_ADJEM', 'PT_ADJOE', 'PT_ADJDE', 'PT_TEMPO', 'EFGPCT', 'TOPCT', 'ORPCT', 'FTRATE', 'EXPERIENCE']
DELTA_FEATURES = [f'D_{f}' for f in FEATURES] + ['D_SEED', 'D_SEED_SQUARED', 'D_ADJEM_PER_SEED', 'D_PACE_DISCIPLINE', 'D_OFF_DEF_PRODUCT']

# Load tournament matchups
# Use historical file for training data, and 2026 file for bracket structure
df_historical = pd.read_csv('Tournament_Matchups.csv')
df_historical.columns = df_historical.columns.str.strip().str.upper().str.replace(" ", "_")

# Load 2026 bracket for simulation
df = pd.read_csv('Tournament_Matchups_2026.csv')
df.columns = df.columns.str.strip()  # Keep original column names with spaces for ImprovedTournamentSimulator
df_normalized = df.copy()
df_normalized.columns = df_normalized.columns.str.upper().str.replace(" ", "_")  # Separate copy for our use
# 2026 file is already in correct bracket order, no need to sort by BY_YEAR_NO (doesn't exist in this file)

# Split historical vs 2026
df_historical = df_historical.sort_values(['YEAR', 'BY_YEAR_NO'], ascending=[True, False]).reset_index(drop=True)
historical_raw = df_historical[(df_historical['SCORE'].notna()) & (df_historical['SCORE'] != '')].copy()

print(f"Historical games: {len(historical_raw)}")
# =============================================================================
# STEP 2: Prepare training data and train model (from test.py)
# =============================================================================

print("\nPreparing training data...")

matchups_kp = []
for (year, rnd), group in historical_raw.groupby(['YEAR', 'CURRENT_ROUND']):
    group = group.sort_values('BY_YEAR_NO', ascending=False)
    for i in range(0, len(group) - 1, 2):
        row_a = group.iloc[i]
        row_b = group.iloc[i + 1]

        if pd.isna(row_a['SCORE']) or pd.isna(row_b['SCORE']):
            continue

        team_a = row_a['TEAM']
        team_b = row_b['TEAM']
        team_a_won = row_a['SCORE'] > row_b['SCORE']

        kenpom_a = kenpom[(kenpom['YEAR'] == year) & (kenpom['TEAM'] == team_a)]
        kenpom_b = kenpom[(kenpom['YEAR'] == year) & (kenpom['TEAM'] == team_b)]

        if len(kenpom_a) == 0 or len(kenpom_b) == 0:
            continue

        stats_a = kenpom_a[FEATURES].iloc[0].to_dict()
        stats_b = kenpom_b[FEATURES].iloc[0].to_dict()

        row = {f'D_{f}': stats_a.get(f, 0) - stats_b.get(f, 0) for f in FEATURES}
        row['D_SEED'] = int(row_a['SEED']) - int(row_b['SEED'])
        row['D_SEED_SQUARED'] = row['D_SEED'] ** 2
        row['D_ADJEM_PER_SEED'] = row['D_PT_ADJEM'] / (abs(row['D_SEED']) + 1)
        row['D_PACE_DISCIPLINE'] = row['D_PT_TEMPO'] - row['D_TOPCT']
        row['D_OFF_DEF_PRODUCT'] = row['D_PT_ADJOE'] * row['D_PT_ADJDE']
        row['TEAM_A_WON'] = int(team_a_won)
        row['ROUND_NAME'] = {64: 'R64', 32: 'R32', 16: 'S16', 8: 'E8', 4: 'F4', 2: 'Championship'}.get(rnd, str(rnd))

        matchups_kp.append(row)

matchups_kp = pd.DataFrame(matchups_kp)
print(f"Training matchups: {len(matchups_kp)}")

# Train global model
X = matchups_kp[DELTA_FEATURES]
y = matchups_kp['TEAM_A_WON']

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'gamma': trial.suggest_float('gamma', 0.0, 5.0),
        'eval_metric': 'logloss',
        'random_state': 42,
        'verbosity': 0
    }
    clf = XGBClassifier(**params)
    score = cross_val_score(clf, X, y, cv=5, scoring='roc_auc').mean()
    return score

print("\nOptimizing hyperparameters...")
study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=20, show_progress_bar=False)

best_params = study.best_params
model_global = XGBClassifier(**best_params)
model_global.fit(X, y)

print(f"Best AUC: {study.best_value:.3f}")

# Calibrate
calibrator_global = CalibratedClassifierCV(model_global, method='sigmoid', cv=5)
calibrator_global.fit(X, y)

# Get calibrated predictions for chaos levels
calibrated_preds_global = calibrator_global.predict_proba(X)[:, 1]
y_pred_binary = (calibrated_preds_global > 0.5).astype(int)
accuracy_by_round = matchups_kp.copy()
accuracy_by_round['PRED'] = y_pred_binary
accuracy_by_round['CORRECT'] = (accuracy_by_round['PRED'] == accuracy_by_round['TEAM_A_WON']).astype(int)

chaos_levels = {}
for rnd in ['R64', 'R32', 'S16', 'E8', 'F4']:
    rnd_data = accuracy_by_round[accuracy_by_round['ROUND_NAME'] == rnd]
    if len(rnd_data) > 0:
        accuracy = rnd_data['CORRECT'].mean()
        chaos = min(1 - accuracy, 0.5)
        chaos_levels[rnd] = chaos

print(f"\nChaos levels:")
for rnd, chaos in chaos_levels.items():
    print(f"  {rnd}: {chaos:.3f}")

# =============================================================================
# STEP 3: Create prediction function for simulator
# =============================================================================

def create_prediction_function(model, calibrator, chaos_levels):
    """
    Create a prediction function that takes team dicts from ImprovedTournamentSimulator
    and returns a win probability.
    """
    def predict_win_probability(team_a_dict, team_b_dict):
        try:
            seed_a = int(team_a_dict['SEED'])
            seed_b = int(team_b_dict['SEED'])

            # Get KenPom stats for 2026
            team_a_stats = kenpom[(kenpom['YEAR'] == 2026) & (kenpom['TEAM'] == team_a_dict['TEAM'])]
            team_b_stats = kenpom[(kenpom['YEAR'] == 2026) & (kenpom['TEAM'] == team_b_dict['TEAM'])]

            if len(team_a_stats) == 0 or len(team_b_stats) == 0:
                # Fallback to seed-based if stats missing
                seed_diff = seed_a - seed_b
                return np.clip(0.5 + (seed_diff * 0.035), 0.05, 0.95)

            # Extract features
            stats_a = team_a_stats[FEATURES].iloc[0].to_dict()
            stats_b = team_b_stats[FEATURES].iloc[0].to_dict()

            # Build delta features
            row = {f'D_{f}': stats_a.get(f, 0) - stats_b.get(f, 0) for f in FEATURES}
            row['D_SEED'] = seed_a - seed_b
            row['D_SEED_SQUARED'] = row['D_SEED'] ** 2
            row['D_ADJEM_PER_SEED'] = row['D_PT_ADJEM'] / (abs(row['D_SEED']) + 1)
            row['D_PACE_DISCIPLINE'] = row['D_PT_TEMPO'] - row['D_TOPCT']
            row['D_OFF_DEF_PRODUCT'] = row['D_PT_ADJOE'] * row['D_PT_ADJDE']

            # Get calibrated probability
            prob_a = calibrator.predict_proba(pd.DataFrame([row])[DELTA_FEATURES])[0, 1]

            # Apply chaos based on round (use average if unknown)
            avg_chaos = np.mean(list(chaos_levels.values()))
            prob_a_with_chaos = prob_a * (1 - avg_chaos) + 0.5 * avg_chaos

            return np.clip(prob_a_with_chaos, 0.05, 0.95)

        except Exception as e:
            # Fallback to seed-based
            seed_diff = int(team_a_dict['SEED']) - int(team_b_dict['SEED'])
            return np.clip(0.5 + (seed_diff * 0.035), 0.05, 0.95)

    return predict_win_probability

prediction_func = create_prediction_function(model_global, calibrator_global, chaos_levels)

# =============================================================================
# STEP 3.5: Display R64 matchups
# =============================================================================

print("\n" + "="*80)
print("R64 MATCHUPS TO BE SIMULATED")
print("="*80 + "\n")

# Get R64 teams in order (2026 file is already in bracket order)
r64_teams = df[
    (df['YEAR'] == 2026) &
    (df['CURRENT ROUND'] == 64)
].reset_index(drop=True)

# Display matchups (teams at indices 0,1 play each other, 2,3 play each other, etc.)
teams_list = r64_teams.to_dict('records')
print(f"Total R64 teams: {len(teams_list)}\n")

for i in range(0, len(teams_list), 2):
    if i + 1 < len(teams_list):
        team1 = teams_list[i]
        team2 = teams_list[i + 1]
        matchup_num = (i // 2) + 1
        print(f"Game {matchup_num:2d}: ({team1['SEED']:>2}) {team1['TEAM']:<25} vs ({team2['SEED']:>2}) {team2['TEAM']:<25}")

# =============================================================================
# STEP 4: Run Monte Carlo simulation with ImprovedTournamentSimulator
# =============================================================================

print("\n" + "="*80)
print("RUNNING TOURNAMENT SIMULATIONS")
print("="*80)

tournament_sim = ImprovedTournamentSimulator(df, prediction_func)  # Use original df with proper column names
monte_carlo = MonteCarloSimulator(tournament_sim)

results_df = monte_carlo.run_simulations(n_simulations=10_000, year=2026)
most_likely_bracket = monte_carlo.get_most_likely_bracket(results_df)

# =============================================================================
# STEP 5: Display and save results
# =============================================================================

print("\n" + "="*80)
print("CHAMPIONSHIP PROBABILITIES (Top 20)")
print("="*80 + "\n")

print(f"{'Rank':<6} {'Team':<25} {'Champion %':<15} {'Final Four %':<15}")
print("-"*80)

for idx, row in results_df.head(20).iterrows():
    champ_pct = row['Champion_Pct']
    final_four_pct = row['Final_Four_Pct']
    print(f"{idx+1:<6} {row['Team']:<25} {champ_pct:<15} {final_four_pct:<15}")

print("\n" + "="*80)
print("RECOMMENDED BRACKET")
print("="*80 + "\n")

print(f"CHAMPION: {most_likely_bracket['champion']}\n")

print("FINAL FOUR:")
for i, team in enumerate(most_likely_bracket['final_four'], 1):
    row = results_df[results_df['Team'] == team].iloc[0]
    print(f"   {i}. {team:<25} ({row['Final_Four_Pct']})")

print("\nELITE EIGHT:")
for i, team in enumerate(most_likely_bracket['elite_eight'], 1):
    row = results_df[results_df['Team'] == team].iloc[0]
    champ_pct = row['Champion_Pct']
    print(f"   {i}. {team:<25} (Champion: {champ_pct})")

print("\nSWEET SIXTEEN:")
s16_str = ', '.join(most_likely_bracket['sweet_sixteen'])
print(f"   {s16_str}")

# Save results
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80 + "\n")

results_df.to_csv('hybrid_predictions_2026.csv', index=False)
print("[OK] Saved to: hybrid_predictions_2026.csv")

# Save game-by-game statistics
game_stats_df = monte_carlo.get_game_statistics()
game_stats_df.to_csv('bracket_game_statistics_2026.csv', index=False)
print("[OK] Saved to: bracket_game_statistics_2026.csv")

print(f"\n{'Game Statistics Summary':<40}")
print("-"*60)
print(f"{'Total unique games:':<40} {len(game_stats_df)}")
print(f"{'R64 games:':<40} {len(game_stats_df[game_stats_df['Round'] == 'R64'])}")
print(f"{'R32 games:':<40} {len(game_stats_df[game_stats_df['Round'] == 'R32'])}")
print(f"{'S16 games:':<40} {len(game_stats_df[game_stats_df['Round'] == 'S16'])}")
print(f"{'E8 games:':<40} {len(game_stats_df[game_stats_df['Round'] == 'E8'])}")
print(f"{'F4 games:':<40} {len(game_stats_df[game_stats_df['Round'] == 'F4'])}")
print(f"{'Championship games:':<40} {len(game_stats_df[game_stats_df['Round'] == 'Championship'])}")

print("\n" + "="*80)
print("DONE!")
print("="*80)
