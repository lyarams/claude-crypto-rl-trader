"""
Analyse détaillée des résultats finaux
Compare USD balance vs BTC balance (Buy & Hold)
Objectif: Maximiser Sortino (pas juste return)
"""

import pandas as pd
import numpy as np
import json
from tabulate import tabulate

# Charger les résultats
with open('optimization_results/best_hyperparameters.json', 'r') as f:
    optuna_results = f.read()

optimized_perf = pd.read_csv('results/optimized_agents_performance.csv')
ensemble_comparison = pd.read_csv('results/ensemble_comparison_multimarket.csv')

print("=" * 100)
print("ANALYSE COMPLÈTE DES RÉSULTATS")
print("=" * 100)
print()

# 1. Résultats Optuna
print("1. OPTIMISATION OPTUNA (50 trials)")
print("-" * 100)
optuna_data = json.loads(optuna_results)
print(f"Meilleur Sortino trouvé: {optuna_data['best_value']:.3f}")
print(f"Return moyen: {optuna_data['best_trial_metrics']['avg_return']:.2f}%")
print(f"Win Rate moyen: {optuna_data['best_trial_metrics']['avg_win_rate']:.1f}%")
print()
print("Détail par marché (meilleur trial):")
print(f"  BULL:  Sortino {optuna_data['best_trial_metrics']['BULL_sortino']:.3f}, Return {optuna_data['best_trial_metrics']['BULL_return']:.2f}%")
print(f"  BEAR:  Sortino {optuna_data['best_trial_metrics']['BEAR_sortino']:.3f}, Return {optuna_data['best_trial_metrics']['BEAR_return']:.2f}%")
print(f"  RANGE: Sortino {optuna_data['best_trial_metrics']['RANGE_sortino']:.3f}, Return {optuna_data['best_trial_metrics']['RANGE_return']:.2f}%")
print()

# 2. Agents optimisés
print("2. AGENTS OPTIMISÉS (5 agents, 150k timesteps)")
print("-" * 100)
print(tabulate(
    optimized_perf,
    headers='keys',
    tablefmt='grid',
    floatfmt='.2f',
    showindex=False
))
print()

# Meilleur agent par Sortino
best_sortino_idx = optimized_perf['avg_sortino'].idxmax()
best_agent = optimized_perf.loc[best_sortino_idx]
print(f"🏆 Meilleur agent par Sortino:")
print(f"   Agent: {best_agent['agent']}")
print(f"   Sortino: {best_agent['avg_sortino']:.3f}")
print(f"   Return: {best_agent['avg_return']:.2f}%")
print(f"   Win Rate: {best_agent['avg_win_rate']:.1f}%")
print()

# 3. Ensemble final
print("3. ENSEMBLE FINAL (Vote pondéré par Sortino)")
print("-" * 100)

# Filtrer les résultats de l'ensemble
ensemble_results = ensemble_comparison[
    ensemble_comparison['Agent'].str.contains('Ensemble')
]

if len(ensemble_results) > 0:
    print(tabulate(
        ensemble_results,
        headers='keys',
        tablefmt='grid',
        floatfmt='.2f',
        showindex=False
    ))
else:
    print("⚠️  Pas de résultats d'ensemble trouvés")

print()

# 4. Comparaison USD vs BTC
print("4. COMPARAISON USD BALANCE vs BTC HOLD")
print("-" * 100)
print()

# Charger les données de marché pour calculer BTC performance
df_bull = pd.read_csv('data/market_periods/btc_bull_market.csv', index_col=0, parse_dates=True)
df_bear = pd.read_csv('data/market_periods/btc_bear_market.csv', index_col=0, parse_dates=True)
df_range = pd.read_csv('data/market_periods/btc_range_market.csv', index_col=0, parse_dates=True)

markets = {
    'BULL': df_bull,
    'BEAR': df_bear,
    'RANGE': df_range
}

for market_name, df in markets.items():
    # Split test (derniers 20%)
    split_idx = int(len(df) * 0.8)
    df_test = df.iloc[split_idx:]

    # BTC performance (Buy & Hold)
    btc_return = ((df_test.iloc[-1]['close'] - df_test.iloc[0]['close']) / df_test.iloc[0]['close']) * 100

    # Meilleur agent sur ce marché
    col_name = f'{market_name.lower()}_return'
    if col_name in optimized_perf.columns:
        best_agent_return = optimized_perf[col_name].max()

        print(f"{market_name} Market:")
        print(f"  BTC Buy & Hold: {btc_return:+.2f}%")
        print(f"  Meilleur Agent: {best_agent_return:+.2f}%")

        if best_agent_return > btc_return:
            print(f"  ✅ Agent bat BTC de {best_agent_return - btc_return:+.2f}%")
        else:
            print(f"  ❌ Agent perd vs BTC de {best_agent_return - btc_return:+.2f}%")
        print()

# 5. Analyse Sortino vs Return
print("5. ANALYSE SORTINO vs RETURN")
print("-" * 100)
print()
print("Rappel: L'objectif d'optimisation était le Sortino, pas le Return!")
print()

# Scatter plot des agents
print("Position des agents (Sortino vs Return):")
for idx, row in optimized_perf.iterrows():
    status = "✅" if row['avg_sortino'] > 0 else "❌"
    print(f"  {status} {row['agent']:20s} | Sortino: {row['avg_sortino']:+.3f} | Return: {row['avg_return']:+.2f}%")
print()

# 6. Diagnostic des problèmes
print("6. DIAGNOSTIC DES PROBLÈMES")
print("-" * 100)
print()

# Win Rate
avg_win_rate = optimized_perf['avg_win_rate'].mean()
print(f"❌ Win Rate moyen: {avg_win_rate:.1f}% (cible >60%)")

# Sortino négatif
neg_sortino = (optimized_perf['avg_sortino'] < 0).sum()
print(f"❌ Agents avec Sortino négatif: {neg_sortino}/5")

# Returns négatifs
neg_returns = (optimized_perf['avg_return'] < 0).sum()
print(f"❌ Agents avec Return négatif: {neg_returns}/5")

# Agent 4 (le meilleur)
agent4 = optimized_perf[optimized_perf['agent'] == 'Optimized Agent 4']
if len(agent4) > 0:
    print()
    print("✅ Agent 4 (meilleur):")
    print(f"   Win Rate: {agent4.iloc[0]['avg_win_rate']:.1f}%")
    print(f"   Range market: {agent4.iloc[0]['range_return']:+.2f}%")
    print(f"   → Seul agent qui trade activement")

print()

# 7. Recommandations
print("7. RECOMMANDATIONS POUR AMÉLIORATION")
print("-" * 100)
print()
print("Pour atteindre l'objectif de 118% return:")
print()
print("1. REWARD FUNCTION")
print("   → Augmenter pénalité pour HOLD prolongé")
print("   → Bonus plus important pour trades profitables")
print("   → Reward proportionnelle au profit (pas flat)")
print()
print("2. HYPERPARAMÈTRES")
print("   → ent_coef: 0.15-0.20 (actuellement 0.083)")
print("   → Plus de timesteps: 500k-1M (actuellement 150k)")
print("   → Augmenter clip_range pour plus d'exploration")
print()
print("3. ARCHITECTURE")
print("   → Essayer A2C ou SAC (plus exploratoires que PPO)")
print("   → Augmenter taille du réseau (64-128 neurones)")
print("   → Ajouter couche LSTM pour mémoire temporelle")
print()
print("4. DONNÉES")
print("   → Entraîner sur données plus variées")
print("   → Augmentation de données (noise, scaling)")
print("   → Validation walk-forward sur plus de périodes")
print()
print("5. OBJECTIF")
print("   → Optimiser directement le Return (pas Sortino)")
print("   → Ou optimiser un mix Return * Sortino")
print("   → Pénaliser Max Drawdown dans objectif")
print()

# 8. Progression vs objectif
print("8. PROGRESSION VS OBJECTIF @NOTADAMKING")
print("-" * 100)
print()

target_return = 118.0
target_alpha = 10.0

best_return = optimized_perf['avg_return'].max()
best_alpha = optimized_perf['avg_alpha'].max()

print(f"Objectif Return:  {target_return:.2f}%")
print(f"Notre meilleur:   {best_return:.2f}%")
print(f"Écart:            {best_return - target_return:+.2f}%")
print(f"Progression:      {(best_return / target_return * 100):.1f}%")
print()
print(f"Objectif Alpha:   +{target_alpha:.2f}%")
print(f"Notre meilleur:   {best_alpha:+.2f}%")
print(f"Écart:            {best_alpha - target_alpha:+.2f}%")
print()

if best_return > target_return:
    print("🎉 OBJECTIF ATTEINT!")
else:
    print(f"⚠️  Il manque {target_return - best_return:.2f}% pour atteindre l'objectif")
    print(f"   Estimation: {((target_return - best_return) / 5):.1f}% d'amélioration nécessaire par itération sur 5 itérations")

print()
print("=" * 100)
print("FIN DE L'ANALYSE")
print("=" * 100)
