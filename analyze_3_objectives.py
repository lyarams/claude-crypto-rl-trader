"""
Analyse des résultats selon les 3 objectifs:
1. Maximiser Sortino ratio
2. Maximiser balance USD (return absolu)
3. Maximiser balance BTC (alpha vs buy & hold)
"""

import json
import pandas as pd
import numpy as np


def load_results(results_file: str) -> dict:
    """Charge les résultats d'optimisation ou d'évaluation."""
    with open(results_file, 'r') as f:
        return json.load(f)


def analyze_3_objectives(results: dict, title: str = "ANALYSE"):
    """Affiche l'analyse selon les 3 objectifs."""
    print("=" * 100)
    print(f"{title}")
    print("=" * 100)
    print()

    metrics = results.get('best_trial_metrics', results.get('ensemble_performance_v3', {}).get('AVERAGE', {}))

    # Objectif 1: Sortino Ratio
    print("🎯 OBJECTIF 1: Maximiser Sortino Ratio (Risk-Adjusted Return)")
    print("-" * 100)

    if 'avg_sortino' in metrics:
        avg_sortino = metrics['avg_sortino']
    elif 'sortino' in metrics:
        avg_sortino = metrics['sortino']
    else:
        avg_sortino = 0

    print(f"Sortino Ratio Moyen: {avg_sortino:.3f}")

    if avg_sortino > 1.0:
        print("✅ EXCELLENT - Sortino >1.0 (excellent risk-adjusted return)")
    elif avg_sortino > 0.5:
        print("✅ BON - Sortino >0.5 (bon risk-adjusted return)")
    elif avg_sortino > 0:
        print("⚠️  ACCEPTABLE - Sortino >0 (positif mais faible)")
    else:
        print("❌ INSUFFISANT - Sortino négatif")

    print()

    # Objectif 2: Balance USD
    print("💵 OBJECTIF 2: Maximiser Balance USD (Return Absolu)")
    print("-" * 100)

    if 'avg_return' in metrics:
        avg_return = metrics['avg_return'] * 100
    elif 'return_pct' in metrics:
        avg_return = metrics['return_pct']
    else:
        avg_return = 0

    initial_balance = 10000
    final_balance = initial_balance * (1 + avg_return / 100)

    print(f"Balance Initiale: ${initial_balance:,.2f}")
    print(f"Balance Finale: ${final_balance:,.2f}")
    print(f"Return: {avg_return:+.2f}%")

    # Cible: 118% return = $21,800
    target_return = 118.0
    target_balance = initial_balance * (1 + target_return / 100)

    print(f"\nCible (@notadamking): {target_return}% = ${target_balance:,.2f}")
    print(f"Écart: {avg_return - target_return:+.2f}%")

    if avg_return > target_return:
        print(f"✅ OBJECTIF ATTEINT! +{avg_return - target_return:.2f}% au-dessus de la cible!")
    elif avg_return > target_return * 0.5:
        progress = (avg_return / target_return) * 100
        print(f"⚠️  {progress:.1f}% de l'objectif atteint")
    else:
        print(f"❌ Loin de l'objectif ({avg_return:.2f}% vs {target_return}%)")

    print()

    # Objectif 3: Balance BTC (Alpha)
    print("₿ OBJECTIF 3: Maximiser Balance BTC (Battre Buy & Hold)")
    print("-" * 100)

    if 'avg_alpha' in metrics:
        avg_alpha = metrics['avg_alpha'] * 100
    elif 'alpha_pct' in metrics:
        avg_alpha = metrics['alpha_pct']
    else:
        avg_alpha = 0

    print(f"Alpha Moyen: {avg_alpha:+.2f}%")

    # Cible: +10% alpha
    target_alpha = 10.0

    print(f"Cible: +{target_alpha}%")
    print(f"Écart: {avg_alpha - target_alpha:+.2f}%")

    if avg_alpha > target_alpha:
        print(f"✅ OBJECTIF ATTEINT! +{avg_alpha - target_alpha:.2f}% au-dessus de la cible!")
    elif avg_alpha > 0:
        progress = (avg_alpha / target_alpha) * 100
        print(f"⚠️  {progress:.1f}% de l'objectif atteint (alpha positif)")
    else:
        print(f"❌ Alpha négatif - Agent moins performant que BTC buy & hold")

    print()

    # Performance par marché
    if 'BULL_sortino' in metrics or 'BULL' in results:
        print("📊 PERFORMANCE PAR MARCHÉ")
        print("-" * 100)

        for market in ['BULL', 'BEAR', 'RANGE']:
            print(f"\n{market} Market:")

            if f'{market}_sortino' in metrics:
                sortino = metrics[f'{market}_sortino']
                ret = metrics[f'{market}_return'] * 100
                alpha = metrics.get(f'{market}_alpha', 0) * 100
                btc_ret = metrics.get(f'{market}_btc_return', 0) * 100
            elif market in results:
                market_data = results[market]
                sortino = market_data.get('sortino', 0)
                ret = market_data.get('return_pct', 0)
                alpha = market_data.get('alpha_pct', 0)
                btc_ret = market_data.get('btc_return_pct', 0)
            else:
                continue

            agent_balance = initial_balance * (1 + ret / 100)
            btc_balance = initial_balance * (1 + btc_ret / 100)

            print(f"  Sortino: {sortino:.2f}")
            print(f"  Agent USD: ${agent_balance:,.2f} ({ret:+.2f}%)")
            print(f"  BTC Hold: ${btc_balance:,.2f} ({btc_ret:+.2f}%)")
            print(f"  Alpha: {alpha:+.2f}%")

            if alpha > 0:
                print(f"  ✅ Bat BTC de {alpha:+.2f}%")
            elif alpha == 0:
                print(f"  ⚠️  Égal à BTC")
            else:
                print(f"  ❌ Pire que BTC de {alpha:.2f}%")

    print()

    # Score global
    print("🏆 SCORE GLOBAL")
    print("-" * 100)

    objectives_met = 0
    total_objectives = 3

    # Check objective 1: Sortino >0.5
    if avg_sortino > 0.5:
        objectives_met += 1
        print("✅ Objectif 1 (Sortino >0.5): ATTEINT")
    else:
        print(f"❌ Objectif 1 (Sortino >0.5): Non atteint ({avg_sortino:.2f})")

    # Check objective 2: Return >118%
    if avg_return > target_return:
        objectives_met += 1
        print(f"✅ Objectif 2 (Return >118%): ATTEINT")
    else:
        print(f"❌ Objectif 2 (Return >118%): Non atteint ({avg_return:.2f}%)")

    # Check objective 3: Alpha >+10%
    if avg_alpha > target_alpha:
        objectives_met += 1
        print(f"✅ Objectif 3 (Alpha >+10%): ATTEINT")
    else:
        print(f"❌ Objectif 3 (Alpha >+10%): Non atteint ({avg_alpha:+.2f}%)")

    print()
    print(f"Score: {objectives_met}/{total_objectives} objectifs atteints")

    if objectives_met == 3:
        print("🎉 TOUS LES OBJECTIFS ATTEINTS!")
    elif objectives_met == 2:
        print("🎊 2/3 objectifs atteints - Très proche!")
    elif objectives_met == 1:
        print("⚠️  1/3 objectif atteint - Besoin d'amélioration")
    else:
        print("❌ Aucun objectif atteint - Besoin de refonte")

    print()
    print("=" * 100)


def main():
    print("=" * 100)
    print("ANALYSE DES 3 OBJECTIFS")
    print("=" * 100)
    print()

    # Try to load V3 results
    try:
        print("Chargement des résultats V3...")
        results_v3 = load_results('optimization_results/best_hyperparameters_v3.json')
        analyze_3_objectives(results_v3, "RÉSULTATS OPTIMISATION V3 (30k timesteps)")
        print()
    except FileNotFoundError:
        print("⚠️  Résultats V3 non trouvés (optimization_results/best_hyperparameters_v3.json)")
        print()

    # Try to load multi-objective results
    try:
        print("Chargement des résultats multi-objectifs...")
        results_multi = load_results('optimization_results/best_hyperparameters_v3_multi_obj.json')
        analyze_3_objectives(results_multi, "RÉSULTATS OPTIMISATION MULTI-OBJECTIFS (30k timesteps)")
        print()
    except FileNotFoundError:
        print("⚠️  Résultats multi-objectifs non trouvés")
        print()

    # Try to load final ensemble results
    try:
        print("Chargement des résultats ensemble V3...")
        results_ensemble = load_results('results/final_ensemble_v3_results.json')
        analyze_3_objectives(results_ensemble, "RÉSULTATS ENSEMBLE FINAL V3 (150k timesteps)")
        print()
    except FileNotFoundError:
        print("⚠️  Résultats ensemble V3 non trouvés")
        print()

    # Compare V2 vs V3
    try:
        print("\n" + "=" * 100)
        print("COMPARAISON V2 vs V3")
        print("=" * 100)
        print()

        results_v2 = load_results('optimization_results/best_hyperparameters.json')
        results_v3 = load_results('optimization_results/best_hyperparameters_v3.json')

        print("Version V2 (TradingEnvV2):")
        v2_sortino = results_v2['best_trial_metrics']['avg_sortino']
        v2_return = results_v2['best_trial_metrics']['avg_return'] * 100
        print(f"  Sortino: {v2_sortino:.3f}")
        print(f"  Return: {v2_return:.2f}%")

        print("\nVersion V3 (TradingEnvV3 - Aggressive Rewards):")
        v3_sortino = results_v3['best_trial_metrics']['avg_sortino']
        v3_return = results_v3['best_trial_metrics']['avg_return'] * 100
        print(f"  Sortino: {v3_sortino:.3f}")
        print(f"  Return: {v3_return:.2f}%")

        print("\nAmélioration:")
        print(f"  Sortino: {v3_sortino - v2_sortino:+.3f} ({((v3_sortino / v2_sortino - 1) * 100):+.1f}%)")
        print(f"  Return: {v3_return - v2_return:+.2f}%")

        if v3_sortino > v2_sortino and v3_return > v2_return:
            print("\n✅ V3 supérieur à V2 sur les 2 métriques!")
        elif v3_sortino > v2_sortino or v3_return > v2_return:
            print("\n⚠️  V3 meilleur sur certaines métriques")
        else:
            print("\n❌ V3 pas meilleur que V2")

    except FileNotFoundError:
        print("⚠️  Impossible de comparer V2 vs V3 (fichiers manquants)")


if __name__ == '__main__':
    main()
