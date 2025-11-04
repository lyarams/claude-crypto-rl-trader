"""
Script pour tester l'EnsembleAgent Multi-Marchés
Compare l'ensemble avec les agents individuels sur Bull/Bear/Range
"""

import pandas as pd
import numpy as np
from tabulate import tabulate

from environment import TradingEnv
from agents import RLAgent
from agents.ensemble_agent_multimarket import EnsembleAgentMultiMarket
from backtesting import Backtester
from utils.data_loader import DataLoader


def load_market_data():
    """Charge les 3 types de marchés avec indicateurs techniques."""
    # Charger les données brutes
    df_bull_raw = pd.read_csv('data/market_periods/btc_bull_market.csv', index_col=0, parse_dates=True)
    df_bear_raw = pd.read_csv('data/market_periods/btc_bear_market.csv', index_col=0, parse_dates=True)
    df_range_raw = pd.read_csv('data/market_periods/btc_range_market.csv', index_col=0, parse_dates=True)

    # Ajouter les indicateurs techniques
    data_loader = DataLoader()
    df_bull = data_loader.add_technical_indicators(df_bull_raw)
    df_bear = data_loader.add_technical_indicators(df_bear_raw)
    df_range = data_loader.add_technical_indicators(df_range_raw)

    # Split train/test (80/20)
    def split_data(df):
        split_idx = int(len(df) * 0.8)
        return df.iloc[:split_idx], df.iloc[split_idx:]

    train_bull, test_bull = split_data(df_bull)
    train_bear, test_bear = split_data(df_bear)
    train_range, test_range = split_data(df_range)

    return {
        'BULL': {'train': train_bull, 'test': test_bull},
        'BEAR': {'train': train_bear, 'test': test_bear},
        'RANGE': {'train': train_range, 'test': test_range}
    }


def test_agent_on_market(agent, df_test, market_name, agent_name, initial_balance=10000):
    """Teste un agent sur un marché."""
    test_env = TradingEnv(
        df=df_test,
        initial_balance=initial_balance,
        commission=0.001,
        window_size=10
    )

    backtester = Backtester(agent, test_env, initial_balance)
    results = backtester.run(deterministic=True)

    comparison = backtester.compare_with_buy_hold(df_test)

    return {
        'Agent': agent_name,
        'Market': market_name,
        'Return (%)': results['total_return_pct'],
        'Sharpe': results['sharpe_ratio'],
        'Sortino': results['sortino_ratio'],
        'Max DD (%)': results['max_drawdown_pct'],
        'Win Rate (%)': results['win_rate_pct'],
        'Trades': results['total_trades'],
        'Alpha (%)': comparison['alpha_pct']
    }


def main():
    print("=" * 100)
    print("TEST DE L'ENSEMBLE MULTI-MARCHÉS")
    print("=" * 100)
    print()

    # Charger les données
    print("Chargement des données...")
    market_data = load_market_data()
    print(f"✓ Données chargées:")
    print(f"  - Bull:  {len(market_data['BULL']['test'])} échantillons test")
    print(f"  - Bear:  {len(market_data['BEAR']['test'])} échantillons test")
    print(f"  - Range: {len(market_data['RANGE']['test'])} échantillons test")
    print()

    # Charger les 3 agents spécialisés
    print("Chargement des agents spécialisés...")

    # Dummy env pour charger les agents (sera remplacé par les vrais envs)
    # Les agents spécialisés ont été entraînés avec TradingEnv et window_size=10
    dummy_env = TradingEnv(
        df=market_data['BULL']['test'],
        initial_balance=10000,
        commission=0.001,
        window_size=10
    )

    agent_bull = RLAgent(env=dummy_env, algorithm='PPO', verbose=0)
    agent_bull.load('models/agent_bull_specialist.zip')

    agent_bear = RLAgent(env=dummy_env, algorithm='PPO', verbose=0)
    agent_bear.load('models/agent_bear_specialist.zip')

    agent_range = RLAgent(env=dummy_env, algorithm='PPO', verbose=0)
    agent_range.load('models/agent_range_specialist.zip')

    print("✓ Agents spécialisés chargés")
    print()

    # Créer l'ensemble
    print("Création de l'EnsembleAgent...")
    ensemble_majority = EnsembleAgentMultiMarket(
        agent_bull=agent_bull,
        agent_bear=agent_bear,
        agent_range=agent_range,
        voting_method='majority'
    )

    ensemble_weighted = EnsembleAgentMultiMarket(
        agent_bull=agent_bull,
        agent_bear=agent_bear,
        agent_range=agent_range,
        voting_method='weighted'
    )

    print("✓ 2 ensembles créés (majority, weighted)")
    print()

    # Tester tous les agents sur tous les marchés
    print("=" * 100)
    print("BACKTESTING SUR LES 3 TYPES DE MARCHÉS")
    print("=" * 100)
    print()

    results = []

    for market_name, data in market_data.items():
        print(f"\n{'='*100}")
        print(f"MARCHÉ: {market_name}")
        print('='*100)

        df_test = data['test']

        # Test agent Bull
        print(f"  Testing Bull Agent...")
        result = test_agent_on_market(agent_bull, df_test, market_name, 'Bull Specialist', 10000)
        results.append(result)
        print(f"    Return: {result['Return (%)']:.2f}%, Sharpe: {result['Sharpe']:.2f}, Trades: {result['Trades']}")

        # Test agent Bear
        print(f"  Testing Bear Agent...")
        result = test_agent_on_market(agent_bear, df_test, market_name, 'Bear Specialist', 10000)
        results.append(result)
        print(f"    Return: {result['Return (%)']:.2f}%, Sharpe: {result['Sharpe']:.2f}, Trades: {result['Trades']}")

        # Test agent Range
        print(f"  Testing Range Agent...")
        result = test_agent_on_market(agent_range, df_test, market_name, 'Range Specialist', 10000)
        results.append(result)
        print(f"    Return: {result['Return (%)']:.2f}%, Sharpe: {result['Sharpe']:.2f}, Trades: {result['Trades']}")

        # Test ensemble majority
        print(f"  Testing Ensemble (Majority)...")
        result = test_agent_on_market(ensemble_majority, df_test, market_name, 'Ensemble (Majority)', 10000)
        results.append(result)
        print(f"    Return: {result['Return (%)']:.2f}%, Sharpe: {result['Sharpe']:.2f}, Trades: {result['Trades']}")

        # Test ensemble weighted
        print(f"  Testing Ensemble (Weighted)...")
        result = test_agent_on_market(ensemble_weighted, df_test, market_name, 'Ensemble (Weighted)', 10000)
        results.append(result)
        print(f"    Return: {result['Return (%)']:.2f}%, Sharpe: {result['Sharpe']:.2f}, Trades: {result['Trades']}")

    # Afficher tableau comparatif complet
    print("\n\n" + "=" * 100)
    print("TABLEAU COMPARATIF COMPLET")
    print("=" * 100)
    print()

    df_results = pd.DataFrame(results)

    print(tabulate(
        df_results,
        headers='keys',
        tablefmt='grid',
        floatfmt='.2f',
        showindex=False
    ))

    # Analyse par type de marché
    print("\n\n" + "=" * 100)
    print("ANALYSE PAR TYPE DE MARCHÉ")
    print("=" * 100)

    for market_name in ['BULL', 'BEAR', 'RANGE']:
        print(f"\n{market_name} MARKET:")
        market_results = df_results[df_results['Market'] == market_name]

        # Trouver le meilleur agent pour ce marché
        best_agent = market_results.loc[market_results['Sharpe'].idxmax()]

        print(f"  🏆 Meilleur agent: {best_agent['Agent']}")
        print(f"     Return: {best_agent['Return (%)']:.2f}%")
        print(f"     Sharpe: {best_agent['Sharpe']:.2f}")
        print(f"     Win Rate: {best_agent['Win Rate (%)']:.2f}%")

        # Comparer avec le spécialiste
        specialist_name = f"{market_name.capitalize()} Specialist"
        specialist_result = market_results[market_results['Agent'] == specialist_name]

        if len(specialist_result) > 0:
            specialist_return = specialist_result.iloc[0]['Return (%)']
            print(f"  📊 Spécialiste {market_name}: {specialist_return:.2f}%")

    # Moyenne par agent (tous marchés confondus)
    print("\n\n" + "=" * 100)
    print("PERFORMANCE MOYENNE (TOUS MARCHÉS CONFONDUS)")
    print("=" * 100)
    print()

    avg_by_agent = df_results.groupby('Agent').agg({
        'Return (%)': 'mean',
        'Sharpe': 'mean',
        'Sortino': 'mean',
        'Max DD (%)': 'mean',
        'Win Rate (%)': 'mean',
        'Trades': 'sum',
        'Alpha (%)': 'mean'
    }).reset_index()

    # Trier par Sharpe moyen
    avg_by_agent = avg_by_agent.sort_values('Sharpe', ascending=False)

    print(tabulate(
        avg_by_agent,
        headers='keys',
        tablefmt='grid',
        floatfmt='.2f',
        showindex=False
    ))

    # Recommandations
    print("\n\n" + "=" * 100)
    print("RECOMMANDATIONS")
    print("=" * 100)
    print()

    best_overall = avg_by_agent.iloc[0]

    print(f"🏆 MEILLEUR AGENT GLOBAL: {best_overall['Agent']}")
    print(f"   Return moyen: {best_overall['Return (%)']:.2f}%")
    print(f"   Sharpe moyen: {best_overall['Sharpe']:.2f}")
    print(f"   Sortino moyen: {best_overall['Sortino']:.2f}")
    print(f"   Win Rate moyen: {best_overall['Win Rate (%)']:.2f}%")
    print(f"   Total trades: {best_overall['Trades']:.0f}")
    print()

    # Vérifier si l'ensemble est meilleur
    ensemble_results = avg_by_agent[avg_by_agent['Agent'].str.contains('Ensemble')]
    specialist_results = avg_by_agent[avg_by_agent['Agent'].str.contains('Specialist')]

    if len(ensemble_results) > 0 and len(specialist_results) > 0:
        best_ensemble = ensemble_results.iloc[0]
        best_specialist = specialist_results.iloc[0]

        print("COMPARAISON ENSEMBLE vs SPÉCIALISTES:")
        print(f"  Meilleur Ensemble:    {best_ensemble['Agent']} - Sharpe: {best_ensemble['Sharpe']:.2f}")
        print(f"  Meilleur Spécialiste: {best_specialist['Agent']} - Sharpe: {best_specialist['Sharpe']:.2f}")

        if best_ensemble['Sharpe'] > best_specialist['Sharpe']:
            print("\n  ✅ L'ENSEMBLE est PLUS ROBUSTE que les spécialistes individuels!")
            improvement = ((best_ensemble['Sharpe'] - best_specialist['Sharpe']) / abs(best_specialist['Sharpe']) * 100)
            print(f"     Amélioration: +{improvement:.1f}%")
        else:
            print("\n  ⚠️  Les spécialistes individuels sont encore meilleurs.")
            print("     L'ensemble nécessite plus d'optimisation (Phase 2).")

    # Statistiques de vote (si disponible)
    print("\n\n" + "=" * 100)
    print("STATISTIQUES DE VOTE")
    print("=" * 100)
    print()

    vote_stats_majority = ensemble_majority.get_vote_statistics()
    vote_stats_weighted = ensemble_weighted.get_vote_statistics()

    if vote_stats_majority:
        print("Ensemble (Majority):")
        print(f"  Total predictions: {vote_stats_majority['total_predictions']}")
        print(f"  Accords avec vote final:")
        for agent, pct in vote_stats_majority['agreement_percentages'].items():
            print(f"    {agent}: {pct:.1f}%")

    print()

    if vote_stats_weighted:
        print("Ensemble (Weighted):")
        print(f"  Total predictions: {vote_stats_weighted['total_predictions']}")
        print(f"  Accords avec vote final:")
        for agent, pct in vote_stats_weighted['agreement_percentages'].items():
            print(f"    {agent}: {pct:.1f}%")
        print(f"  Poids actuels: {vote_stats_weighted['current_weights']}")

    # Sauvegarder les résultats
    print("\n\n" + "=" * 100)

    df_results.to_csv('results/ensemble_comparison_multimarket.csv', index=False)
    avg_by_agent.to_csv('results/ensemble_avg_performance.csv', index=False)

    print("✓ Résultats sauvegardés:")
    print("  - results/ensemble_comparison_multimarket.csv")
    print("  - results/ensemble_avg_performance.csv")

    print("\n" + "=" * 100)
    print("PHASE 1.3 TERMINÉE!")
    print("=" * 100)
    print()
    print("Prochaine étape: Phase 2 - Optimisation Optuna (200 trials)")
    print()

    return df_results, avg_by_agent


if __name__ == '__main__':
    main()
