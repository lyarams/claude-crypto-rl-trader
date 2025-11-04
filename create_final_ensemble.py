"""
Phase 3: Créer l'ensemble final avec les 5 meilleurs agents optimisés
Utilise un vote pondéré basé sur les performances historiques
"""

import os
import json
import pandas as pd
import numpy as np
from typing import List, Dict

from environment import TradingEnv
from agents import RLAgent
from agents.ensemble_agent_multimarket import EnsembleAgentMultiMarket
from backtesting import Backtester
from utils.data_loader import DataLoader


def load_optimized_agents(n_agents: int = 5) -> List[RLAgent]:
    """
    Charge les N meilleurs agents optimisés.

    Args:
        n_agents: Nombre d'agents à charger

    Returns:
        Liste d'agents RLAgent
    """
    # Charger les données pour créer un dummy env
    df_bull_raw = pd.read_csv('data/market_periods/btc_bull_market.csv', index_col=0, parse_dates=True)
    data_loader = DataLoader()
    df_bull = data_loader.add_technical_indicators(df_bull_raw)

    # Charger les hyperparamètres optimisés pour window_size
    with open('optimization_results/best_hyperparameters.json', 'r') as f:
        results = json.load(f)
    window_size = results['best_params'].get('window_size', 10)

    dummy_env = TradingEnv(
        df=df_bull,
        initial_balance=10000,
        commission=0.001,
        window_size=window_size
    )

    agents = []
    for i in range(n_agents):
        model_path = f'models/optimized/optimized_agent_{i+1}_seed{42 + i*1000}.zip'

        if not os.path.exists(model_path):
            print(f"⚠️  Agent {i+1} non trouvé: {model_path}")
            continue

        agent = RLAgent(env=dummy_env, algorithm='PPO', verbose=0)
        agent.load(model_path)
        agents.append(agent)
        print(f"✓ Agent {i+1} chargé")

    return agents


def load_agent_performances() -> pd.DataFrame:
    """Charge les performances des agents optimisés."""
    return pd.read_csv('results/optimized_agents_performance.csv')


def create_weighted_ensemble(agents: List[RLAgent], performances: pd.DataFrame) -> EnsembleAgentMultiMarket:
    """
    Crée un ensemble avec vote pondéré basé sur les performances.

    Args:
        agents: Liste des agents
        performances: DataFrame avec les performances de chaque agent

    Returns:
        EnsembleAgentMultiMarket configuré
    """
    # Calculer les poids basés sur le Sortino moyen
    sortino_scores = performances['avg_sortino'].values

    # Normaliser les poids (softmax avec température)
    temperature = 0.5
    weights = np.exp(sortino_scores / temperature)
    weights = weights / weights.sum()

    print("\nPoids calculés (basés sur Sortino):")
    for i, (agent_name, weight, sortino) in enumerate(zip(
        performances['agent'],
        weights,
        sortino_scores
    )):
        print(f"  {agent_name}: {weight:.3f} (Sortino: {sortino:.3f})")

    # Créer l'ensemble
    # Note: EnsembleAgentMultiMarket était conçu pour 3 agents (bull/bear/range)
    # On va créer une version adaptée pour N agents

    class FinalEnsemble:
        """Ensemble final avec N agents et vote pondéré."""

        def __init__(self, agents: List, weights: np.ndarray):
            self.agents = agents
            self.weights = weights
            self.n_agents = len(agents)

        def predict(self, obs, deterministic=True):
            """Prédiction par vote pondéré."""
            votes = []

            for agent, weight in zip(self.agents, self.weights):
                action, _ = agent.predict(obs, deterministic=deterministic)
                action_int = int(action) if isinstance(action, np.ndarray) else action
                votes.append((action_int, weight))

            # Vote pondéré
            action_scores = {0: 0.0, 1: 0.0, 2: 0.0}  # HOLD, BUY, SELL

            for action, weight in votes:
                action_scores[action] += weight

            # Action avec le plus haut score
            final_action = max(action_scores.items(), key=lambda x: x[1])[0]

            info = {
                'votes': votes,
                'action_scores': action_scores,
                'final_action': final_action
            }

            return final_action, info

    ensemble = FinalEnsemble(agents, weights)
    return ensemble


def evaluate_ensemble(ensemble, window_size: int) -> Dict:
    """
    Évalue l'ensemble sur les 3 types de marchés.

    Args:
        ensemble: Ensemble à évaluer
        window_size: Taille de la fenêtre

    Returns:
        Dictionnaire avec les résultats
    """
    print("\n" + "=" * 100)
    print("ÉVALUATION DE L'ENSEMBLE FINAL")
    print("=" * 100)

    # Charger les données de test
    df_bull_raw = pd.read_csv('data/market_periods/btc_bull_market.csv', index_col=0, parse_dates=True)
    df_bear_raw = pd.read_csv('data/market_periods/btc_bear_market.csv', index_col=0, parse_dates=True)
    df_range_raw = pd.read_csv('data/market_periods/btc_range_market.csv', index_col=0, parse_dates=True)

    data_loader = DataLoader()
    df_bull = data_loader.add_technical_indicators(df_bull_raw)
    df_bear = data_loader.add_technical_indicators(df_bear_raw)
    df_range = data_loader.add_technical_indicators(df_range_raw)

    # Split train/test (80/20)
    def split_data(df):
        split_idx = int(len(df) * 0.8)
        return df.iloc[split_idx:]

    test_bull = split_data(df_bull)
    test_bear = split_data(df_bear)
    test_range = split_data(df_range)

    results = {}

    for market_name, df_test in [
        ('BULL', test_bull),
        ('BEAR', test_bear),
        ('RANGE', test_range)
    ]:
        print(f"\n{market_name} Market:")

        test_env = TradingEnv(
            df=df_test,
            initial_balance=10000,
            commission=0.001,
            window_size=window_size
        )

        backtester = Backtester(ensemble, test_env, initial_balance=10000)
        backtest_results = backtester.run(deterministic=True)
        comparison = backtester.compare_with_buy_hold(df_test)

        results[market_name] = {
            'return_pct': backtest_results['total_return_pct'],
            'sharpe': backtest_results['sharpe_ratio'],
            'sortino': backtest_results['sortino_ratio'],
            'max_dd_pct': backtest_results['max_drawdown_pct'],
            'win_rate_pct': backtest_results['win_rate_pct'],
            'total_trades': backtest_results['total_trades'],
            'alpha_pct': comparison['alpha_pct']
        }

        print(f"  Return: {results[market_name]['return_pct']:.2f}%")
        print(f"  Sharpe: {results[market_name]['sharpe']:.2f}")
        print(f"  Sortino: {results[market_name]['sortino']:.2f}")
        print(f"  Win Rate: {results[market_name]['win_rate_pct']:.1f}%")
        print(f"  Trades: {results[market_name]['total_trades']}")
        print(f"  Alpha: {results[market_name]['alpha_pct']:.2f}%")

    # Calculer les moyennes
    results['AVERAGE'] = {
        'return_pct': np.mean([results[m]['return_pct'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'sharpe': np.mean([results[m]['sharpe'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'sortino': np.mean([results[m]['sortino'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'max_dd_pct': np.mean([results[m]['max_dd_pct'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'win_rate_pct': np.mean([results[m]['win_rate_pct'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'total_trades': sum([results[m]['total_trades'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'alpha_pct': np.mean([results[m]['alpha_pct'] for m in ['BULL', 'BEAR', 'RANGE']])
    }

    print(f"\n{'='*50}")
    print("MOYENNE (tous marchés):")
    print(f"  Return: {results['AVERAGE']['return_pct']:.2f}%")
    print(f"  Sharpe: {results['AVERAGE']['sharpe']:.2f}")
    print(f"  Sortino: {results['AVERAGE']['sortino']:.2f}")
    print(f"  Win Rate: {results['AVERAGE']['win_rate_pct']:.1f}%")
    print(f"  Total Trades: {results['AVERAGE']['total_trades']}")
    print(f"  Alpha: {results['AVERAGE']['alpha_pct']:.2f}%")
    print(f"{'='*50}")

    return results


def main():
    print("=" * 100)
    print("PHASE 3: CRÉATION DE L'ENSEMBLE FINAL")
    print("=" * 100)
    print()

    # Charger les agents optimisés
    print("Chargement des agents optimisés...")
    agents = load_optimized_agents(n_agents=5)

    if len(agents) == 0:
        print("\n⚠️  Aucun agent optimisé trouvé!")
        print("   Lancez d'abord: python train_optimized_agents.py")
        return

    print(f"\n✓ {len(agents)} agents chargés")

    # Charger les performances
    print("\nChargement des performances...")
    try:
        performances = load_agent_performances()
        print("✓ Performances chargées")
    except FileNotFoundError:
        print("\n⚠️  Fichier de performances non trouvé!")
        print("   Lancez d'abord: python train_optimized_agents.py")
        return

    # Créer l'ensemble pondéré
    print("\nCréation de l'ensemble pondéré...")
    ensemble = create_weighted_ensemble(agents, performances)
    print("✓ Ensemble créé")

    # Charger window_size
    with open('optimization_results/best_hyperparameters.json', 'r') as f:
        results = json.load(f)
    window_size = results['best_params'].get('window_size', 10)

    # Évaluer l'ensemble
    ensemble_results = evaluate_ensemble(ensemble, window_size)

    # Comparaison avec @notadamking
    print("\n" + "=" * 100)
    print("COMPARAISON AVEC @NOTADAMKING")
    print("=" * 100)

    notadamking_return = 118.0  # %
    notadamking_alpha = 10.0  # %

    our_return = ensemble_results['AVERAGE']['return_pct']
    our_alpha = ensemble_results['AVERAGE']['alpha_pct']

    print(f"\n@notadamking:")
    print(f"  Return: {notadamking_return:.2f}%")
    print(f"  Alpha: +{notadamking_alpha:.2f}%")

    print(f"\nNotre Ensemble:")
    print(f"  Return: {our_return:.2f}%")
    print(f"  Alpha: {our_alpha:+.2f}%")

    print(f"\nDifférence:")
    print(f"  Return: {our_return - notadamking_return:+.2f}%")
    print(f"  Alpha: {our_alpha - notadamking_alpha:+.2f}%")

    if our_return > notadamking_return:
        print(f"\n🎉 OBJECTIF ATTEINT! Notre agent bat @notadamking de {our_return - notadamking_return:.2f}%!")
    else:
        gap = notadamking_return - our_return
        print(f"\n⚠️  Il manque encore {gap:.2f}% pour battre @notadamking")
        print(f"   Progression: {(our_return / notadamking_return) * 100:.1f}% de l'objectif")

    # Sauvegarder les résultats
    os.makedirs('results', exist_ok=True)

    final_results = {
        'ensemble_performance': ensemble_results,
        'comparison_with_notadamking': {
            'notadamking_return': notadamking_return,
            'notadamking_alpha': notadamking_alpha,
            'our_return': our_return,
            'our_alpha': our_alpha,
            'return_difference': our_return - notadamking_return,
            'alpha_difference': our_alpha - notadamking_alpha,
            'objective_achieved': our_return > notadamking_return
        }
    }

    with open('results/final_ensemble_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)

    print("\n✓ Résultats sauvegardés dans: results/final_ensemble_results.json")

    print("\n" + "=" * 100)
    print("PHASE 3 TERMINÉE!")
    print("=" * 100)
    print()


if __name__ == '__main__':
    main()
