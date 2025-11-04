"""
Phase 4: Créer l'ensemble final V3 avec les 5 meilleurs agents optimisés
Utilise vote pondéré basé sur Sortino performance
"""

import os
import json
import pandas as pd
import numpy as np
from typing import List, Dict

from environment import TradingEnvV3
from stable_baselines3 import PPO
from utils.data_loader import DataLoader


class FinalEnsembleV3:
    """Ensemble final avec N agents V3 et vote pondéré."""

    def __init__(self, agents: List, weights: np.ndarray, params: dict):
        self.agents = agents
        self.weights = weights
        self.n_agents = len(agents)
        self.params = params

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


def load_optimized_agents_v3(n_agents: int = 5):
    """Charge les N meilleurs agents optimisés V3."""
    # Load hyperparameters
    with open('optimization_results/best_hyperparameters_v3.json', 'r') as f:
        results = json.load(f)
    params = results['best_params']

    # Load dummy data for creating env
    df_range_raw = pd.read_csv('data/market_periods/btc_range_market.csv', index_col=0, parse_dates=True)
    data_loader = DataLoader()
    df_range = data_loader.add_technical_indicators(df_range_raw)

    agents = []
    seeds = [42, 1042, 2042, 3042, 4042]

    for i in range(n_agents):
        model_path = f'models/optimized_v3/optimized_agent_v3_{i+1}_seed{seeds[i]}.zip'

        if not os.path.exists(model_path):
            print(f"⚠️  Agent {i+1} non trouvé: {model_path}")
            continue

        agent = PPO.load(model_path)
        agents.append(agent)
        print(f"✓ Agent {i+1} chargé")

    return agents, params


def load_agent_performances_v3() -> pd.DataFrame:
    """Charge les performances des agents optimisés V3."""
    return pd.read_csv('results/optimized_agents_v3_performance.csv')


def create_weighted_ensemble_v3(agents: List, performances: pd.DataFrame, params: dict):
    """Crée un ensemble avec vote pondéré basé sur Sortino."""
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

    ensemble = FinalEnsembleV3(agents, weights, params)
    return ensemble


def evaluate_ensemble_v3(ensemble, params: dict) -> Dict:
    """Évalue l'ensemble V3 sur les 3 types de marchés."""
    print("\n" + "=" * 100)
    print("ÉVALUATION DE L'ENSEMBLE FINAL V3")
    print("=" * 100)

    # Load data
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

        test_env = TradingEnvV3(
            df=df_test,
            initial_balance=10000,
            commission=0.001,
            window_size=params['window_size'],
            max_hold_steps=params['max_hold_steps'],
            min_position_size=params['min_position_size']
        )

        obs, info = test_env.reset()
        done = False

        while not done:
            action, _ = ensemble.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = test_env.step(action)

        metrics = test_env.get_metrics()

        # Calculate alpha vs BTC
        btc_return = (df_test.iloc[-1]['close'] - df_test.iloc[0]['close']) / df_test.iloc[0]['close']
        agent_return = metrics['total_return']
        alpha = (agent_return - btc_return) * 100

        results[market_name] = {
            'return_pct': metrics['total_return'] * 100,
            'sharpe': metrics['sharpe_ratio'],
            'sortino': metrics['sortino_ratio'],
            'max_dd_pct': metrics['max_drawdown'] * 100,
            'win_rate_pct': metrics['win_rate'] * 100,
            'total_trades': metrics['total_trades'],
            'alpha_pct': alpha,
            'btc_return_pct': btc_return * 100
        }

        print(f"  Return: {results[market_name]['return_pct']:.2f}%")
        print(f"  Sortino: {results[market_name]['sortino']:.2f}")
        print(f"  Win Rate: {results[market_name]['win_rate_pct']:.1f}%")
        print(f"  Trades: {results[market_name]['total_trades']}")
        print(f"  BTC Return: {results[market_name]['btc_return_pct']:.2f}%")
        print(f"  Alpha: {results[market_name]['alpha_pct']:+.2f}%")

    # Calculate averages
    results['AVERAGE'] = {
        'return_pct': np.mean([results[m]['return_pct'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'sharpe': np.mean([results[m]['sharpe'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'sortino': np.mean([results[m]['sortino'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'max_dd_pct': np.mean([results[m]['max_dd_pct'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'win_rate_pct': np.mean([results[m]['win_rate_pct'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'total_trades': sum([results[m]['total_trades'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'alpha_pct': np.mean([results[m]['alpha_pct'] for m in ['BULL', 'BEAR', 'RANGE']]),
        'btc_return_pct': np.mean([results[m]['btc_return_pct'] for m in ['BULL', 'BEAR', 'RANGE']])
    }

    print(f"\n{'='*50}")
    print("MOYENNE (tous marchés):")
    print(f"  Return: {results['AVERAGE']['return_pct']:.2f}%")
    print(f"  Sortino: {results['AVERAGE']['sortino']:.2f}")
    print(f"  Win Rate: {results['AVERAGE']['win_rate_pct']:.1f}%")
    print(f"  Total Trades: {results['AVERAGE']['total_trades']}")
    print(f"  BTC Return: {results['AVERAGE']['btc_return_pct']:.2f}%")
    print(f"  Alpha: {results['AVERAGE']['alpha_pct']:+.2f}%")
    print(f"{'='*50}")

    return results


def main():
    print("=" * 100)
    print("PHASE 4: CRÉATION DE L'ENSEMBLE FINAL V3")
    print("=" * 100)
    print()

    # Load agents
    print("Chargement des agents optimisés V3...")
    try:
        agents, params = load_optimized_agents_v3(n_agents=5)
    except FileNotFoundError:
        print("\n⚠️  Fichier best_hyperparameters_v3.json non trouvé!")
        print("   Lancez d'abord: python optimize_hyperparameters_v3.py")
        return

    if len(agents) == 0:
        print("\n⚠️  Aucun agent optimisé V3 trouvé!")
        print("   Lancez d'abord: python train_optimized_agents_v3.py")
        return

    print(f"\n✓ {len(agents)} agents chargés")

    # Load performances
    print("\nChargement des performances...")
    try:
        performances = load_agent_performances_v3()
        print("✓ Performances chargées")
    except FileNotFoundError:
        print("\n⚠️  Fichier de performances V3 non trouvé!")
        print("   Lancez d'abord: python train_optimized_agents_v3.py")
        return

    # Create ensemble
    print("\nCréation de l'ensemble pondéré...")
    ensemble = create_weighted_ensemble_v3(agents, performances, params)
    print("✓ Ensemble créé")

    # Evaluate ensemble
    ensemble_results = evaluate_ensemble_v3(ensemble, params)

    # Compare with @notadamking
    print("\n" + "=" * 100)
    print("COMPARAISON AVEC @NOTADAMKING")
    print("=" * 100)

    notadamking_return = 118.0  # %
    notadamking_alpha = 10.0  # %

    our_return = ensemble_results['AVERAGE']['return_pct']
    our_alpha = ensemble_results['AVERAGE']['alpha_pct']
    our_sortino = ensemble_results['AVERAGE']['sortino']

    print(f"\n@notadamking:")
    print(f"  Return: {notadamking_return:.2f}%")
    print(f"  Alpha: +{notadamking_alpha:.2f}%")

    print(f"\nNotre Ensemble V3:")
    print(f"  Return: {our_return:.2f}%")
    print(f"  Sortino: {our_sortino:.2f}")
    print(f"  Alpha: {our_alpha:+.2f}%")

    print(f"\nDifférence:")
    print(f"  Return: {our_return - notadamking_return:+.2f}%")
    print(f"  Alpha: {our_alpha - notadamking_alpha:+.2f}%")

    if our_return > notadamking_return and our_alpha > notadamking_alpha:
        print(f"\n🎉 OBJECTIF ATTEINT! Notre agent V3 bat @notadamking!")
        print(f"   Return: +{our_return - notadamking_return:.2f}%")
        print(f"   Alpha: +{our_alpha - notadamking_alpha:.2f}%")
    elif our_return > notadamking_return:
        print(f"\n🎊 Return objectif atteint! (+{our_return - notadamking_return:.2f}%)")
        if our_alpha < notadamking_alpha:
            print(f"   Mais alpha insuffisant ({our_alpha:+.2f}% vs +{notadamking_alpha}%)")
    else:
        gap = notadamking_return - our_return
        print(f"\n⚠️  Il manque encore {gap:.2f}% pour battre @notadamking")
        print(f"   Progression: {(our_return / notadamking_return) * 100:.1f}% de l'objectif")

    # Save results
    os.makedirs('results', exist_ok=True)

    final_results = {
        'ensemble_performance_v3': ensemble_results,
        'comparison_with_notadamking': {
            'notadamking_return': notadamking_return,
            'notadamking_alpha': notadamking_alpha,
            'our_return': our_return,
            'our_sortino': our_sortino,
            'our_alpha': our_alpha,
            'return_difference': our_return - notadamking_return,
            'alpha_difference': our_alpha - notadamking_alpha,
            'objective_achieved': our_return > notadamking_return and our_alpha > notadamking_alpha
        }
    }

    with open('results/final_ensemble_v3_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)

    print("\n✓ Résultats sauvegardés dans: results/final_ensemble_v3_results.json")

    print("\n" + "=" * 100)
    print("PHASE 4 TERMINÉE!")
    print("=" * 100)
    print()


if __name__ == '__main__':
    main()
