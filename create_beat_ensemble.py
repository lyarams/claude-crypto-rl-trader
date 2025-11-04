"""
Créer l'ensemble final avec les 5 agents Beat Notadamking
Weighted voting basé sur Sortino ratio
"""

import os
import json
import pandas as pd
import numpy as np
from stable_baselines3 import PPO

from environment import TradingEnvV3
from utils.data_loader import DataLoader
from backtesting import Backtester


def load_agent_performance():
    """Charge les performances des agents Beat Notadamking."""
    df = pd.read_csv('results/beat_notadamking_agents_performance.csv')
    avg_results = df[df['Market'] == 'AVERAGE']

    # Create weights based on Sortino ratio
    weights = {}
    total_sortino = avg_results['sortino'].sum()

    for _, row in avg_results.iterrows():
        agent = row['Agent']
        sortino = row['sortino']

        # Weighted by Sortino ratio
        if total_sortino > 0:
            weight = sortino / total_sortino
        else:
            weight = 1.0 / len(avg_results)

        weights[agent] = weight

    return weights, avg_results


class BeatEnsemble:
    """Ensemble de 5 agents Beat Notadamking avec weighted voting."""

    def __init__(self, agent_weights: dict):
        """
        Args:
            agent_weights: Dict {agent_name: weight}
        """
        self.agents = {}
        self.weights = agent_weights

        print("Chargement des agents Beat Notadamking...")
        for agent_name in agent_weights.keys():
            agent_num = agent_name.split('_')[1]
            model_path = f'models/beat_notadamking/agent_{agent_num}.zip'

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Modèle {model_path} introuvable!")

            self.agents[agent_name] = PPO.load(model_path)
            print(f"  ✅ {agent_name} chargé (poids: {agent_weights[agent_name]:.3f})")

    def predict(self, obs):
        """
        Prédit l'action par weighted voting.

        Args:
            obs: Observation

        Returns:
            action, None
        """
        # Get predictions from all agents
        votes = {}

        for agent_name, agent in self.agents.items():
            action, _ = agent.predict(obs, deterministic=True)

            # Convert to int (action is numpy array)
            action_int = int(action)

            # Weighted vote
            weight = self.weights[agent_name]

            if action_int not in votes:
                votes[action_int] = 0
            votes[action_int] += weight

        # Get action with highest weighted vote
        best_action = max(votes.items(), key=lambda x: x[1])[0]

        return best_action, None


def evaluate_ensemble(ensemble, params: dict):
    """Évalue l'ensemble sur les 3 marchés."""
    print("\n" + "="*100)
    print("ÉVALUATION ENSEMBLE BEAT NOTADAMKING")
    print("="*100)

    # Load test data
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
        return df.iloc[:split_idx], df.iloc[split_idx:]

    _, test_bull = split_data(df_bull)
    _, test_bear = split_data(df_bear)
    _, test_range = split_data(df_range)

    markets = {
        'BULL': test_bull,
        'BEAR': test_bear,
        'RANGE': test_range
    }

    results = {}

    for market_name, test_df in markets.items():
        print(f"\n{market_name} Market:")

        # Create test environment
        test_env = TradingEnvV3(
            df=test_df,
            initial_balance=10000,
            commission=0.001,
            window_size=params['window_size'],
            max_hold_steps=params['max_hold_steps'],
            min_position_size=params['min_position_size']
        )

        # Run backtest
        backtester = Backtester(ensemble, test_env)
        metrics = backtester.run()

        # Calculate alpha vs BTC buy & hold
        btc_return = (test_df['close'].iloc[-1] - test_df['close'].iloc[0]) / test_df['close'].iloc[0]
        agent_return = metrics['return_pct'] / 100
        alpha = agent_return - btc_return

        # Display results
        print(f"  Return: {metrics['return_pct']:+.2f}%")
        print(f"  BTC Buy & Hold: {btc_return * 100:+.2f}%")
        print(f"  Alpha: {alpha * 100:+.2f}%")
        print(f"  Sortino Ratio: {metrics['sortino_ratio']:.3f}")
        print(f"  Win Rate: {metrics['win_rate'] * 100:.1f}%")
        print(f"  Total Trades: {metrics['total_trades']}")

        results[market_name] = {
            'return_pct': metrics['return_pct'],
            'btc_return_pct': btc_return * 100,
            'alpha_pct': alpha * 100,
            'sortino': metrics['sortino_ratio'],
            'win_rate': metrics['win_rate'],
            'total_trades': metrics['total_trades']
        }

    # Calculate averages
    avg_return = np.mean([r['return_pct'] for r in results.values()])
    avg_alpha = np.mean([r['alpha_pct'] for r in results.values()])
    avg_sortino = np.mean([r['sortino'] for r in results.values()])
    avg_win_rate = np.mean([r['win_rate'] for r in results.values()])

    print(f"\n{'='*100}")
    print(f"MOYENNES ENSEMBLE:")
    print(f"  Return: {avg_return:+.2f}%")
    print(f"  Alpha: {avg_alpha:+.2f}%")
    print(f"  Sortino: {avg_sortino:.3f}")
    print(f"  Win Rate: {avg_win_rate * 100:.1f}%")

    results['AVERAGE'] = {
        'return_pct': avg_return,
        'alpha_pct': avg_alpha,
        'sortino': avg_sortino,
        'win_rate': avg_win_rate
    }

    return results


def main():
    print("="*100)
    print("CRÉATION ENSEMBLE BEAT NOTADAMKING")
    print("="*100)
    print()

    # Load agent performance and weights
    weights, agent_performance = load_agent_performance()

    print("Poids des agents (basés sur Sortino):")
    for agent, weight in sorted(weights.items()):
        print(f"  {agent}: {weight:.3f}")
    print()

    # Load best hyperparameters
    with open('optimization_results/best_hyperparameters_v3_beat_notadamking.json', 'r') as f:
        results = json.load(f)
    params = results['best_params']

    # Create ensemble
    ensemble = BeatEnsemble(weights)

    # Evaluate ensemble
    ensemble_results = evaluate_ensemble(ensemble, params)

    # Save results
    output = {
        'ensemble_type': 'beat_notadamking_weighted_voting',
        'agent_weights': weights,
        'ensemble_performance': ensemble_results,
        'hyperparameters': params
    }

    os.makedirs('results', exist_ok=True)
    output_file = 'results/final_beat_ensemble_results.json'

    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n{'='*100}")
    print(f"RÉSULTATS SAUVEGARDÉS: {output_file}")
    print(f"{'='*100}")
    print()

    # Compare to @notadamking
    print("="*100)
    print("COMPARAISON FINALE VS @NOTADAMKING")
    print("="*100)
    print()

    avg = ensemble_results['AVERAGE']

    target_return = 118.0
    target_alpha = 10.0
    target_sortino = 1.0

    print(f"Objectifs @notadamking:")
    print(f"  Return: >118%")
    print(f"  Alpha: >+10%")
    print(f"  Sortino: >1.0")
    print()

    print(f"Ensemble Beat Notadamking:")
    print(f"  Return: {avg['return_pct']:+.2f}% {'✅' if avg['return_pct'] > target_return else '❌'}")
    print(f"  Alpha: {avg['alpha_pct']:+.2f}% {'✅' if avg['alpha_pct'] > target_alpha else '❌'}")
    print(f"  Sortino: {avg['sortino']:.3f} {'✅' if avg['sortino'] > target_sortino else '❌'}")
    print()

    objectives_met = sum([
        avg['return_pct'] > target_return,
        avg['alpha_pct'] > target_alpha,
        avg['sortino'] > target_sortino
    ])

    print(f"Score: {objectives_met}/3 objectifs atteints")
    print()

    if objectives_met == 3:
        print("🎉 VICTOIRE! TOUS LES OBJECTIFS ATTEINTS!")
        print("@NOTADAMKING A ÉTÉ BATTU!")
    elif objectives_met == 2:
        print("🎊 2/3 objectifs atteints - Excellent résultat!")
    elif objectives_met == 1:
        print("⚠️  1/3 objectif atteint - Bon début")
    else:
        print("❌ Aucun objectif atteint - Besoin de nouvelles itérations")

    print()

    # Detailed comparison
    print("="*100)
    print("DÉTAILS PAR MARCHÉ")
    print("="*100)
    print()

    for market in ['BULL', 'BEAR', 'RANGE']:
        market_data = ensemble_results[market]
        print(f"{market} Market:")
        print(f"  Return: {market_data['return_pct']:+.2f}% (BTC: {market_data['btc_return_pct']:+.2f}%)")
        print(f"  Alpha: {market_data['alpha_pct']:+.2f}%")
        print(f"  Sortino: {market_data['sortino']:.3f}")
        print(f"  Win Rate: {market_data['win_rate'] * 100:.1f}%")
        print()

    print("="*100)


if __name__ == '__main__':
    main()
