"""
Phase 2.3: Entraîner des agents avec les hyperparamètres optimisés par Optuna
Crée plusieurs agents avec différents seeds pour diversité
"""

import json
import os
import pandas as pd
import numpy as np
from typing import Dict

from environment import TradingEnv
from agents import RLAgent
from backtesting import Backtester
from utils.data_loader import DataLoader


def load_best_hyperparameters(path: str = 'optimization_results/best_hyperparameters.json') -> Dict:
    """Charge les meilleurs hyperparamètres depuis Optuna."""
    with open(path, 'r') as f:
        results = json.load(f)
    return results['best_params']


def load_market_data():
    """Charge les données des 3 types de marchés."""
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

    train_bull, test_bull = split_data(df_bull)
    train_bear, test_bear = split_data(df_bear)
    train_range, test_range = split_data(df_range)

    # Dataset mixte pour entraînement général
    train_mixed = pd.concat([train_bull, train_bear, train_range], ignore_index=True)
    train_mixed = train_mixed.sample(frac=1, random_state=42).reset_index(drop=True)

    return {
        'train_mixed': train_mixed,
        'train_bull': train_bull,
        'train_bear': train_bear,
        'train_range': train_range,
        'test_bull': test_bull,
        'test_bear': test_bear,
        'test_range': test_range
    }


def train_optimized_agent(
    hyperparams: Dict,
    train_df: pd.DataFrame,
    agent_name: str,
    timesteps: int = 100000,
    seed: int = 42
) -> RLAgent:
    """
    Entraîne un agent avec les hyperparamètres optimisés.

    Args:
        hyperparams: Hyperparamètres optimisés par Optuna
        train_df: DataFrame d'entraînement
        agent_name: Nom de l'agent pour sauvegarde
        timesteps: Nombre de timesteps d'entraînement
        seed: Random seed pour reproductibilité

    Returns:
        Agent entraîné
    """
    print(f"\n{'='*100}")
    print(f"ENTRAÎNEMENT: {agent_name}")
    print(f"{'='*100}")
    print(f"Timesteps: {timesteps:,}")
    print(f"Seed: {seed}")
    print(f"Train samples: {len(train_df):,}")

    # Créer l'environnement
    window_size = hyperparams.get('window_size', 10)
    env = TradingEnv(
        df=train_df,
        initial_balance=10000,
        commission=0.001,
        window_size=window_size
    )

    # Créer l'agent avec les hyperparamètres optimisés
    agent = RLAgent(
        env=env,
        algorithm='PPO',
        policy='MlpPolicy',
        learning_rate=hyperparams['learning_rate'],
        n_steps=hyperparams['n_steps'],
        batch_size=hyperparams['batch_size'],
        n_epochs=hyperparams['n_epochs'],
        gamma=hyperparams['gamma'],
        gae_lambda=hyperparams['gae_lambda'],
        clip_range=hyperparams['clip_range'],
        ent_coef=hyperparams['ent_coef'],
        vf_coef=hyperparams['vf_coef'],
        max_grad_norm=hyperparams['max_grad_norm'],
        seed=seed,
        verbose=1
    )

    print(f"\nHyperparamètres utilisés:")
    for key, value in hyperparams.items():
        print(f"  {key}: {value}")

    # Entraîner
    print(f"\nDébut de l'entraînement...")
    agent.train(total_timesteps=timesteps)

    # Sauvegarder
    os.makedirs('models/optimized', exist_ok=True)
    save_path = f'models/optimized/{agent_name}_seed{seed}.zip'
    agent.save(save_path)
    print(f"\n✓ Agent sauvegardé: {save_path}")

    return agent


def evaluate_agent(agent: RLAgent, data: Dict, window_size: int, agent_name: str) -> Dict:
    """
    Évalue un agent sur les 3 types de marchés.

    Args:
        agent: Agent à évaluer
        data: Dictionnaire avec les datasets de test
        window_size: Taille de la fenêtre
        agent_name: Nom de l'agent

    Returns:
        Dictionnaire avec les résultats
    """
    print(f"\n{'='*100}")
    print(f"ÉVALUATION: {agent_name}")
    print(f"{'='*100}")

    results = {}

    for market_name, df_test in [
        ('BULL', data['test_bull']),
        ('BEAR', data['test_bear']),
        ('RANGE', data['test_range'])
    ]:
        print(f"\n{market_name} Market:")

        test_env = TradingEnv(
            df=df_test,
            initial_balance=10000,
            commission=0.001,
            window_size=window_size
        )

        backtester = Backtester(agent, test_env, initial_balance=10000)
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
    print("PHASE 2.3: ENTRAÎNEMENT DES AGENTS OPTIMISÉS")
    print("=" * 100)
    print()

    # Charger les meilleurs hyperparamètres
    print("Chargement des hyperparamètres optimisés...")
    try:
        best_params = load_best_hyperparameters()
        print("✓ Hyperparamètres chargés depuis Optuna")
        print()
        for key, value in best_params.items():
            print(f"  {key}: {value}")
    except FileNotFoundError:
        print("⚠️  Fichier best_hyperparameters.json non trouvé!")
        print("   Utilisation des hyperparamètres par défaut...")
        best_params = {
            'learning_rate': 3e-4,
            'n_steps': 2048,
            'batch_size': 64,
            'n_epochs': 10,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_range': 0.2,
            'ent_coef': 0.01,
            'vf_coef': 0.5,
            'max_grad_norm': 0.5,
            'window_size': 10
        }

    print()

    # Charger les données
    print("Chargement des données de marché...")
    data = load_market_data()
    print(f"✓ Données chargées")
    print(f"  Train mixed: {len(data['train_mixed']):,} samples")
    print(f"  Test bull: {len(data['test_bull']):,} samples")
    print(f"  Test bear: {len(data['test_bear']):,} samples")
    print(f"  Test range: {len(data['test_range']):,} samples")
    print()

    # Entraîner plusieurs agents avec différents seeds
    n_agents = 5
    timesteps = 150000  # Plus de timesteps que pendant l'optimisation

    all_results = []

    for i in range(n_agents):
        seed = 42 + i * 1000

        # Entraîner l'agent
        agent = train_optimized_agent(
            hyperparams=best_params,
            train_df=data['train_mixed'],
            agent_name=f'optimized_agent_{i+1}',
            timesteps=timesteps,
            seed=seed
        )

        # Évaluer l'agent
        results = evaluate_agent(
            agent=agent,
            data=data,
            window_size=best_params['window_size'],
            agent_name=f'Optimized Agent {i+1}'
        )

        results['agent_name'] = f'Optimized Agent {i+1}'
        results['seed'] = seed
        all_results.append(results)

    # Sauvegarder tous les résultats
    print("\n" + "=" * 100)
    print("RÉSUMÉ DE TOUS LES AGENTS")
    print("=" * 100)
    print()

    for i, results in enumerate(all_results):
        print(f"\nAgent {i+1} (seed={results['seed']}):")
        print(f"  Return moyen: {results['AVERAGE']['return_pct']:.2f}%")
        print(f"  Sharpe moyen: {results['AVERAGE']['sharpe']:.2f}")
        print(f"  Sortino moyen: {results['AVERAGE']['sortino']:.2f}")
        print(f"  Win Rate moyen: {results['AVERAGE']['win_rate_pct']:.1f}%")
        print(f"  Alpha moyen: {results['AVERAGE']['alpha_pct']:.2f}%")

    # Trouver le meilleur agent
    best_agent_idx = np.argmax([r['AVERAGE']['sortino'] for r in all_results])
    best_agent = all_results[best_agent_idx]

    print("\n" + "=" * 100)
    print("🏆 MEILLEUR AGENT")
    print("=" * 100)
    print(f"\nAgent: {best_agent['agent_name']} (seed={best_agent['seed']})")
    print(f"  Return moyen: {best_agent['AVERAGE']['return_pct']:.2f}%")
    print(f"  Sharpe moyen: {best_agent['AVERAGE']['sharpe']:.2f}")
    print(f"  Sortino moyen: {best_agent['AVERAGE']['sortino']:.2f}")
    print(f"  Win Rate moyen: {best_agent['AVERAGE']['win_rate_pct']:.1f}%")
    print(f"  Alpha moyen: {best_agent['AVERAGE']['alpha_pct']:.2f}%")
    print()

    # Sauvegarder les résultats
    os.makedirs('results', exist_ok=True)
    results_df = pd.DataFrame([
        {
            'agent': r['agent_name'],
            'seed': r['seed'],
            'avg_return': r['AVERAGE']['return_pct'],
            'avg_sharpe': r['AVERAGE']['sharpe'],
            'avg_sortino': r['AVERAGE']['sortino'],
            'avg_win_rate': r['AVERAGE']['win_rate_pct'],
            'avg_alpha': r['AVERAGE']['alpha_pct'],
            'bull_return': r['BULL']['return_pct'],
            'bear_return': r['BEAR']['return_pct'],
            'range_return': r['RANGE']['return_pct']
        }
        for r in all_results
    ])
    results_df.to_csv('results/optimized_agents_performance.csv', index=False)

    print("✓ Résultats sauvegardés dans: results/optimized_agents_performance.csv")
    print()
    print("=" * 100)
    print("PHASE 2.3 TERMINÉE!")
    print("=" * 100)
    print("\nProchaine étape: Phase 3 - Créer l'ensemble final avec les 5 meilleurs agents")
    print()


if __name__ == '__main__':
    main()
