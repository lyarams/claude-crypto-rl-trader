"""
Phase 4: Entraîner 5 agents avec les meilleurs hyperparamètres V3
Utilise TradingEnvV3 avec reward function agressive
"""

import os
import json
import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from environment import TradingEnvV3
from utils.data_loader import DataLoader
from backtesting import Backtester


def load_best_hyperparameters():
    """Charge les meilleurs hyperparamètres depuis Optuna V3."""
    with open('optimization_results/best_hyperparameters_v3.json', 'r') as f:
        results = json.load(f)
    return results['best_params']


def train_agent(agent_id: int, params: dict, seed: int):
    """
    Entraîne un agent avec les hyperparamètres optimisés.

    Args:
        agent_id: Numéro de l'agent (1-5)
        params: Dictionnaire d'hyperparamètres
        seed: Random seed pour reproductibilité

    Returns:
        Path vers le modèle sauvegardé
    """
    print(f"\n{'='*100}")
    print(f"ENTRAÎNEMENT AGENT {agent_id} (seed={seed})")
    print(f"{'='*100}")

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
        return df.iloc[:split_idx], df.iloc[split_idx:]

    train_bull, _ = split_data(df_bull)
    train_bear, _ = split_data(df_bear)
    train_range, _ = split_data(df_range)

    # Combine all training data
    combined_train = pd.concat([train_bull, train_bear, train_range])

    print(f"Données d'entraînement: {len(combined_train)} candles")

    # Create environment
    def make_env():
        return TradingEnvV3(
            df=combined_train,
            initial_balance=10000,
            commission=0.001,
            window_size=params['window_size'],
            max_hold_steps=params['max_hold_steps'],
            min_position_size=params['min_position_size']
        )

    env = DummyVecEnv([make_env])

    # Create model
    model = PPO(
        'MlpPolicy',
        env,
        learning_rate=params['learning_rate'],
        n_steps=params['n_steps'],
        batch_size=params['batch_size'],
        n_epochs=params['n_epochs'],
        gamma=params['gamma'],
        gae_lambda=params['gae_lambda'],
        ent_coef=params['ent_coef'],
        vf_coef=params['vf_coef'],
        max_grad_norm=params['max_grad_norm'],
        clip_range=params['clip_range'],
        seed=seed,
        verbose=1
    )

    # Train
    print(f"\nEntraînement en cours (150,000 timesteps)...")
    model.learn(total_timesteps=150000)

    # Save model
    os.makedirs('models/optimized_v3', exist_ok=True)
    model_path = f'models/optimized_v3/optimized_agent_v3_{agent_id}_seed{seed}.zip'
    model.save(model_path)
    print(f"\n✓ Modèle sauvegardé: {model_path}")

    return model_path


def evaluate_agent(model_path: str, params: dict, agent_id: int):
    """
    Évalue un agent sur Bull/Bear/Range markets.

    Args:
        model_path: Path vers le modèle
        params: Hyperparamètres
        agent_id: Numéro de l'agent

    Returns:
        Dict avec les résultats
    """
    print(f"\n{'-'*100}")
    print(f"ÉVALUATION AGENT {agent_id}")
    print(f"{'-'*100}")

    # Load data
    df_bull_raw = pd.read_csv('data/market_periods/btc_bull_market.csv', index_col=0, parse_dates=True)
    df_bear_raw = pd.read_csv('data/market_periods/btc_bear_market.csv', index_col=0, parse_dates=True)
    df_range_raw = pd.read_csv('data/market_periods/btc_range_market.csv', index_col=0, parse_dates=True)

    data_loader = DataLoader()
    df_bull = data_loader.add_technical_indicators(df_bull_raw)
    df_bear = data_loader.add_technical_indicators(df_bear_raw)
    df_range = data_loader.add_technical_indicators(df_range_raw)

    # Split train/test
    def split_data(df):
        split_idx = int(len(df) * 0.8)
        return df.iloc[split_idx:]

    test_bull = split_data(df_bull)
    test_bear = split_data(df_bear)
    test_range = split_data(df_range)

    # Load model
    # Create dummy env first
    dummy_env = TradingEnvV3(
        df=test_range,
        initial_balance=10000,
        commission=0.001,
        window_size=params['window_size'],
        max_hold_steps=params['max_hold_steps'],
        min_position_size=params['min_position_size']
    )

    model = PPO.load(model_path)

    results = {}

    for market_name, df_test in [
        ('BULL', test_bull),
        ('BEAR', test_bear),
        ('RANGE', test_range)
    ]:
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
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = test_env.step(int(action))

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
            'alpha_pct': alpha
        }

        print(f"\n{market_name} Market:")
        print(f"  Return: {results[market_name]['return_pct']:.2f}%")
        print(f"  Sortino: {results[market_name]['sortino']:.2f}")
        print(f"  Win Rate: {results[market_name]['win_rate_pct']:.1f}%")
        print(f"  Trades: {results[market_name]['total_trades']}")
        print(f"  Alpha: {results[market_name]['alpha_pct']:+.2f}%")

    # Calculate averages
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
    print(f"  Sortino: {results['AVERAGE']['sortino']:.2f}")
    print(f"  Win Rate: {results['AVERAGE']['win_rate_pct']:.1f}%")
    print(f"  Total Trades: {results['AVERAGE']['total_trades']}")
    print(f"  Alpha: {results['AVERAGE']['alpha_pct']:+.2f}%")
    print(f"{'='*50}")

    return results


def main():
    print("=" * 100)
    print("PHASE 4: ENTRAÎNEMENT DES AGENTS OPTIMISÉS V3")
    print("=" * 100)
    print()

    # Load best hyperparameters
    print("Chargement des meilleurs hyperparamètres...")
    try:
        params = load_best_hyperparameters()
        print("✓ Hyperparamètres chargés")
    except FileNotFoundError:
        print("\n⚠️  Fichier best_hyperparameters_v3.json non trouvé!")
        print("   Lancez d'abord: python optimize_hyperparameters_v3.py")
        return

    print("\nHyperparamètres:")
    for key, value in params.items():
        print(f"  {key}: {value}")

    # Train 5 agents with different seeds
    n_agents = 5
    seeds = [42, 1042, 2042, 3042, 4042]

    agent_results = []

    for i in range(n_agents):
        agent_id = i + 1
        seed = seeds[i]

        # Train agent
        model_path = train_agent(agent_id, params, seed)

        # Evaluate agent
        results = evaluate_agent(model_path, params, agent_id)

        agent_results.append({
            'agent': f'Agent_{agent_id}',
            'seed': seed,
            'model_path': model_path,
            'avg_return': results['AVERAGE']['return_pct'],
            'avg_sortino': results['AVERAGE']['sortino'],
            'avg_win_rate': results['AVERAGE']['win_rate_pct'],
            'avg_trades': results['AVERAGE']['total_trades'],
            'avg_alpha': results['AVERAGE']['alpha_pct'],
            'bull_return': results['BULL']['return_pct'],
            'bull_sortino': results['BULL']['sortino'],
            'bear_return': results['BEAR']['return_pct'],
            'bear_sortino': results['BEAR']['sortino'],
            'range_return': results['RANGE']['return_pct'],
            'range_sortino': results['RANGE']['sortino']
        })

    # Summary
    print("\n" + "=" * 100)
    print("RÉSUMÉ DES 5 AGENTS")
    print("=" * 100)

    df_results = pd.DataFrame(agent_results)
    print(df_results[['agent', 'avg_return', 'avg_sortino', 'avg_win_rate', 'avg_trades', 'avg_alpha']].to_string(index=False))

    # Save results
    os.makedirs('results', exist_ok=True)
    df_results.to_csv('results/optimized_agents_v3_performance.csv', index=False)
    print(f"\n✓ Résultats sauvegardés: results/optimized_agents_v3_performance.csv")

    # Find best agent
    best_agent_idx = df_results['avg_sortino'].idxmax()
    best_agent = df_results.iloc[best_agent_idx]

    print("\n" + "=" * 100)
    print("🏆 MEILLEUR AGENT")
    print("=" * 100)
    print(f"Agent: {best_agent['agent']}")
    print(f"Avg Return: {best_agent['avg_return']:.2f}%")
    print(f"Avg Sortino: {best_agent['avg_sortino']:.2f}")
    print(f"Avg Win Rate: {best_agent['avg_win_rate']:.1f}%")
    print(f"Avg Trades: {best_agent['avg_trades']:.0f}")
    print(f"Avg Alpha: {best_agent['avg_alpha']:+.2f}%")

    print("\n" + "=" * 100)
    print("PROCHAINE ÉTAPE: python create_final_ensemble_v3.py")
    print("=" * 100)
    print()


if __name__ == '__main__':
    main()
