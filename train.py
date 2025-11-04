"""
Script principal pour entraîner les agents de trading
"""

import argparse
import os
from datetime import datetime, timedelta
import numpy as np

from environment import TradingEnv
from agents import create_agent
from utils import DataLoader


def train_agent(
    symbol: str = 'BTC/USDT',
    algorithm: str = 'PPO',
    timeframe: str = '1h',
    timesteps: int = 100000,
    initial_balance: float = 10000,
    save_path: str = None
):
    """
    Entraîne un agent de trading.

    Args:
        symbol: Paire de trading
        algorithm: Algorithme RL (PPO, A2C, DQN, SAC)
        timeframe: Période des bougies
        timesteps: Nombre de pas d'entraînement
        initial_balance: Balance initiale
        save_path: Chemin pour sauvegarder le modèle
    """
    print("=" * 60)
    print(f"Training {algorithm} agent on {symbol}")
    print("=" * 60)

    # Charger les données
    print("\n1. Loading data...")
    data_loader = DataLoader(exchange_name='binance')

    # Récupérer les données des 90 derniers jours
    since = datetime.now() - timedelta(days=90)
    train_df, test_df = data_loader.prepare_data(
        symbol=symbol,
        timeframe=timeframe,
        since=since,
        limit=5000,
        train_split=0.8
    )

    print(f"   Training samples: {len(train_df)}")
    print(f"   Testing samples: {len(test_df)}")

    # Créer l'environnement d'entraînement
    print("\n2. Creating training environment...")
    train_env = TradingEnv(
        df=train_df,
        initial_balance=initial_balance,
        commission=0.001,
        window_size=10
    )

    # Créer l'agent
    print(f"\n3. Creating {algorithm} agent...")
    agent = create_agent(train_env, algorithm=algorithm)

    # Entraîner
    print(f"\n4. Training for {timesteps} timesteps...")
    agent.train(total_timesteps=timesteps)

    # Évaluer sur les données de test
    print("\n5. Evaluating on test data...")
    test_env = TradingEnv(
        df=test_df,
        initial_balance=initial_balance,
        commission=0.001,
        window_size=10
    )

    eval_results = agent.evaluate(test_env, n_episodes=5)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Mean Reward: {eval_results['mean_reward']:.2f} ± {eval_results['std_reward']:.2f}")
    print(f"Mean Episode Length: {eval_results['mean_length']:.0f}")

    # Obtenir les métriques de l'environnement
    obs, _ = test_env.reset()
    done = False
    while not done:
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        done = terminated or truncated

    metrics = test_env.get_metrics()
    print("\nTRADING METRICS")
    print("-" * 60)
    print(f"Total Return: {metrics['total_return'] * 100:.2f}%")
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    print(f"Max Drawdown: {metrics['max_drawdown'] * 100:.2f}%")
    print(f"Final Net Worth: ${metrics['final_net_worth']:.2f}")
    print(f"Total Trades: {metrics['total_trades']}")
    print("=" * 60)

    # Sauvegarder le modèle
    if save_path is None:
        os.makedirs('models', exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_path = f"models/{algorithm}_{symbol.replace('/', '_')}_{timestamp}"

    agent.save(save_path)
    print(f"\nModel saved to: {save_path}")

    return agent, metrics


def main():
    parser = argparse.ArgumentParser(description='Train a reinforcement learning trading agent')

    parser.add_argument('--symbol', type=str, default='BTC/USDT',
                        help='Trading pair (e.g., BTC/USDT)')
    parser.add_argument('--algorithm', type=str, default='PPO',
                        choices=['PPO', 'A2C', 'DQN', 'SAC'],
                        help='RL algorithm to use')
    parser.add_argument('--timeframe', type=str, default='1h',
                        help='Candle timeframe (e.g., 1h, 4h, 1d)')
    parser.add_argument('--timesteps', type=int, default=100000,
                        help='Number of training timesteps')
    parser.add_argument('--balance', type=float, default=10000,
                        help='Initial balance')
    parser.add_argument('--save-path', type=str, default=None,
                        help='Path to save the trained model')

    args = parser.parse_args()

    train_agent(
        symbol=args.symbol,
        algorithm=args.algorithm,
        timeframe=args.timeframe,
        timesteps=args.timesteps,
        initial_balance=args.balance,
        save_path=args.save_path
    )


if __name__ == '__main__':
    main()
