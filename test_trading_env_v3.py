"""
Phase 4: Test TradingEnvV3 with quick training run
Validate that aggressive reward function encourages trading
"""

import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from environment import TradingEnvV3
from utils.data_loader import DataLoader
from backtesting import Backtester


def test_env_basic():
    """Test basic environment functionality."""
    print("=" * 100)
    print("TEST 1: Validation basique de TradingEnvV3")
    print("=" * 100)

    # Load data
    df_range_raw = pd.read_csv('data/market_periods/btc_range_market.csv', index_col=0, parse_dates=True)
    data_loader = DataLoader()
    df_range = data_loader.add_technical_indicators(df_range_raw)

    # Create environment
    env = TradingEnvV3(
        df=df_range,
        initial_balance=10000,
        commission=0.001,
        window_size=10,
        max_hold_steps=20,
        min_position_size=0.3
    )

    print(f"✓ Environment créé")
    print(f"  Observation space: {env.observation_space.shape}")
    print(f"  Action space: {env.action_space.n}")
    print(f"  Episodes: {len(df_range) - env.window_size}")

    # Test reset
    obs, info = env.reset()
    print(f"\n✓ Reset OK")
    print(f"  Observation shape: {obs.shape}")

    # Test random actions
    print(f"\nTest 10 actions aléatoires:")
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)

        action_name = ['HOLD', 'BUY', 'SELL'][action]
        print(f"  Step {i+1}: {action_name} → Reward: {reward:+.4f}, Net Worth: ${info['net_worth']:.2f}")

        if done:
            break

    print("\n✓ Environment fonctionne correctement!")
    return True


def quick_training_test():
    """Quick training test to see if agent learns to trade."""
    print("\n" + "=" * 100)
    print("TEST 2: Entraînement rapide (30k timesteps)")
    print("=" * 100)

    # Load Range market (easiest for testing)
    df_range_raw = pd.read_csv('data/market_periods/btc_range_market.csv', index_col=0, parse_dates=True)
    data_loader = DataLoader()
    df_range = data_loader.add_technical_indicators(df_range_raw)

    # Split train/test
    split_idx = int(len(df_range) * 0.8)
    train_df = df_range.iloc[:split_idx]
    test_df = df_range.iloc[split_idx:]

    print(f"Train data: {len(train_df)} candles")
    print(f"Test data: {len(test_df)} candles")

    # Create training environment
    def make_env():
        return TradingEnvV3(
            df=train_df,
            initial_balance=10000,
            commission=0.001,
            window_size=10,
            max_hold_steps=20,
            min_position_size=0.3
        )

    env = DummyVecEnv([make_env])

    # Train agent
    print("\nEntraînement en cours...")
    model = PPO(
        'MlpPolicy',
        env,
        learning_rate=5.6e-5,
        n_steps=512,
        batch_size=128,
        n_epochs=15,
        gamma=0.902,
        gae_lambda=0.987,
        ent_coef=0.083,
        vf_coef=0.291,
        max_grad_norm=1.15,
        clip_range=0.155,
        verbose=1
    )

    model.learn(total_timesteps=30000)
    print("✓ Entraînement terminé!")

    # Test agent
    print("\n" + "-" * 100)
    print("ÉVALUATION sur données de test")
    print("-" * 100)

    test_env = TradingEnvV3(
        df=test_df,
        initial_balance=10000,
        commission=0.001,
        window_size=10,
        max_hold_steps=20,
        min_position_size=0.3
    )

    obs, info = test_env.reset()
    done = False
    actions_taken = {'HOLD': 0, 'BUY': 0, 'SELL': 0}

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        action_int = int(action)
        obs, reward, done, truncated, info = test_env.step(action_int)

        action_name = ['HOLD', 'BUY', 'SELL'][action_int]
        actions_taken[action_name] += 1

    # Get metrics
    metrics = test_env.get_metrics()

    print(f"\n📊 RÉSULTATS:")
    print(f"  Final Net Worth: ${metrics['final_net_worth']:.2f}")
    print(f"  Total Return: {metrics['total_return']*100:.2f}%")
    print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    print(f"  Sortino Ratio: {metrics['sortino_ratio']:.2f}")
    print(f"  Max Drawdown: {metrics['max_drawdown']*100:.2f}%")
    print(f"  Total Trades: {metrics['total_trades']}")
    print(f"  Profitable Trades: {metrics['profitable_trades']}")
    print(f"  Win Rate: {metrics['win_rate']*100:.1f}%")

    print(f"\n📈 ACTIONS PRISES:")
    total_actions = sum(actions_taken.values())
    for action_name, count in actions_taken.items():
        pct = (count / total_actions) * 100
        print(f"  {action_name}: {count} ({pct:.1f}%)")

    # Compare with BTC buy & hold
    btc_return = (test_df.iloc[-1]['close'] - test_df.iloc[0]['close']) / test_df.iloc[0]['close']
    agent_return = metrics['total_return']
    alpha = (agent_return - btc_return) * 100

    print(f"\n🎯 COMPARAISON avec BTC:")
    print(f"  BTC Buy & Hold: {btc_return*100:.2f}%")
    print(f"  Agent Return: {agent_return*100:.2f}%")
    print(f"  Alpha: {alpha:+.2f}%")

    # Check if agent is trading
    if metrics['total_trades'] == 0:
        print("\n⚠️  PROBLÈME: Agent ne fait aucun trade (trop conservateur)")
        return False
    elif metrics['total_trades'] < 5:
        print("\n⚠️  AVERTISSEMENT: Peu de trades, agent encore conservateur")
        return False
    else:
        print(f"\n✅ Agent fait {metrics['total_trades']} trades - Reward function fonctionne!")
        return True


def main():
    print("=" * 100)
    print("PHASE 4: TEST DE TradingEnvV3 (Reward Function Agressive)")
    print("=" * 100)
    print()

    # Test 1: Basic functionality
    if not test_env_basic():
        print("\n❌ Test basique échoué!")
        return

    # Test 2: Quick training
    if not quick_training_test():
        print("\n⚠️  Agent encore trop conservateur. Besoin d'ajuster reward function.")
    else:
        print("\n✅ TradingEnvV3 validé! Prêt pour optimisation complète.")

    print("\n" + "=" * 100)
    print("TESTS TERMINÉS")
    print("=" * 100)
    print()


if __name__ == '__main__':
    main()
