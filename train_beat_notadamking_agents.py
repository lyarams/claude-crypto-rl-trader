"""
Entraîner 5 agents avec les hyperparamètres BEAT NOTADAMKING
Ultra-aggressive hyperparameters optimized to beat @notadamking (118% return, +10% alpha)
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
    """Charge les meilleurs hyperparamètres Beat Notadamking."""
    with open('optimization_results/best_hyperparameters_v3_beat_notadamking.json', 'r') as f:
        results = json.load(f)
    return results['best_params']


def train_agent(agent_id: int, params: dict, seed: int):
    """
    Entraîne un agent avec les hyperparamètres Beat Notadamking.

    Args:
        agent_id: Numéro de l'agent (1-5)
        params: Dictionnaire d'hyperparamètres
        seed: Random seed pour reproductibilité

    Returns:
        Path vers le modèle sauvegardé
    """
    print(f"\n{'='*100}")
    print(f"ENTRAÎNEMENT AGENT BEAT NOTADAMKING {agent_id} (seed={seed})")
    print(f"{'='*100}")
    print(f"Hyperparamètres ultra-agressifs:")
    print(f"  Learning Rate: {params['learning_rate']:.2e}")
    print(f"  Batch Size: {params['batch_size']}")
    print(f"  Entropy Coef: {params['ent_coef']:.3f} (high exploration)")
    print(f"  Max Hold Steps: {params['max_hold_steps']} (ultra-aggressive HOLD penalty)")
    print(f"  Min Position Size: {params['min_position_size']:.1%}")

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

    # Create model with Beat Notadamking hyperparameters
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
        verbose=1,
        seed=seed
    )

    # Train for 150,000 timesteps (like V3 agents)
    total_timesteps = 150_000
    print(f"\nEntraînement: {total_timesteps:,} timesteps...")
    model.learn(total_timesteps=total_timesteps)

    # Save model
    os.makedirs('models/beat_notadamking', exist_ok=True)
    model_path = f'models/beat_notadamking/agent_{agent_id}.zip'
    model.save(model_path)
    print(f"✅ Modèle sauvegardé: {model_path}")

    return model_path


def evaluate_agent(model_path: str, params: dict):
    """Évalue l'agent sur les 3 marchés."""
    print(f"\n{'='*100}")
    print(f"ÉVALUATION: {model_path}")
    print(f"{'='*100}")

    # Load model
    model = PPO.load(model_path)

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
        backtester = Backtester(model, test_env)
        metrics = backtester.run()

        # Calculate alpha vs BTC buy & hold
        btc_return = (test_df['close'].iloc[-1] - test_df['close'].iloc[0]) / test_df['close'].iloc[0]
        agent_return = metrics['total_return']
        alpha = agent_return - btc_return

        # Display results
        print(f"  Return: {metrics['total_return_pct']:+.2f}%")
        print(f"  BTC Buy & Hold: {btc_return * 100:+.2f}%")
        print(f"  Alpha: {alpha * 100:+.2f}%")
        print(f"  Sortino Ratio: {metrics['sortino_ratio']:.3f}")
        print(f"  Win Rate: {metrics['win_rate'] * 100:.1f}%")
        print(f"  Total Trades: {metrics['total_trades']}")

        results[market_name] = {
            'return_pct': metrics['total_return_pct'],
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
    print(f"MOYENNES:")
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
    print("ENTRAÎNEMENT DES AGENTS BEAT NOTADAMKING")
    print("="*100)
    print("Objectif: Battre @notadamking (118% return, +10% alpha)")
    print("Hyperparamètres: Ultra-agressifs (score optimization 0.394, +524% vs V3)")
    print()

    # Load best hyperparameters
    params = load_best_hyperparameters()

    print("Hyperparamètres Beat Notadamking:")
    for key, value in params.items():
        if isinstance(value, float) and abs(value) < 0.01:
            print(f"  {key}: {value:.2e}")
        elif isinstance(value, float):
            print(f"  {key}: {value:.3f}")
        else:
            print(f"  {key}: {value}")
    print()

    # Train 5 agents with different seeds
    seeds = [42, 123, 456, 789, 1011]
    all_results = {}

    for i, seed in enumerate(seeds, 1):
        # Train agent
        model_path = train_agent(i, params, seed)

        # Evaluate agent
        results = evaluate_agent(model_path, params)
        all_results[f'Agent_{i}'] = results

    # Save all results
    output_file = 'results/beat_notadamking_agents_performance.csv'
    os.makedirs('results', exist_ok=True)

    # Create DataFrame
    rows = []
    for agent_name, markets in all_results.items():
        for market_name, metrics in markets.items():
            row = {'Agent': agent_name, 'Market': market_name}
            row.update(metrics)
            rows.append(row)

    df_results = pd.DataFrame(rows)
    df_results.to_csv(output_file, index=False)

    print(f"\n{'='*100}")
    print(f"RÉSULTATS SAUVEGARDÉS: {output_file}")
    print(f"{'='*100}")
    print()

    # Summary
    print("="*100)
    print("RÉSUMÉ DES 5 AGENTS BEAT NOTADAMKING")
    print("="*100)
    print()

    avg_metrics = df_results[df_results['Market'] == 'AVERAGE'].sort_values('sortino', ascending=False)

    print(avg_metrics[['Agent', 'return_pct', 'alpha_pct', 'sortino', 'win_rate']].to_string(index=False))
    print()

    # Best agent
    best_agent_row = avg_metrics.iloc[0]
    best_agent = best_agent_row['Agent']
    best_return = best_agent_row['return_pct']
    best_alpha = best_agent_row['alpha_pct']
    best_sortino = best_agent_row['sortino']

    print(f"🏆 MEILLEUR AGENT: {best_agent}")
    print(f"  Return: {best_return:+.2f}%")
    print(f"  Alpha: {best_alpha:+.2f}%")
    print(f"  Sortino: {best_sortino:.3f}")
    print()

    # Check if we beat @notadamking
    print("="*100)
    print("COMPARAISON VS @NOTADAMKING")
    print("="*100)
    print()

    target_return = 118.0
    target_alpha = 10.0
    target_sortino = 1.0

    print(f"Objectifs:")
    print(f"  Return: >118%")
    print(f"  Alpha: >+10%")
    print(f"  Sortino: >1.0")
    print()

    print(f"Meilleur Agent ({best_agent}):")
    print(f"  Return: {best_return:+.2f}% {'✅' if best_return > target_return else '❌'}")
    print(f"  Alpha: {best_alpha:+.2f}% {'✅' if best_alpha > target_alpha else '❌'}")
    print(f"  Sortino: {best_sortino:.3f} {'✅' if best_sortino > target_sortino else '❌'}")
    print()

    objectives_met = sum([
        best_return > target_return,
        best_alpha > target_alpha,
        best_sortino > target_sortino
    ])

    if objectives_met == 3:
        print("🎉 TOUS LES OBJECTIFS ATTEINTS! @NOTADAMKING BATTU!")
    elif objectives_met == 2:
        print("🎊 2/3 objectifs - Très proche!")
    elif objectives_met == 1:
        print("⚠️  1/3 objectif - Besoin d'amélioration")
    else:
        print("❌ Aucun objectif atteint")

    print()
    print("="*100)


if __name__ == '__main__':
    main()
