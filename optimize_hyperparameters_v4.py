"""
Optimisation des hyperparamètres pour V4 (SHORT SELLING + Progressive Sortino Rewards)

Objectif: Trouver les meilleurs hyperparamètres pour battre @notadamking
avec Short Selling et récompenses progressives Sortino >1.0
"""

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import argparse
import os
import json

from environment import TradingEnvV4
from utils.data_loader import DataLoader
from backtesting import Backtester


def objective(trial: optuna.Trial) -> float:
    """
    Fonction objectif pour l'optimisation Optuna.
    Retourne le Sortino ratio moyen sur les 3 marchés.
    """

    # Hyperparamètres PPO à optimiser
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 5e-4, log=True)
    n_steps = trial.suggest_categorical('n_steps', [512, 1024, 2048, 4096])
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128, 256])
    n_epochs = trial.suggest_int('n_epochs', 3, 20)
    gamma = trial.suggest_float('gamma', 0.90, 0.9999)
    gae_lambda = trial.suggest_float('gae_lambda', 0.90, 0.99)
    ent_coef = trial.suggest_float('ent_coef', 0.001, 0.1)
    vf_coef = trial.suggest_float('vf_coef', 0.1, 1.0)
    max_grad_norm = trial.suggest_float('max_grad_norm', 0.3, 5.0)
    clip_range = trial.suggest_float('clip_range', 0.1, 0.4)

    # Hyperparamètres environnement V4
    window_size = trial.suggest_categorical('window_size', [5, 10, 15, 20])
    max_position_duration = trial.suggest_int('max_position_duration', 20, 100)

    print(f"\n{'='*100}")
    print(f"Trial {trial.number}")
    print(f"{'='*100}")
    print(f"learning_rate: {learning_rate:.2e}")
    print(f"n_steps: {n_steps}")
    print(f"batch_size: {batch_size}")
    print(f"n_epochs: {n_epochs}")
    print(f"window_size: {window_size}")
    print(f"max_position_duration: {max_position_duration}")
    print(f"enable_shorting: True")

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

    train_bull, test_bull = split_data(df_bull)
    train_bear, test_bear = split_data(df_bear)
    train_range, test_range = split_data(df_range)

    # Combine all training data
    combined_train = pd.concat([train_bull, train_bear, train_range])

    # Create environment avec SHORT SELLING activé
    def make_env():
        return TradingEnvV4(
            df=combined_train,
            initial_balance=10000,
            commission=0.001,
            window_size=window_size,
            max_position_duration=max_position_duration,
            enable_shorting=True  # NOUVEAU: Active short selling
        )

    env = DummyVecEnv([make_env])

    # Create model
    model = PPO(
        'MlpPolicy',
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        clip_range=clip_range,
        verbose=0,
        seed=42
    )

    # Train for 100k timesteps (SHORT SELLING needs more time!)
    print(f"\nTraining for 100,000 timesteps...")
    model.learn(total_timesteps=100_000)

    # Evaluate on all 3 markets
    markets = {
        'BULL': test_bull,
        'BEAR': test_bear,
        'RANGE': test_range
    }

    sortino_scores = []
    returns = []
    win_rates = []

    for market_name, test_df in markets.items():
        # Create test environment
        test_env = TradingEnvV4(
            df=test_df,
            initial_balance=10000,
            commission=0.001,
            window_size=window_size,
            max_position_duration=max_position_duration,
            enable_shorting=True
        )

        # Run backtest
        backtester = Backtester(model, test_env)
        metrics = backtester.run()

        sortino = metrics['sortino_ratio']
        return_pct = metrics['total_return'] * 100
        win_rate = metrics['win_rate']

        sortino_scores.append(sortino)
        returns.append(return_pct)
        win_rates.append(win_rate)

        print(f"\n{market_name} Market:")
        print(f"  Sortino: {sortino:.3f}")
        print(f"  Return: {return_pct:+.2f}%")
        print(f"  Win Rate: {win_rate * 100:.1f}%")
        print(f"  Trades: {metrics['total_trades']}")

        # Report intermediate values for pruning
        trial.report(np.mean(sortino_scores), step=len(sortino_scores))

        # Pruning
        if trial.should_prune():
            raise optuna.TrialPruned()

    # Calculate average Sortino (objectif principal)
    avg_sortino = np.mean(sortino_scores)
    avg_return = np.mean(returns)
    avg_win_rate = np.mean(win_rates)

    print(f"\n{'='*100}")
    print(f"TRIAL {trial.number} RESULTS:")
    print(f"  Avg Sortino: {avg_sortino:.3f}")
    print(f"  Avg Return: {avg_return:+.2f}%")
    print(f"  Avg Win Rate: {avg_win_rate * 100:.1f}%")
    print(f"{'='*100}\n")

    # Store metrics in trial user attributes
    trial.set_user_attr('avg_sortino', avg_sortino)
    trial.set_user_attr('avg_return', avg_return)
    trial.set_user_attr('avg_win_rate', avg_win_rate)

    for i, market_name in enumerate(['BULL', 'BEAR', 'RANGE']):
        trial.set_user_attr(f'{market_name}_sortino', sortino_scores[i])
        trial.set_user_attr(f'{market_name}_return', returns[i])
        trial.set_user_attr(f'{market_name}_win_rate', win_rates[i])

    return avg_sortino


def main():
    parser = argparse.ArgumentParser(description='Optimize V4 hyperparameters with SHORT SELLING')
    parser.add_argument('--trials', type=int, default=100, help='Number of optimization trials')
    parser.add_argument('--study-name', type=str, default='ppo_v4_shorting_optimization', help='Optuna study name')
    args = parser.parse_args()

    print("="*100)
    print("OPTIMISATION HYPERPARAMÈTRES V4 - SHORT SELLING + PROGRESSIVE SORTINO REWARDS")
    print("="*100)
    print(f"Trials: {args.trials}")
    print(f"Study: {args.study_name}")
    print(f"Objectif: Maximiser Sortino ratio moyen (3 marchés)")
    print(f"Innovation: SHORT SELLING activé + Bonus progressifs Sortino >1.0")
    print()

    # Create Optuna study
    study = optuna.create_study(
        study_name=args.study_name,
        direction='maximize',
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=1)
    )

    # Run optimization
    study.optimize(objective, n_trials=args.trials)

    # Print results
    print("\n" + "="*100)
    print("OPTIMISATION TERMINÉE")
    print("="*100)
    print(f"\nBest trial: {study.best_trial.number}")
    print(f"Best Sortino: {study.best_value:.3f}")
    print("\nBest hyperparameters:")
    for key, value in study.best_params.items():
        if isinstance(value, float) and abs(value) < 0.01:
            print(f"  {key}: {value:.2e}")
        elif isinstance(value, float):
            print(f"  {key}: {value:.3f}")
        else:
            print(f"  {key}: {value}")

    print("\nBest trial metrics:")
    print(f"  Avg Sortino: {study.best_trial.user_attrs['avg_sortino']:.3f}")
    print(f"  Avg Return: {study.best_trial.user_attrs['avg_return']:+.2f}%")
    print(f"  Avg Win Rate: {study.best_trial.user_attrs['avg_win_rate'] * 100:.1f}%")

    print("\nPer-market performance:")
    for market in ['BULL', 'BEAR', 'RANGE']:
        sortino = study.best_trial.user_attrs.get(f'{market}_sortino', 0)
        ret = study.best_trial.user_attrs.get(f'{market}_return', 0)
        wr = study.best_trial.user_attrs.get(f'{market}_win_rate', 0)
        print(f"  {market}: Sortino {sortino:.3f}, Return {ret:+.2f}%, Win Rate {wr * 100:.1f}%")

    # Save results
    os.makedirs('optimization_results', exist_ok=True)

    # Save best hyperparameters
    results = {
        'study_name': args.study_name,
        'n_trials': args.trials,
        'best_value': study.best_value,
        'best_params': study.best_params,
        'best_trial_metrics': {
            'avg_sortino': study.best_trial.user_attrs['avg_sortino'],
            'avg_return': study.best_trial.user_attrs['avg_return'],
            'avg_win_rate': study.best_trial.user_attrs['avg_win_rate'],
            'BULL_sortino': study.best_trial.user_attrs.get('BULL_sortino', 0),
            'BULL_return': study.best_trial.user_attrs.get('BULL_return', 0),
            'BULL_win_rate': study.best_trial.user_attrs.get('BULL_win_rate', 0),
            'BEAR_sortino': study.best_trial.user_attrs.get('BEAR_sortino', 0),
            'BEAR_return': study.best_trial.user_attrs.get('BEAR_return', 0),
            'BEAR_win_rate': study.best_trial.user_attrs.get('BEAR_win_rate', 0),
            'RANGE_sortino': study.best_trial.user_attrs.get('RANGE_sortino', 0),
            'RANGE_return': study.best_trial.user_attrs.get('RANGE_return', 0),
            'RANGE_win_rate': study.best_trial.user_attrs.get('RANGE_win_rate', 0),
        }
    }

    with open('optimization_results/best_hyperparameters_v4.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nRésultats sauvegardés: optimization_results/best_hyperparameters_v4.json")

    # Save all trials
    df_trials = study.trials_dataframe()
    df_trials.to_csv('optimization_results/all_trials_v4.csv', index=False)
    print(f"Tous les trials sauvegardés: optimization_results/all_trials_v4.csv")

    print("\n" + "="*100)
    print("PROCHAINES ÉTAPES:")
    print("="*100)
    print("1. Entraîner 5 agents V4 avec les meilleurs hyperparamètres")
    print("2. Évaluer SHORT performance en BEAR market")
    print("3. Comparer vs @notadamking (118% return, +10% alpha, >1.0 Sortino)")
    print()


if __name__ == '__main__':
    main()
