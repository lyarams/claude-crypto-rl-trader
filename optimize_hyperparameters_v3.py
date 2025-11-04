"""
Phase 4: Optuna optimization avec TradingEnvV3 (reward function agressive)
Objectif: Maximiser Sortino ratio avec agents actifs (plus de trades)
"""

import os
import json
import argparse
import pandas as pd
import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from environment import TradingEnvV3
from utils.data_loader import DataLoader
from backtesting import Backtester


def objective(trial: optuna.Trial) -> float:
    """
    Fonction objectif pour Optuna.
    Maximise Sortino ratio moyen sur Bull/Bear/Range.
    """
    # Suggest hyperparameters
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True)
    n_steps = trial.suggest_categorical('n_steps', [256, 512, 1024, 2048])
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128, 256])
    n_epochs = trial.suggest_int('n_epochs', 3, 20)
    gamma = trial.suggest_float('gamma', 0.9, 0.9999, log=True)
    gae_lambda = trial.suggest_float('gae_lambda', 0.9, 0.99)
    ent_coef = trial.suggest_float('ent_coef', 0.0, 0.15)  # Increased max for more exploration
    vf_coef = trial.suggest_float('vf_coef', 0.1, 1.0)
    max_grad_norm = trial.suggest_float('max_grad_norm', 0.3, 5.0)
    clip_range = trial.suggest_float('clip_range', 0.1, 0.4)
    window_size = trial.suggest_categorical('window_size', [5, 10, 15, 20])

    # V3-specific hyperparameters
    max_hold_steps = trial.suggest_int('max_hold_steps', 10, 40)
    min_position_size = trial.suggest_float('min_position_size', 0.2, 0.5)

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

    # Combine training data from all markets
    combined_train = pd.concat([train_bull, train_bear, train_range])

    # Create training environment
    def make_env():
        return TradingEnvV3(
            df=combined_train,
            initial_balance=10000,
            commission=0.001,
            window_size=window_size,
            max_hold_steps=max_hold_steps,
            min_position_size=min_position_size
        )

    env = DummyVecEnv([make_env])

    # Train agent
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
        verbose=0
    )

    # Train for shorter time during optimization
    model.learn(total_timesteps=30000)

    # Evaluate on all 3 markets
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
            window_size=window_size,
            max_hold_steps=max_hold_steps,
            min_position_size=min_position_size
        )

        obs, info = test_env.reset()
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = test_env.step(int(action))

        metrics = test_env.get_metrics()

        results[market_name] = {
            'return': metrics['total_return'],
            'sortino': metrics['sortino_ratio'],
            'win_rate': metrics['win_rate'],
            'trades': metrics['total_trades']
        }

    # Calculate average Sortino (primary metric)
    avg_sortino = np.mean([results[m]['sortino'] for m in ['BULL', 'BEAR', 'RANGE']])
    avg_return = np.mean([results[m]['return'] for m in ['BULL', 'BEAR', 'RANGE']])
    avg_win_rate = np.mean([results[m]['win_rate'] for m in ['BULL', 'BEAR', 'RANGE']])
    avg_trades = np.mean([results[m]['trades'] for m in ['BULL', 'BEAR', 'RANGE']])

    # Objective: Maximize Sortino
    objective_value = avg_sortino

    # Bonus if good win rate
    if avg_win_rate > 0.5:
        objective_value += 0.1

    # Bonus if agent is trading actively
    if avg_trades > 10:
        objective_value += 0.05

    # Penalty if negative return
    if avg_return < 0:
        objective_value -= 0.2

    # Log results
    trial.set_user_attr('avg_sortino', avg_sortino)
    trial.set_user_attr('avg_return', avg_return)
    trial.set_user_attr('avg_win_rate', avg_win_rate)
    trial.set_user_attr('avg_trades', avg_trades)

    for market_name in ['BULL', 'BEAR', 'RANGE']:
        trial.set_user_attr(f'{market_name}_sortino', results[market_name]['sortino'])
        trial.set_user_attr(f'{market_name}_return', results[market_name]['return'])
        trial.set_user_attr(f'{market_name}_win_rate', results[market_name]['win_rate'])
        trial.set_user_attr(f'{market_name}_trades', results[market_name]['trades'])

    return objective_value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', type=int, default=50, help='Number of Optuna trials')
    parser.add_argument('--study-name', type=str, default='ppo_v3_optimization', help='Optuna study name')
    args = parser.parse_args()

    print("=" * 100)
    print(f"PHASE 4: OPTIMISATION OPTUNA avec TradingEnvV3")
    print(f"Trials: {args.trials}")
    print(f"Study: {args.study_name}")
    print("=" * 100)
    print()

    # Create study
    study = optuna.create_study(
        study_name=args.study_name,
        direction='maximize',
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    )

    # Optimize
    study.optimize(objective, n_trials=args.trials, show_progress_bar=True)

    # Results
    print("\n" + "=" * 100)
    print("OPTIMISATION TERMINÉE!")
    print("=" * 100)
    print()

    best_trial = study.best_trial
    print(f"🏆 Meilleur score (Sortino): {best_trial.value:.3f}")
    print(f"   Trial: {best_trial.number}")
    print()

    print("📊 Métriques du meilleur trial:")
    print(f"   Avg Sortino: {best_trial.user_attrs['avg_sortino']:.3f}")
    print(f"   Avg Return: {best_trial.user_attrs['avg_return']*100:.2f}%")
    print(f"   Avg Win Rate: {best_trial.user_attrs['avg_win_rate']*100:.1f}%")
    print(f"   Avg Trades: {best_trial.user_attrs['avg_trades']:.1f}")
    print()

    print("📈 Performance par marché:")
    for market in ['BULL', 'BEAR', 'RANGE']:
        sortino = best_trial.user_attrs[f'{market}_sortino']
        ret = best_trial.user_attrs[f'{market}_return']
        win_rate = best_trial.user_attrs[f'{market}_win_rate']
        trades = best_trial.user_attrs[f'{market}_trades']
        print(f"   {market}: Sortino={sortino:.2f}, Return={ret*100:.2f}%, WinRate={win_rate*100:.1f}%, Trades={trades}")

    print()
    print("⚙️  Meilleurs hyperparamètres:")
    for key, value in best_trial.params.items():
        print(f"   {key}: {value}")

    # Save results
    os.makedirs('optimization_results', exist_ok=True)

    results = {
        'study_name': args.study_name,
        'n_trials': args.trials,
        'best_value': best_trial.value,
        'best_params': best_trial.params,
        'best_trial_metrics': {
            'avg_sortino': best_trial.user_attrs['avg_sortino'],
            'avg_return': best_trial.user_attrs['avg_return'],
            'avg_win_rate': best_trial.user_attrs['avg_win_rate'],
            'avg_trades': best_trial.user_attrs['avg_trades'],
            'BULL_sortino': best_trial.user_attrs['BULL_sortino'],
            'BULL_return': best_trial.user_attrs['BULL_return'],
            'BULL_win_rate': best_trial.user_attrs['BULL_win_rate'],
            'BULL_trades': best_trial.user_attrs['BULL_trades'],
            'BEAR_sortino': best_trial.user_attrs['BEAR_sortino'],
            'BEAR_return': best_trial.user_attrs['BEAR_return'],
            'BEAR_win_rate': best_trial.user_attrs['BEAR_win_rate'],
            'BEAR_trades': best_trial.user_attrs['BEAR_trades'],
            'RANGE_sortino': best_trial.user_attrs['RANGE_sortino'],
            'RANGE_return': best_trial.user_attrs['RANGE_return'],
            'RANGE_win_rate': best_trial.user_attrs['RANGE_win_rate'],
            'RANGE_trades': best_trial.user_attrs['RANGE_trades']
        }
    }

    with open('optimization_results/best_hyperparameters_v3.json', 'w') as f:
        json.dump(results, f, indent=2)

    print()
    print("✓ Résultats sauvegardés:")
    print("  - optimization_results/best_hyperparameters_v3.json")

    # Save all trials
    trials_df = study.trials_dataframe()
    trials_df.to_csv('optimization_results/all_trials_v3.csv', index=False)
    print("  - optimization_results/all_trials_v3.csv")

    # Generate plots
    try:
        import plotly

        fig1 = optuna.visualization.plot_optimization_history(study)
        fig1.write_html('optimization_results/optimization_history_v3.html')
        print("  - optimization_results/optimization_history_v3.html")

        fig2 = optuna.visualization.plot_param_importances(study)
        fig2.write_html('optimization_results/param_importances_v3.html')
        print("  - optimization_results/param_importances_v3.html")
    except:
        print("  (Plots skipped - plotly not available)")

    print()
    print("=" * 100)
    print("PROCHAINE ÉTAPE: python train_optimized_agents_v3.py")
    print("=" * 100)
    print()


if __name__ == '__main__':
    main()
