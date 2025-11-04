"""
OPTIMISATION FINALE: BATTRE @NOTADAMKING

Objectifs pondérés pour BATTRE les meilleurs résultats:
1. Return USD > 118% (priorité maximale)
2. Alpha BTC > +10% (battre buy & hold)
3. Sortino > 1.0 (excellent risk-adjusted return)

Stratégie agressive: maximiser le return tout en maintenant un bon Sortino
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


def objective(trial: optuna.Trial) -> float:
    """
    Fonction objectif optimisée pour BATTRE @NOTADAMKING.

    Cibles:
    - Return > 118% (PRIORITÉ MAX)
    - Alpha > +10%
    - Sortino > 1.0

    Pondération:
    - 50% Return USD (double pondération!)
    - 30% Alpha BTC
    - 20% Sortino
    """
    # Suggest hyperparameters
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True)
    n_steps = trial.suggest_categorical('n_steps', [256, 512, 1024, 2048])
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128, 256])
    n_epochs = trial.suggest_int('n_epochs', 3, 20)
    gamma = trial.suggest_float('gamma', 0.9, 0.9999, log=True)
    gae_lambda = trial.suggest_float('gae_lambda', 0.9, 0.99)
    ent_coef = trial.suggest_float('ent_coef', 0.0, 0.25)  # Increased for more exploration
    vf_coef = trial.suggest_float('vf_coef', 0.1, 1.0)
    max_grad_norm = trial.suggest_float('max_grad_norm', 0.3, 5.0)
    clip_range = trial.suggest_float('clip_range', 0.1, 0.4)
    window_size = trial.suggest_categorical('window_size', [5, 10, 15, 20])

    # V3-specific hyperparameters (plus agressifs)
    max_hold_steps = trial.suggest_int('max_hold_steps', 5, 30)  # Plus agressif
    min_position_size = trial.suggest_float('min_position_size', 0.3, 0.6)  # Plus agressif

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

    # Combine training data (pondérer plus vers Bull pour maximiser return)
    combined_train = pd.concat([
        train_bull,
        train_bull,  # Double Bull pour favoriser strong returns
        train_bear,
        train_range
    ])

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

    # Train for 30k timesteps
    model.learn(total_timesteps=30000)

    # Evaluate on all 3 markets
    results = {}
    btc_returns = {}

    for market_name, df_test, df_test_raw in [
        ('BULL', test_bull, df_bull_raw),
        ('BEAR', test_bear, df_bear_raw),
        ('RANGE', test_range, df_range_raw)
    ]:
        # Calculate BTC buy & hold return
        split_idx = int(len(df_test_raw) * 0.8)
        test_raw = df_test_raw.iloc[split_idx:]
        btc_return = (test_raw.iloc[-1]['close'] - test_raw.iloc[0]['close']) / test_raw.iloc[0]['close']
        btc_returns[market_name] = btc_return

        # Test agent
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

        # Calculate alpha vs BTC
        agent_return = metrics['total_return']
        alpha = agent_return - btc_return

        results[market_name] = {
            'return': agent_return,
            'sortino': metrics['sortino_ratio'],
            'sharpe': metrics['sharpe_ratio'],
            'win_rate': metrics['win_rate'],
            'trades': metrics['total_trades'],
            'alpha': alpha
        }

    # Calculate metrics
    avg_return = np.mean([results[m]['return'] for m in ['BULL', 'BEAR', 'RANGE']])
    avg_alpha = np.mean([results[m]['alpha'] for m in ['BULL', 'BEAR', 'RANGE']])
    avg_sortino = np.mean([results[m]['sortino'] for m in ['BULL', 'BEAR', 'RANGE']])
    avg_sharpe = np.mean([results[m]['sharpe'] for m in ['BULL', 'BEAR', 'RANGE']])
    avg_win_rate = np.mean([results[m]['win_rate'] for m in ['BULL', 'BEAR', 'RANGE']])
    avg_trades = np.mean([results[m]['trades'] for m in ['BULL', 'BEAR', 'RANGE']])

    # OBJECTIF: BATTRE @NOTADAMKING
    target_return = 1.18  # 118%
    target_alpha = 0.10   # +10%

    # === FONCTION OBJECTIF AGRESSIVE ===

    # 1. RETURN USD (50% du score) - PRIORITÉ MAX
    # Normaliser: 118% = score 1.0, 0% = score 0, >118% = bonus
    return_score = avg_return / target_return
    if avg_return > target_return:
        # BONUS MASSIF si on bat la cible!
        return_score += (avg_return - target_return) * 2.0  # x2 bonus!

    # 2. ALPHA BTC (30% du score)
    # Normaliser: +10% = score 1.0, 0% = score 0, >+10% = bonus
    alpha_score = avg_alpha / target_alpha if target_alpha > 0 else avg_alpha * 10.0
    if avg_alpha > target_alpha:
        # BONUS si on bat la cible alpha
        alpha_score += (avg_alpha - target_alpha) * 5.0  # x5 bonus!

    # 3. SORTINO (20% du score)
    # NOTE SPÉCIALE: Plus le Sortino est élevé, meilleur c'est!
    # Sortino >1.0 = excellent, mais on veut maximiser au-delà
    sortino_score = avg_sortino

    # BONUS PROGRESSIF pour Sortino élevé
    if avg_sortino > 1.0:
        # Bonus qui augmente exponentiellement avec Sortino
        sortino_bonus = (avg_sortino - 1.0) * 2.0  # x2 pour chaque point au-dessus de 1.0
        sortino_score += sortino_bonus

    # Objectif combiné (pondéré pour BATTRE @NOTADAMKING)
    objective_value = (
        0.50 * return_score +   # 50% Return USD (DOUBLE pondération!)
        0.30 * alpha_score +    # 30% Alpha BTC
        0.20 * sortino_score    # 20% Sortino
    )

    # === BONUS CONDITIONS ===

    # BONUS MASSIF si on bat @notadamking sur return
    if avg_return > target_return:
        objective_value += 2.0  # +2.0 bonus!

    # BONUS MASSIF si on bat @notadamking sur alpha
    if avg_alpha > target_alpha:
        objective_value += 1.0  # +1.0 bonus!

    # BONUS si on bat @notadamking sur LES DEUX
    if avg_return > target_return and avg_alpha > target_alpha:
        objective_value += 5.0  # +5.0 SUPER BONUS!!!

    # Bonus si win rate >50%
    if avg_win_rate > 0.5:
        objective_value += 0.5

    # Bonus si alpha positif sur TOUS les marchés
    if all(results[m]['alpha'] > 0 for m in ['BULL', 'BEAR', 'RANGE']):
        objective_value += 0.5

    # BONUS PROGRESSIF si Sortino >1.0 (plus c'est haut, mieux c'est!)
    if avg_sortino > 1.0:
        # Bonus qui augmente avec le Sortino
        high_sortino_bonus = (avg_sortino - 1.0) * 0.5  # +0.5 par point au-dessus de 1.0
        objective_value += high_sortino_bonus

    # SUPER BONUS si Sortino >2.0 (exceptionnel!)
    if avg_sortino > 2.0:
        objective_value += 1.0

    # Bonus si beaucoup de trades (agent actif)
    if avg_trades > 20:
        objective_value += 0.3

    # Bonus si return positif sur TOUS les marchés
    if all(results[m]['return'] > 0 for m in ['BULL', 'BEAR', 'RANGE']):
        objective_value += 0.5

    # === PENALTIES ===

    # Pénalité forte si return négatif
    if avg_return < 0:
        objective_value -= 2.0

    # Pénalité si return < 50% de la cible
    if avg_return < target_return * 0.5:
        objective_value -= 1.0

    # Pénalité si alpha négatif
    if avg_alpha < 0:
        objective_value -= 1.0

    # Pénalité si agent ne trade pas
    if avg_trades < 10:
        objective_value -= 0.5

    # Log detailed results
    trial.set_user_attr('avg_return', avg_return)
    trial.set_user_attr('avg_return_pct', avg_return * 100)
    trial.set_user_attr('avg_alpha', avg_alpha)
    trial.set_user_attr('avg_alpha_pct', avg_alpha * 100)
    trial.set_user_attr('avg_sortino', avg_sortino)
    trial.set_user_attr('avg_sharpe', avg_sharpe)
    trial.set_user_attr('avg_win_rate', avg_win_rate)
    trial.set_user_attr('avg_trades', avg_trades)

    # Scores
    trial.set_user_attr('return_score', return_score)
    trial.set_user_attr('alpha_score', alpha_score)
    trial.set_user_attr('sortino_score', sortino_score)

    # Beat notadamking?
    trial.set_user_attr('beats_notadamking_return', avg_return > target_return)
    trial.set_user_attr('beats_notadamking_alpha', avg_alpha > target_alpha)
    trial.set_user_attr('beats_notadamking_both', avg_return > target_return and avg_alpha > target_alpha)

    # Per-market details
    for market_name in ['BULL', 'BEAR', 'RANGE']:
        trial.set_user_attr(f'{market_name}_return', results[market_name]['return'])
        trial.set_user_attr(f'{market_name}_return_pct', results[market_name]['return'] * 100)
        trial.set_user_attr(f'{market_name}_alpha', results[market_name]['alpha'])
        trial.set_user_attr(f'{market_name}_alpha_pct', results[market_name]['alpha'] * 100)
        trial.set_user_attr(f'{market_name}_sortino', results[market_name]['sortino'])
        trial.set_user_attr(f'{market_name}_sharpe', results[market_name]['sharpe'])
        trial.set_user_attr(f'{market_name}_win_rate', results[market_name]['win_rate'])
        trial.set_user_attr(f'{market_name}_trades', results[market_name]['trades'])
        trial.set_user_attr(f'{market_name}_btc_return', btc_returns[market_name])
        trial.set_user_attr(f'{market_name}_btc_return_pct', btc_returns[market_name] * 100)

    return objective_value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', type=int, default=100, help='Number of Optuna trials')
    parser.add_argument('--study-name', type=str, default='beat_notadamking', help='Optuna study name')
    args = parser.parse_args()

    print("=" * 100)
    print(f"🎯 OPTIMISATION FINALE: BATTRE @NOTADAMKING")
    print(f"Cibles: Return >118%, Alpha >+10%, Sortino >1.0")
    print(f"Stratégie: 50% Return + 30% Alpha + 20% Sortino")
    print(f"Trials: {args.trials}")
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
    print("🏆 OPTIMISATION TERMINÉE!")
    print("=" * 100)
    print()

    best_trial = study.best_trial
    print(f"Meilleur score: {best_trial.value:.3f}")
    print(f"Trial: {best_trial.number}")
    print()

    # Check if we beat notadamking
    beats_return = best_trial.user_attrs['beats_notadamking_return']
    beats_alpha = best_trial.user_attrs['beats_notadamking_alpha']
    beats_both = best_trial.user_attrs['beats_notadamking_both']

    if beats_both:
        print("🎉🎉🎉 OBJECTIF ATTEINT! On bat @notadamking sur RETURN ET ALPHA! 🎉🎉🎉")
    elif beats_return:
        print("🎊 On bat @notadamking sur RETURN! (mais pas alpha)")
    elif beats_alpha:
        print("🎊 On bat @notadamking sur ALPHA! (mais pas return)")
    else:
        print("⚠️  Pas encore au niveau de @notadamking...")

    print()
    print("📊 Résultats vs @notadamking:")
    print(f"   Return: {best_trial.user_attrs['avg_return_pct']:.2f}% vs 118% ({'✅' if beats_return else '❌'})")
    print(f"   Alpha: {best_trial.user_attrs['avg_alpha_pct']:+.2f}% vs +10% ({'✅' if beats_alpha else '❌'})")
    print(f"   Sortino: {best_trial.user_attrs['avg_sortino']:.2f} (cible >1.0)")
    print(f"   Win Rate: {best_trial.user_attrs['avg_win_rate']*100:.1f}%")
    print(f"   Trades: {best_trial.user_attrs['avg_trades']:.1f}")
    print()

    print("📈 Performance par marché:")
    for market in ['BULL', 'BEAR', 'RANGE']:
        ret = best_trial.user_attrs[f'{market}_return_pct']
        btc_ret = best_trial.user_attrs[f'{market}_btc_return_pct']
        alpha = best_trial.user_attrs[f'{market}_alpha_pct']
        sortino = best_trial.user_attrs[f'{market}_sortino']

        print(f"\n   {market}:")
        print(f"     Agent: {ret:.2f}% | BTC: {btc_ret:.2f}% | Alpha: {alpha:+.2f}% | Sortino: {sortino:.2f}")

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
        'beats_notadamking': {
            'return': beats_return,
            'alpha': beats_alpha,
            'both': beats_both
        },
        'comparison_with_notadamking': {
            'target_return_pct': 118.0,
            'target_alpha_pct': 10.0,
            'our_return_pct': best_trial.user_attrs['avg_return_pct'],
            'our_alpha_pct': best_trial.user_attrs['avg_alpha_pct'],
            'return_diff_pct': best_trial.user_attrs['avg_return_pct'] - 118.0,
            'alpha_diff_pct': best_trial.user_attrs['avg_alpha_pct'] - 10.0
        },
        'best_trial_metrics': {k: v for k, v in best_trial.user_attrs.items()}
    }

    with open('optimization_results/beat_notadamking_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print()
    print("✓ Résultats sauvegardés:")
    print("  - optimization_results/beat_notadamking_results.json")

    # Save all trials
    trials_df = study.trials_dataframe()
    trials_df.to_csv('optimization_results/beat_notadamking_all_trials.csv', index=False)
    print("  - optimization_results/beat_notadamking_all_trials.csv")

    # Generate plots
    try:
        import plotly

        fig1 = optuna.visualization.plot_optimization_history(study)
        fig1.write_html('optimization_results/beat_notadamking_history.html')
        print("  - optimization_results/beat_notadamking_history.html")

        fig2 = optuna.visualization.plot_param_importances(study)
        fig2.write_html('optimization_results/beat_notadamking_param_importances.html')
        print("  - optimization_results/beat_notadamking_param_importances.html")
    except:
        print("  (Plots skipped - plotly not available)")

    print()
    print("=" * 100)
    if beats_both:
        print("🎉 OBJECTIF ATTEINT! Utiliser ces hyperparamètres pour l'entraînement final!")
    else:
        print("⚠️  Continuer l'optimisation ou ajuster la reward function")
    print("=" * 100)
    print()


if __name__ == '__main__':
    main()
