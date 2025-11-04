"""
Script d'optimisation des hyperparamètres avec Optuna
Objectif: Maximiser le Sortino Ratio moyen sur Bull/Bear/Range marchés
Phase 2 de la roadmap pour battre @notadamking
"""

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import pandas as pd
import numpy as np
from typing import Dict
import json
import os

from environment import TradingEnv
from agents import RLAgent
from backtesting import Backtester
from utils.data_loader import DataLoader


def load_market_data():
    """Charge les 3 types de marchés avec indicateurs techniques."""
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

    # Combiner les données d'entraînement pour un dataset mixte
    train_mixed = pd.concat([train_bull, train_bear, train_range], ignore_index=True)
    # Mélanger pour éviter les biais temporels
    train_mixed = train_mixed.sample(frac=1, random_state=42).reset_index(drop=True)

    return {
        'train_mixed': train_mixed,
        'test_bull': test_bull,
        'test_bear': test_bear,
        'test_range': test_range
    }


def objective(trial: optuna.Trial) -> float:
    """
    Fonction objectif pour Optuna.
    Retourne le Sortino Ratio moyen sur les 3 types de marchés.
    """

    # Hyperparamètres à optimiser
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True)
    n_steps = trial.suggest_categorical('n_steps', [512, 1024, 2048, 4096])
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128, 256])
    n_epochs = trial.suggest_int('n_epochs', 3, 20)
    gamma = trial.suggest_float('gamma', 0.9, 0.9999, log=True)
    gae_lambda = trial.suggest_float('gae_lambda', 0.9, 0.99)
    ent_coef = trial.suggest_float('ent_coef', 0.0, 0.1)
    vf_coef = trial.suggest_float('vf_coef', 0.1, 1.0)
    max_grad_norm = trial.suggest_float('max_grad_norm', 0.3, 5.0)
    clip_range = trial.suggest_float('clip_range', 0.1, 0.4)
    window_size = trial.suggest_categorical('window_size', [5, 10, 15, 20])

    # Charger les données (cache global pour éviter de recharger à chaque trial)
    if not hasattr(objective, 'data'):
        print("Loading market data...")
        objective.data = load_market_data()

    data = objective.data

    # Créer l'environnement d'entraînement
    train_env = TradingEnv(
        df=data['train_mixed'],
        initial_balance=10000,
        commission=0.001,
        window_size=window_size
    )

    # Créer l'agent PPO avec les hyperparamètres
    try:
        agent = RLAgent(
            env=train_env,
            algorithm='PPO',
            policy='MlpPolicy',
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            verbose=0
        )
    except Exception as e:
        print(f"Error creating agent: {e}")
        return -np.inf

    # Entraîner (nombre de timesteps réduit pour l'optimisation)
    timesteps = 30000  # Réduit pour accélérer l'optimisation

    try:
        agent.train(total_timesteps=timesteps)
    except Exception as e:
        print(f"Error training agent: {e}")
        return -np.inf

    # Évaluer sur les 3 types de marchés
    sortino_ratios = []
    returns = []
    win_rates = []

    for market_name, df_test in [
        ('BULL', data['test_bull']),
        ('BEAR', data['test_bear']),
        ('RANGE', data['test_range'])
    ]:
        test_env = TradingEnv(
            df=df_test,
            initial_balance=10000,
            commission=0.001,
            window_size=window_size
        )

        backtester = Backtester(agent, test_env, initial_balance=10000)

        try:
            results = backtester.run(deterministic=True)

            sortino = results['sortino_ratio']
            total_return = results['total_return_pct']
            win_rate = results['win_rate_pct']

            # Remplacer NaN/inf par des valeurs très négatives
            if np.isnan(sortino) or np.isinf(sortino):
                sortino = -10.0

            sortino_ratios.append(sortino)
            returns.append(total_return)
            win_rates.append(win_rate)

            # Reporter les métriques intermédiaires
            trial.set_user_attr(f'{market_name}_sortino', sortino)
            trial.set_user_attr(f'{market_name}_return', total_return)
            trial.set_user_attr(f'{market_name}_win_rate', win_rate)

        except Exception as e:
            print(f"Error evaluating on {market_name}: {e}")
            sortino_ratios.append(-10.0)
            returns.append(-100.0)
            win_rates.append(0.0)

    # Calculer le score final
    # Objectif principal: Sortino Ratio moyen
    avg_sortino = np.mean(sortino_ratios)
    avg_return = np.mean(returns)
    avg_win_rate = np.mean(win_rates)

    # Bonus pour win rate > 50%
    bonus = 0.0
    if avg_win_rate > 50:
        bonus = 0.1 * (avg_win_rate - 50)

    # Pénalité si return négatif
    penalty = 0.0
    if avg_return < 0:
        penalty = abs(avg_return) * 0.01

    final_score = avg_sortino + bonus - penalty

    # Reporter les métriques finales
    trial.set_user_attr('avg_sortino', avg_sortino)
    trial.set_user_attr('avg_return', avg_return)
    trial.set_user_attr('avg_win_rate', avg_win_rate)
    trial.set_user_attr('final_score', final_score)

    print(f"\nTrial {trial.number}:")
    print(f"  Sortino: {avg_sortino:.3f}, Return: {avg_return:.2f}%, Win Rate: {avg_win_rate:.1f}%")
    print(f"  Final Score: {final_score:.3f}")

    return final_score


def run_optimization(n_trials: int = 200, study_name: str = "ppo_optimization"):
    """
    Lance l'optimisation Optuna.

    Args:
        n_trials: Nombre de trials à exécuter
        study_name: Nom de l'étude
    """
    print("=" * 100)
    print("PHASE 2: OPTIMISATION OPTUNA DES HYPERPARAMÈTRES")
    print("=" * 100)
    print(f"Nombre de trials: {n_trials}")
    print(f"Objectif: Maximiser le Sortino Ratio moyen sur Bull/Bear/Range")
    print("=" * 100)
    print()

    # Créer le dossier pour les résultats
    os.makedirs('optimization_results', exist_ok=True)

    # Créer l'étude Optuna
    sampler = TPESampler(seed=42)
    pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=5)

    study = optuna.create_study(
        study_name=study_name,
        direction='maximize',
        sampler=sampler,
        pruner=pruner,
        storage=None  # En mémoire
    )

    # Lancer l'optimisation
    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=1,  # Séquentiel pour éviter les problèmes
        show_progress_bar=True
    )

    # Afficher les résultats
    print("\n" + "=" * 100)
    print("RÉSULTATS DE L'OPTIMISATION")
    print("=" * 100)

    print(f"\nNombre de trials complétés: {len(study.trials)}")
    print(f"Meilleur score: {study.best_value:.3f}")

    print("\nMeilleurs hyperparamètres:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    # Afficher les métriques du meilleur trial
    best_trial = study.best_trial
    print("\nMétriques du meilleur trial:")
    print(f"  Sortino moyen: {best_trial.user_attrs.get('avg_sortino', 'N/A'):.3f}")
    print(f"  Return moyen: {best_trial.user_attrs.get('avg_return', 'N/A'):.2f}%")
    print(f"  Win Rate moyen: {best_trial.user_attrs.get('avg_win_rate', 'N/A'):.1f}%")
    print(f"  BULL Sortino: {best_trial.user_attrs.get('BULL_sortino', 'N/A'):.3f}")
    print(f"  BEAR Sortino: {best_trial.user_attrs.get('BEAR_sortino', 'N/A'):.3f}")
    print(f"  RANGE Sortino: {best_trial.user_attrs.get('RANGE_sortino', 'N/A'):.3f}")

    # Sauvegarder les résultats
    results = {
        'study_name': study_name,
        'n_trials': len(study.trials),
        'best_value': study.best_value,
        'best_params': study.best_params,
        'best_trial_metrics': {
            'avg_sortino': best_trial.user_attrs.get('avg_sortino'),
            'avg_return': best_trial.user_attrs.get('avg_return'),
            'avg_win_rate': best_trial.user_attrs.get('avg_win_rate'),
            'BULL_sortino': best_trial.user_attrs.get('BULL_sortino'),
            'BULL_return': best_trial.user_attrs.get('BULL_return'),
            'BULL_win_rate': best_trial.user_attrs.get('BULL_win_rate'),
            'BEAR_sortino': best_trial.user_attrs.get('BEAR_sortino'),
            'BEAR_return': best_trial.user_attrs.get('BEAR_return'),
            'BEAR_win_rate': best_trial.user_attrs.get('BEAR_win_rate'),
            'RANGE_sortino': best_trial.user_attrs.get('RANGE_sortino'),
            'RANGE_return': best_trial.user_attrs.get('RANGE_return'),
            'RANGE_win_rate': best_trial.user_attrs.get('RANGE_win_rate'),
        }
    }

    results_path = 'optimization_results/best_hyperparameters.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Résultats sauvegardés dans: {results_path}")

    # Sauvegarder l'historique de tous les trials
    trials_df = study.trials_dataframe()
    trials_df.to_csv('optimization_results/all_trials.csv', index=False)
    print(f"✓ Historique des trials sauvegardé dans: optimization_results/all_trials.csv")

    # Visualisations (si plotly disponible)
    try:
        import plotly
        from optuna.visualization import (
            plot_optimization_history,
            plot_param_importances,
            plot_parallel_coordinate
        )

        # Historique d'optimisation
        fig = plot_optimization_history(study)
        fig.write_html('optimization_results/optimization_history.html')
        print(f"✓ Historique d'optimisation: optimization_results/optimization_history.html")

        # Importance des paramètres
        fig = plot_param_importances(study)
        fig.write_html('optimization_results/param_importances.html')
        print(f"✓ Importance des paramètres: optimization_results/param_importances.html")

        # Coordonnées parallèles
        fig = plot_parallel_coordinate(study)
        fig.write_html('optimization_results/parallel_coordinate.html')
        print(f"✓ Coordonnées parallèles: optimization_results/parallel_coordinate.html")

    except ImportError:
        print("\n⚠️  plotly non disponible. Pas de visualisations générées.")
        print("   Installez avec: pip install plotly")

    print("\n" + "=" * 100)
    print("OPTIMISATION TERMINÉE!")
    print("=" * 100)
    print("\nProchaine étape: Entraîner les agents avec les meilleurs hyperparamètres (Phase 2.3)")
    print()

    return study


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Optimize RL agent hyperparameters with Optuna')
    parser.add_argument('--trials', type=int, default=200,
                        help='Number of optimization trials')
    parser.add_argument('--study-name', type=str, default='ppo_optimization',
                        help='Name of the Optuna study')

    args = parser.parse_args()

    study = run_optimization(n_trials=args.trials, study_name=args.study_name)
