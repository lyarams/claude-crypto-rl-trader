"""
Optimisation des hyperparamètres avec Optuna
Inspiré du système de @notadamking
"""

import argparse
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import numpy as np
from datetime import datetime, timedelta
import os
import sqlite3

from environment import TradingEnv
from agents import RLAgent
from utils import DataLoader


class OptunaOptimizer:
    """Classe pour optimiser les hyperparamètres avec Optuna."""

    def __init__(
        self,
        symbol: str,
        algorithm: str,
        timeframe: str = '1h',
        n_trials: int = 100,
        n_timesteps: int = 50000,
        db_path: str = 'data/params.db'
    ):
        """
        Initialise l'optimiseur.

        Args:
            symbol: Paire de trading
            algorithm: Algorithme RL
            timeframe: Période
            n_trials: Nombre d'essais
            n_timesteps: Nombre de pas par essai
            db_path: Chemin de la base de données
        """
        self.symbol = symbol
        self.algorithm = algorithm
        self.timeframe = timeframe
        self.n_trials = n_trials
        self.n_timesteps = n_timesteps
        self.db_path = db_path

        # Charger les données
        print("Loading data...")
        data_loader = DataLoader(exchange_name='binance')
        since = datetime.now() - timedelta(days=90)

        self.train_df, self.test_df = data_loader.prepare_data(
            symbol=symbol,
            timeframe=timeframe,
            since=since,
            limit=5000,
            train_split=0.8
        )

        print(f"Training samples: {len(self.train_df)}")
        print(f"Testing samples: {len(self.test_df)}")

        # Créer le dossier pour la base de données
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else '.', exist_ok=True)

    def objective(self, trial: optuna.Trial) -> float:
        """
        Fonction objectif pour Optuna.

        Args:
            trial: Trial Optuna

        Returns:
            Score de performance (mean reward)
        """
        # Suggérer des hyperparamètres selon l'algorithme
        if self.algorithm == 'PPO':
            params = {
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
                'n_steps': trial.suggest_categorical('n_steps', [512, 1024, 2048, 4096]),
                'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128, 256]),
                'n_epochs': trial.suggest_int('n_epochs', 3, 20),
                'gamma': trial.suggest_float('gamma', 0.9, 0.9999),
                'gae_lambda': trial.suggest_float('gae_lambda', 0.8, 1.0),
                'clip_range': trial.suggest_float('clip_range', 0.1, 0.4),
                'ent_coef': trial.suggest_float('ent_coef', 0.0, 0.1),
            }

        elif self.algorithm == 'A2C':
            params = {
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
                'n_steps': trial.suggest_categorical('n_steps', [5, 10, 20, 50]),
                'gamma': trial.suggest_float('gamma', 0.9, 0.9999),
                'gae_lambda': trial.suggest_float('gae_lambda', 0.8, 1.0),
                'ent_coef': trial.suggest_float('ent_coef', 0.0, 0.1),
            }

        elif self.algorithm == 'DQN':
            params = {
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
                'buffer_size': trial.suggest_categorical('buffer_size', [10000, 50000, 100000]),
                'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]),
                'gamma': trial.suggest_float('gamma', 0.9, 0.9999),
                'exploration_fraction': trial.suggest_float('exploration_fraction', 0.05, 0.3),
                'exploration_final_eps': trial.suggest_float('exploration_final_eps', 0.01, 0.1),
            }

        elif self.algorithm == 'SAC':
            params = {
                'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
                'buffer_size': trial.suggest_categorical('buffer_size', [10000, 50000, 100000]),
                'batch_size': trial.suggest_categorical('batch_size', [64, 128, 256]),
                'gamma': trial.suggest_float('gamma', 0.9, 0.9999),
                'tau': trial.suggest_float('tau', 0.001, 0.02),
            }

        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")

        # Créer l'environnement
        env = TradingEnv(
            df=self.train_df,
            initial_balance=10000,
            commission=0.001,
            window_size=10
        )

        try:
            # Créer et entraîner l'agent
            agent = RLAgent(
                env=env,
                algorithm=self.algorithm,
                verbose=0,
                **params
            )

            agent.train(total_timesteps=self.n_timesteps, callback=None)

            # Évaluer sur les données de test
            test_env = TradingEnv(
                df=self.test_df,
                initial_balance=10000,
                commission=0.001,
                window_size=10
            )

            eval_results = agent.evaluate(test_env, n_episodes=3)
            mean_reward = eval_results['mean_reward']

            # Obtenir aussi le return total
            obs, _ = test_env.reset()
            done = False
            while not done:
                action, _ = agent.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = test_env.step(action)
                done = terminated or truncated

            metrics = test_env.get_metrics()
            total_return = metrics['total_return']

            # Score combiné: reward + return
            score = mean_reward + total_return * 10

            # Sauvegarder dans la base de données
            self._save_trial(trial.number, params, mean_reward, total_return, metrics)

            return score

        except Exception as e:
            print(f"Trial {trial.number} failed: {e}")
            return -float('inf')

    def _save_trial(
        self,
        trial_number: int,
        params: dict,
        mean_reward: float,
        total_return: float,
        metrics: dict
    ):
        """Sauvegarde les résultats d'un trial dans la base de données."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Créer la table si elle n'existe pas
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trials (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trial_number INTEGER,
                algorithm TEXT,
                symbol TEXT,
                timeframe TEXT,
                params TEXT,
                mean_reward REAL,
                total_return REAL,
                sharpe_ratio REAL,
                max_drawdown REAL,
                total_trades INTEGER,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Insérer les résultats
        cursor.execute('''
            INSERT INTO trials (
                trial_number, algorithm, symbol, timeframe, params,
                mean_reward, total_return, sharpe_ratio, max_drawdown, total_trades
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            trial_number,
            self.algorithm,
            self.symbol,
            self.timeframe,
            str(params),
            mean_reward,
            total_return,
            metrics['sharpe_ratio'],
            metrics['max_drawdown'],
            metrics['total_trades']
        ))

        conn.commit()
        conn.close()

    def optimize(self):
        """Lance l'optimisation."""
        print("\n" + "=" * 60)
        print(f"Optimizing {self.algorithm} for {self.symbol}")
        print(f"Trials: {self.n_trials}")
        print(f"Timesteps per trial: {self.n_timesteps}")
        print("=" * 60 + "\n")

        # Créer l'étude Optuna
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(n_startup_trials=10),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=5)
        )

        # Optimiser
        study.optimize(self.objective, n_trials=self.n_trials, show_progress_bar=True)

        # Afficher les résultats
        print("\n" + "=" * 60)
        print("OPTIMIZATION RESULTS")
        print("=" * 60)
        print(f"Number of finished trials: {len(study.trials)}")
        print(f"\nBest trial: {study.best_trial.number}")
        print(f"Best score: {study.best_value:.4f}")
        print("\nBest hyperparameters:")
        for key, value in study.best_params.items():
            print(f"  {key}: {value}")
        print("=" * 60)

        # Sauvegarder les meilleurs paramètres
        best_params_path = f"config/best_params_{self.algorithm}_{self.symbol.replace('/', '_')}.txt"
        os.makedirs('config', exist_ok=True)

        with open(best_params_path, 'w') as f:
            f.write(f"Algorithm: {self.algorithm}\n")
            f.write(f"Symbol: {self.symbol}\n")
            f.write(f"Score: {study.best_value:.4f}\n\n")
            f.write("Parameters:\n")
            for key, value in study.best_params.items():
                f.write(f"{key}: {value}\n")

        print(f"\nBest parameters saved to: {best_params_path}")
        print(f"All trials saved to: {self.db_path}")

        return study.best_params

    def get_best_params(self) -> dict:
        """Récupère les meilleurs paramètres depuis la base de données."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT params, mean_reward, total_return
            FROM trials
            WHERE algorithm = ? AND symbol = ?
            ORDER BY (mean_reward + total_return * 10) DESC
            LIMIT 1
        ''', (self.algorithm, self.symbol))

        result = cursor.fetchone()
        conn.close()

        if result:
            import ast
            params = ast.literal_eval(result[0])
            return params
        else:
            return None


def main():
    parser = argparse.ArgumentParser(description='Optimize RL agent hyperparameters')

    parser.add_argument('--symbol', type=str, default='BTC/USDT',
                        help='Trading pair')
    parser.add_argument('--algorithm', type=str, default='PPO',
                        choices=['PPO', 'A2C', 'DQN', 'SAC'],
                        help='RL algorithm')
    parser.add_argument('--timeframe', type=str, default='1h',
                        help='Timeframe')
    parser.add_argument('--n-trials', type=int, default=50,
                        help='Number of optimization trials')
    parser.add_argument('--timesteps', type=int, default=50000,
                        help='Timesteps per trial')
    parser.add_argument('--db-path', type=str, default='data/params.db',
                        help='Database path')

    args = parser.parse_args()

    optimizer = OptunaOptimizer(
        symbol=args.symbol,
        algorithm=args.algorithm,
        timeframe=args.timeframe,
        n_trials=args.n_trials,
        n_timesteps=args.timesteps,
        db_path=args.db_path
    )

    best_params = optimizer.optimize()


if __name__ == '__main__':
    main()
