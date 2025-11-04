"""
Module pour les agents de Reinforcement Learning
Utilise Stable-Baselines3 (PPO, A2C, DQN)
"""

from stable_baselines3 import PPO, A2C, DQN, SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
import numpy as np
import os
from typing import Optional, Dict, Any
import gymnasium as gym


class TradingCallback(BaseCallback):
    """Callback personnalisé pour suivre l'entraînement."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []

    def _on_step(self) -> bool:
        # Récupérer les infos de l'environnement
        if len(self.locals.get('infos', [])) > 0:
            info = self.locals['infos'][0]
            if 'episode' in info:
                self.episode_rewards.append(info['episode']['r'])
                self.episode_lengths.append(info['episode']['l'])

                if self.verbose > 0 and len(self.episode_rewards) % 10 == 0:
                    mean_reward = np.mean(self.episode_rewards[-10:])
                    print(f"Episode {len(self.episode_rewards)}: Mean reward: {mean_reward:.2f}")

        return True


class RLAgent:
    """
    Classe wrapper pour les agents de Reinforcement Learning.

    Supporte: PPO, A2C, DQN, SAC
    """

    ALGORITHMS = {
        'PPO': PPO,
        'A2C': A2C,
        'DQN': DQN,
        'SAC': SAC
    }

    def __init__(
        self,
        env: gym.Env,
        algorithm: str = 'PPO',
        policy: str = 'MlpPolicy',
        verbose: int = 1,
        **kwargs
    ):
        """
        Initialise l'agent RL.

        Args:
            env: Environnement Gym
            algorithm: Algorithme à utiliser (PPO, A2C, DQN, SAC)
            policy: Type de politique (MlpPolicy, CnnPolicy, etc.)
            verbose: Niveau de verbosité
            **kwargs: Arguments supplémentaires pour l'algorithme
        """
        if algorithm not in self.ALGORITHMS:
            raise ValueError(f"Algorithm {algorithm} not supported. Choose from {list(self.ALGORITHMS.keys())}")

        self.algorithm_name = algorithm
        self.env = env
        self.policy = policy

        # Créer l'agent
        algorithm_class = self.ALGORITHMS[algorithm]

        # Paramètres par défaut optimisés
        default_params = self._get_default_params(algorithm)
        default_params.update(kwargs)

        self.model = algorithm_class(
            policy,
            env,
            verbose=verbose,
            **default_params
        )

    def _get_default_params(self, algorithm: str) -> Dict[str, Any]:
        """Retourne les paramètres par défaut optimisés pour chaque algorithme."""

        if algorithm == 'PPO':
            return {
                'learning_rate': 0.0003,
                'n_steps': 2048,
                'batch_size': 64,
                'n_epochs': 10,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_range': 0.2,
                'ent_coef': 0.01,
            }

        elif algorithm == 'A2C':
            return {
                'learning_rate': 0.0007,
                'n_steps': 5,
                'gamma': 0.99,
                'gae_lambda': 1.0,
                'ent_coef': 0.01,
            }

        elif algorithm == 'DQN':
            return {
                'learning_rate': 0.0001,
                'buffer_size': 10000,
                'learning_starts': 1000,
                'batch_size': 32,
                'gamma': 0.99,
                'exploration_fraction': 0.1,
                'exploration_final_eps': 0.05,
            }

        elif algorithm == 'SAC':
            return {
                'learning_rate': 0.0003,
                'buffer_size': 10000,
                'batch_size': 256,
                'gamma': 0.99,
                'tau': 0.005,
            }

        return {}

    def train(
        self,
        total_timesteps: int,
        callback: Optional[BaseCallback] = None,
        log_interval: int = 10
    ):
        """
        Entraîne l'agent.

        Args:
            total_timesteps: Nombre total de pas d'entraînement
            callback: Callback personnalisé
            log_interval: Intervalle de log
        """
        if callback is None:
            callback = TradingCallback(verbose=1)

        print(f"Training {self.algorithm_name} agent for {total_timesteps} timesteps...")

        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval
        )

        print("Training completed!")

    def predict(self, observation, deterministic: bool = True):
        """
        Prédit une action.

        Args:
            observation: Observation de l'environnement
            deterministic: Si True, retourne l'action la plus probable

        Returns:
            Tuple (action, state)
        """
        return self.model.predict(observation, deterministic=deterministic)

    def save(self, path: str):
        """Sauvegarde le modèle."""
        self.model.save(path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """Charge un modèle sauvegardé."""
        algorithm_class = self.ALGORITHMS[self.algorithm_name]
        self.model = algorithm_class.load(path, env=self.env)
        print(f"Model loaded from {path}")

    def evaluate(self, env: gym.Env, n_episodes: int = 10) -> Dict:
        """
        Évalue l'agent sur un environnement.

        Args:
            env: Environnement d'évaluation
            n_episodes: Nombre d'épisodes

        Returns:
            Dict avec les métriques d'évaluation
        """
        episode_rewards = []
        episode_lengths = []

        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            episode_reward = 0
            steps = 0

            while not done:
                action, _ = self.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                episode_reward += reward
                steps += 1

            episode_rewards.append(episode_reward)
            episode_lengths.append(steps)

            print(f"Episode {episode + 1}/{n_episodes}: Reward: {episode_reward:.2f}, Steps: {steps}")

        return {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'episodes': n_episodes
        }


def create_agent(
    env: gym.Env,
    algorithm: str = 'PPO',
    **kwargs
) -> RLAgent:
    """
    Factory function pour créer un agent.

    Args:
        env: Environnement Gym
        algorithm: Algorithme (PPO, A2C, DQN, SAC)
        **kwargs: Arguments supplémentaires

    Returns:
        Instance de RLAgent
    """
    return RLAgent(env, algorithm=algorithm, **kwargs)


class EnsembleAgent:
    """
    Agent ensemble qui combine plusieurs modèles.
    Utile pour améliorer la robustesse des prédictions.
    """

    def __init__(self, agents: list[RLAgent], voting: str = 'majority'):
        """
        Initialise l'agent ensemble.

        Args:
            agents: Liste d'agents RL
            voting: Type de vote ('majority', 'weighted')
        """
        self.agents = agents
        self.voting = voting
        self.weights = np.ones(len(agents)) / len(agents)

    def predict(self, observation, deterministic: bool = True):
        """
        Prédit en utilisant tous les agents.

        Args:
            observation: Observation de l'environnement
            deterministic: Mode déterministe

        Returns:
            Action consensus
        """
        actions = []

        for agent in self.agents:
            action, _ = agent.predict(observation, deterministic)
            actions.append(action)

        if self.voting == 'majority':
            # Vote majoritaire
            unique, counts = np.unique(actions, return_counts=True)
            return unique[np.argmax(counts)], None

        elif self.voting == 'weighted':
            # Vote pondéré
            weighted_votes = {}
            for action, weight in zip(actions, self.weights):
                weighted_votes[action] = weighted_votes.get(action, 0) + weight

            best_action = max(weighted_votes, key=weighted_votes.get)
            return best_action, None

        return actions[0], None

    def set_weights(self, weights: np.ndarray):
        """Définit les poids pour le vote pondéré."""
        assert len(weights) == len(self.agents), "Weights must match number of agents"
        self.weights = weights / np.sum(weights)  # Normaliser
