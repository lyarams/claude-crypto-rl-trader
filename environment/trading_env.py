"""
Trading Environment using Gymnasium (OpenAI Gym)
Inspired by @notadamking's RLTrader
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict


class TradingEnv(gym.Env):
    """
    Environnement de trading pour l'apprentissage par renforcement.

    Actions:
        0: HOLD (ne rien faire)
        1: BUY (acheter)
        2: SELL (vendre)

    Observation Space:
        - Prix (OHLCV)
        - Indicateurs techniques
        - Position actuelle
        - Balance
        - PnL
    """

    metadata = {'render_modes': ['human']}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000,
        commission: float = 0.001,  # 0.1% commission
        window_size: int = 10,
        normalize_obs: bool = True
    ):
        super().__init__()

        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.commission = commission
        self.window_size = window_size
        self.normalize_obs = normalize_obs

        # Actions: 0=Hold, 1=Buy, 2=Sell
        self.action_space = spaces.Discrete(3)

        # Observation space dimensions
        # OHLCV (5) + indicators (vary) + position info (5)
        n_features = len(df.columns)
        obs_shape = window_size * n_features + 5  # +5 for balance, shares, avg_price, pnl, position_pct

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_shape,),
            dtype=np.float32
        )

        # State variables
        self.current_step = 0
        self.balance = initial_balance
        self.shares_held = 0
        self.avg_buy_price = 0
        self.total_reward = 0
        self.trades = []

        # Metrics
        self.net_worth_history = []
        self.action_history = []

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Réinitialise l'environnement."""
        super().reset(seed=seed)

        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.shares_held = 0
        self.avg_buy_price = 0
        self.total_reward = 0
        self.trades = []
        self.net_worth_history = [self.initial_balance]
        self.action_history = []

        return self._get_observation(), {}

    def _get_observation(self) -> np.ndarray:
        """Construit l'observation pour l'agent."""
        # Récupérer la fenêtre de prix
        frame = self.df.iloc[
            self.current_step - self.window_size:self.current_step
        ].values

        # Flatten la fenêtre
        obs = frame.flatten()

        # Ajouter les informations de position
        current_price = self.df.iloc[self.current_step]['close']
        net_worth = self.balance + self.shares_held * current_price

        position_info = np.array([
            self.balance / self.initial_balance,  # Normalized balance
            self.shares_held * current_price / self.initial_balance,  # Normalized position value
            self.avg_buy_price / current_price if current_price > 0 else 0,  # Relative avg price
            (net_worth - self.initial_balance) / self.initial_balance,  # Normalized PnL
            1.0 if self.shares_held > 0 else 0.0  # Position indicator (has position or not)
        ])

        obs = np.concatenate([obs, position_info])

        return obs.astype(np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Exécute une action dans l'environnement."""
        current_price = self.df.iloc[self.current_step]['close']
        prev_net_worth = self.balance + self.shares_held * current_price

        # Exécuter l'action
        if action == 1:  # BUY
            self._execute_buy(current_price)
        elif action == 2:  # SELL
            self._execute_sell(current_price)
        # action == 0: HOLD (ne rien faire)

        self.action_history.append(action)

        # Calculer la récompense
        new_net_worth = self.balance + self.shares_held * current_price
        reward = self._calculate_reward(prev_net_worth, new_net_worth, action)

        self.total_reward += reward
        self.net_worth_history.append(new_net_worth)

        # Avancer d'un pas
        self.current_step += 1

        # Vérifier si l'épisode est terminé
        terminated = self.current_step >= len(self.df) - 1
        truncated = new_net_worth <= 0  # Faillite

        info = {
            'net_worth': new_net_worth,
            'balance': self.balance,
            'shares_held': self.shares_held,
            'total_reward': self.total_reward,
            'current_step': self.current_step
        }

        return self._get_observation(), reward, terminated, truncated, info

    def _execute_buy(self, price: float):
        """Exécute un achat."""
        if self.balance <= 0:
            return

        # Calculer combien on peut acheter
        max_shares = self.balance / (price * (1 + self.commission))
        shares_to_buy = max_shares * 0.99  # On garde 1% de marge

        if shares_to_buy > 0:
            cost = shares_to_buy * price * (1 + self.commission)

            # Mettre à jour le prix d'achat moyen
            total_cost = self.shares_held * self.avg_buy_price + shares_to_buy * price
            self.shares_held += shares_to_buy
            self.avg_buy_price = total_cost / self.shares_held if self.shares_held > 0 else 0

            self.balance -= cost

            self.trades.append({
                'step': self.current_step,
                'type': 'BUY',
                'price': price,
                'shares': shares_to_buy,
                'cost': cost
            })

    def _execute_sell(self, price: float):
        """Exécute une vente."""
        if self.shares_held <= 0:
            return

        # Vendre toutes les parts
        revenue = self.shares_held * price * (1 - self.commission)

        self.trades.append({
            'step': self.current_step,
            'type': 'SELL',
            'price': price,
            'shares': self.shares_held,
            'revenue': revenue,
            'profit': revenue - (self.shares_held * self.avg_buy_price)
        })

        self.balance += revenue
        self.shares_held = 0
        self.avg_buy_price = 0

    def _calculate_reward(
        self,
        prev_net_worth: float,
        new_net_worth: float,
        action: int
    ) -> float:
        """
        Calcule la récompense.

        Stratégie:
        1. Récompense principale: changement de net worth
        2. Pénalité pour actions inutiles
        3. Bonus pour trades profitables
        """
        # Récompense basée sur le changement de valeur du portefeuille
        net_worth_change = new_net_worth - prev_net_worth
        reward = net_worth_change / self.initial_balance  # Normalized

        # Pénalité pour action BUY/SELL sans effet
        if action == 1 and self.balance <= 0:  # Buy impossible
            reward -= 0.01
        elif action == 2 and self.shares_held <= 0:  # Sell impossible
            reward -= 0.01

        # Bonus si on a fait un trade profitable
        if len(self.trades) > 0 and self.trades[-1]['step'] == self.current_step:
            if self.trades[-1]['type'] == 'SELL' and self.trades[-1]['profit'] > 0:
                reward += 0.02

        return reward

    def render(self, mode='human'):
        """Affiche l'état actuel."""
        current_price = self.df.iloc[self.current_step]['close']
        net_worth = self.balance + self.shares_held * current_price
        profit = net_worth - self.initial_balance
        profit_pct = (profit / self.initial_balance) * 100

        print(f"Step: {self.current_step}")
        print(f"Price: ${current_price:.2f}")
        print(f"Balance: ${self.balance:.2f}")
        print(f"Shares: {self.shares_held:.4f}")
        print(f"Net Worth: ${net_worth:.2f}")
        print(f"Profit: ${profit:.2f} ({profit_pct:.2f}%)")
        print(f"Total Reward: {self.total_reward:.4f}")
        print("-" * 50)

    def get_metrics(self) -> Dict:
        """Retourne les métriques de performance."""
        final_net_worth = self.net_worth_history[-1]
        total_return = (final_net_worth - self.initial_balance) / self.initial_balance

        # Calculer le Sharpe Ratio
        returns = np.diff(self.net_worth_history) / self.net_worth_history[:-1]
        sharpe_ratio = np.mean(returns) / (np.std(returns) + 1e-9) * np.sqrt(252)

        # Maximum Drawdown
        peak = np.maximum.accumulate(self.net_worth_history)
        drawdown = (self.net_worth_history - peak) / peak
        max_drawdown = np.min(drawdown)

        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'final_net_worth': final_net_worth,
            'total_trades': len(self.trades),
            'total_reward': self.total_reward
        }
