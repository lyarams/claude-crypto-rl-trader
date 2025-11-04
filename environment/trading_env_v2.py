"""
Environnement de trading amélioré (V2) - Corrige le problème de BUY-only
Encourage activement les cycles BUY→SELL pour battre @notadamking
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from typing import Dict, Tuple


class TradingEnvV2(gym.Env):
    """
    Environnement de trading avec récompenses améliorées.

    AMÉLIORATIONS PAR RAPPORT À V1:
    1. Récompense pour réaliser des profits (SELL après BUY profitable)
    2. Pénalité pour positions trop longues (encourage les SELL)
    3. Bonus pour diversification des actions
    4. Récompense pour timing optimal (acheter bas, vendre haut)
    """

    metadata = {'render_modes': ['human']}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000,
        commission: float = 0.001,
        window_size: int = 10,
        max_position_duration: int = 50,  # NOUVEAU: max steps avant pénalité
    ):
        super().__init__()

        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.commission = commission
        self.window_size = window_size
        self.max_position_duration = max_position_duration

        # Spaces
        n_features = len(df.columns)
        obs_size = window_size * n_features + 5  # +5 pour position info étendue
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(3)  # 0: HOLD, 1: BUY, 2: SELL

        # State
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.shares_held = 0
        self.avg_buy_price = 0
        self.position_duration = 0  # NOUVEAU: compteur de durée de position
        self.last_action = 0

        self.net_worth_history = [self.initial_balance]
        self.trades = []
        self.action_history = []
        self.total_reward = 0

        # NOUVEAU: Statistiques pour encourager diversité
        self.consecutive_holds = 0
        self.sell_count = 0
        self.profitable_sells = 0

        return self._get_observation(), {}

    def _get_observation(self) -> np.ndarray:
        """Retourne l'observation actuelle."""
        start = self.current_step - self.window_size
        end = self.current_step

        # Frame de données
        frame = self.df.iloc[start:end].values

        # Normaliser la frame
        frame = (frame - np.mean(frame, axis=0)) / (np.std(frame, axis=0) + 1e-8)

        # Flatten
        obs = frame.flatten()

        # Position info étendue
        current_price = self.df.iloc[self.current_step]['close']
        net_worth = self.balance + self.shares_held * current_price

        position_info = np.array([
            self.balance / self.initial_balance,
            self.shares_held * current_price / self.initial_balance,
            self.avg_buy_price / current_price if current_price > 0 else 0,
            (net_worth - self.initial_balance) / self.initial_balance,
            self.position_duration / self.max_position_duration  # NOUVEAU
        ])

        obs = np.concatenate([obs, position_info])

        return obs.astype(np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Exécute une action."""
        current_price = self.df.iloc[self.current_step]['close']
        prev_net_worth = self.balance + self.shares_held * current_price

        # Exécuter l'action
        if action == 1:  # BUY
            self._execute_buy(current_price)
            self.consecutive_holds = 0
        elif action == 2:  # SELL
            self._execute_sell(current_price)
            self.consecutive_holds = 0
        else:  # HOLD
            self.consecutive_holds += 1

        self.action_history.append(action)
        self.last_action = action

        # Incrémenter durée de position
        if self.shares_held > 0:
            self.position_duration += 1
        else:
            self.position_duration = 0

        # Calculer récompense AMÉLIORÉE
        new_net_worth = self.balance + self.shares_held * current_price
        reward = self._calculate_reward_v2(
            prev_net_worth, new_net_worth, action, current_price
        )

        self.total_reward += reward
        self.net_worth_history.append(new_net_worth)

        # Avancer
        self.current_step += 1

        # Terminé?
        terminated = self.current_step >= len(self.df) - 1
        truncated = new_net_worth <= 0

        info = {
            'net_worth': new_net_worth,
            'balance': self.balance,
            'shares_held': self.shares_held,
            'total_reward': self.total_reward,
            'current_step': self.current_step,
            'position_duration': self.position_duration,
            'sell_count': self.sell_count,
            'profitable_sells': self.profitable_sells
        }

        return self._get_observation(), reward, terminated, truncated, info

    def _execute_buy(self, price: float):
        """Exécute un achat."""
        if self.balance <= 0 or self.shares_held > 0:  # Déjà en position
            return

        max_shares = self.balance / (price * (1 + self.commission))
        shares_to_buy = max_shares * 0.99

        if shares_to_buy > 0:
            cost = shares_to_buy * price * (1 + self.commission)

            total_cost = self.shares_held * self.avg_buy_price + shares_to_buy * price
            self.shares_held += shares_to_buy
            self.avg_buy_price = total_cost / self.shares_held if self.shares_held > 0 else 0

            self.balance -= cost
            self.position_duration = 0  # Reset durée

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

        revenue = self.shares_held * price * (1 - self.commission)
        profit = revenue - (self.shares_held * self.avg_buy_price)

        self.trades.append({
            'step': self.current_step,
            'type': 'SELL',
            'price': price,
            'shares': self.shares_held,
            'revenue': revenue,
            'profit': profit
        })

        self.balance += revenue
        self.shares_held = 0
        self.avg_buy_price = 0
        self.position_duration = 0

        # Statistiques
        self.sell_count += 1
        if profit > 0:
            self.profitable_sells += 1

    def _calculate_reward_v2(
        self,
        prev_net_worth: float,
        new_net_worth: float,
        action: int,
        current_price: float
    ) -> float:
        """
        FONCTION DE RÉCOMPENSE AMÉLIORÉE V2

        Objectif: Encourager activement les cycles BUY→SELL profitables
        """
        reward = 0.0

        # 1. Récompense principale: changement de net worth (normalisé)
        net_worth_change = new_net_worth - prev_net_worth
        reward += net_worth_change / self.initial_balance

        # 2. BONUS IMPORTANT pour SELL profitable
        if len(self.trades) > 0 and self.trades[-1]['step'] == self.current_step:
            if self.trades[-1]['type'] == 'SELL':
                profit = self.trades[-1]['profit']
                if profit > 0:
                    # Bonus proportionnel au profit (encourage gros profits)
                    reward += 0.1 * (profit / self.initial_balance)
                else:
                    # Petite pénalité pour vente à perte (mais pas trop pour ne pas décourager)
                    reward -= 0.01

        # 3. PÉNALITÉ pour position trop longue (encourage SELL)
        if self.shares_held > 0:
            if self.position_duration > self.max_position_duration:
                # Pénalité croissante avec la durée
                penalty = 0.001 * (self.position_duration - self.max_position_duration)
                reward -= min(penalty, 0.05)  # Cap à -0.05

        # 4. Pénalité pour actions invalides
        if action == 1 and (self.balance <= 0 or self.shares_held > 0):
            reward -= 0.01
        elif action == 2 and self.shares_held <= 0:
            reward -= 0.01

        # 5. Petite pénalité pour trop de HOLD consécutifs (encourage action)
        if self.consecutive_holds > 10:
            reward -= 0.001 * (self.consecutive_holds - 10)

        # 6. BONUS pour timing optimal
        if self.shares_held > 0:
            # Calculer le profit non réalisé
            unrealized_profit_pct = (current_price - self.avg_buy_price) / self.avg_buy_price

            # Si en grosse plus-value et on SELL = bonus
            if action == 2 and unrealized_profit_pct > 0.05:  # +5% profit
                reward += 0.05

            # Si en grosse moins-value et position trop longue = pénalité
            if unrealized_profit_pct < -0.03 and self.position_duration > 20:
                reward -= 0.02

        return reward

    def render(self, mode='human'):
        """Affiche l'état."""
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
        print(f"Position Duration: {self.position_duration}")
        print(f"Sells: {self.sell_count} (Profitable: {self.profitable_sells})")
        print("-" * 50)

    def get_metrics(self) -> Dict:
        """Métriques de performance."""
        final_net_worth = self.net_worth_history[-1]
        total_return = (final_net_worth - self.initial_balance) / self.initial_balance

        returns = np.diff(self.net_worth_history) / self.net_worth_history[:-1]
        sharpe_ratio = np.mean(returns) / (np.std(returns) + 1e-9) * np.sqrt(252)

        peak = np.maximum.accumulate(self.net_worth_history)
        drawdown = (self.net_worth_history - peak) / peak
        max_drawdown = np.min(drawdown)

        # Calculer win rate
        sell_trades = [t for t in self.trades if t['type'] == 'SELL']
        profitable_trades = [t for t in sell_trades if t.get('profit', 0) > 0]
        win_rate = len(profitable_trades) / len(sell_trades) if sell_trades else 0

        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'final_net_worth': final_net_worth,
            'total_trades': len(self.trades),
            'total_reward': self.total_reward,
            'sell_count': self.sell_count,
            'profitable_sells': self.profitable_sells,
            'win_rate': win_rate
        }
