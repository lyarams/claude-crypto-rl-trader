"""
TradingEnvV3 - Reward function agressive pour maximiser le trading actif
Objectif: Atteindre 118% return en encourageant fortement les positions
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from typing import Dict, Tuple


class TradingEnvV3(gym.Env):
    """
    Environnement V3 avec reward function ultra-agressive.

    CHANGEMENTS vs V2:
    1. Reward proportionnelle au profit (pas flat)
    2. Forte pénalité pour HOLD prolongé
    3. Bonus massif pour séquences BUY→SELL profitables
    4. Pénalité pour ne pas utiliser le capital
    5. Reward basée sur Sortino ratio réalisé
    """

    metadata = {'render_modes': ['human']}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000,
        commission: float = 0.001,
        window_size: int = 10,
        max_hold_steps: int = 20,  # Pénalité si HOLD trop longtemps
        min_position_size: float = 0.3,  # Min 30% du capital utilisé
    ):
        super().__init__()

        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.commission = commission
        self.window_size = window_size
        self.max_hold_steps = max_hold_steps
        self.min_position_size = min_position_size

        # Spaces
        n_features = len(df.columns)
        obs_size = window_size * n_features + 7  # Extended position info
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
        self.position_duration = 0
        self.last_action = 0
        self.consecutive_holds = 0

        self.net_worth_history = [self.initial_balance]
        self.trades = []
        self.action_history = []
        self.total_reward = 0

        # V3: Track pour Sortino calculation
        self.returns_history = []
        self.profitable_trades_streak = 0

        return self._get_observation(), {}

    def _get_observation(self) -> np.ndarray:
        """Observation étendue avec plus d'info sur position."""
        start = self.current_step - self.window_size
        end = self.current_step

        frame = self.df.iloc[start:end].values
        frame = (frame - np.mean(frame, axis=0)) / (np.std(frame, axis=0) + 1e-8)
        obs = frame.flatten()

        current_price = self.df.iloc[self.current_step]['close']
        net_worth = self.balance + self.shares_held * current_price

        # Position info étendue (7 features)
        position_info = np.array([
            self.balance / self.initial_balance,
            self.shares_held * current_price / self.initial_balance,
            self.avg_buy_price / current_price if current_price > 0 else 0,
            (net_worth - self.initial_balance) / self.initial_balance,
            self.position_duration / self.max_hold_steps,
            self.consecutive_holds / 10.0,  # Normalized
            self.profitable_trades_streak / 5.0  # Normalized
        ])

        obs = np.concatenate([obs, position_info])
        return obs.astype(np.float32)

    def _calculate_reward(self, prev_net_worth, new_net_worth, action, current_price) -> float:
        """
        Reward function V3 - Ultra-agressive pour encourager trading.
        """
        reward = 0.0

        # 1. REWARD PRINCIPAL: Changement de net worth (proportionnel!)
        net_worth_change = new_net_worth - prev_net_worth
        net_worth_change_pct = net_worth_change / self.initial_balance

        # Amplifier le signal: reward proportionnelle au gain
        reward += net_worth_change_pct * 10.0  # x10 amplification

        # 2. BONUS MASSIF pour SELL profitable
        if len(self.trades) > 0 and self.trades[-1]['step'] == self.current_step:
            if self.trades[-1]['type'] == 'SELL':
                profit = self.trades[-1]['profit']
                profit_pct = profit / self.initial_balance

                if profit > 0:
                    # Bonus proportionnel au profit (pas flat!)
                    bonus = profit_pct * 50.0  # x50 bonus!
                    reward += bonus

                    # Bonus streak
                    self.profitable_trades_streak += 1
                    reward += self.profitable_trades_streak * 0.1

                else:
                    # Petite pénalité pour SELL non profitable
                    reward -= abs(profit_pct) * 5.0
                    self.profitable_trades_streak = 0

        # 3. PÉNALITÉ FORTE pour HOLD prolongé
        if action == 0:  # HOLD
            self.consecutive_holds += 1

            # Pénalité exponentielle
            hold_penalty = (self.consecutive_holds / self.max_hold_steps) ** 2
            reward -= hold_penalty * 0.5

            # Pénalité massive si trop de HOLDs
            if self.consecutive_holds > self.max_hold_steps:
                reward -= 1.0

        else:
            self.consecutive_holds = 0

        # 4. PÉNALITÉ pour capital inutilisé
        if self.shares_held == 0:  # Pas de position
            # Pénaliser si on n'utilise pas le capital
            idle_penalty = 0.01 * (self.current_step / 100)  # Augmente avec le temps
            reward -= idle_penalty

        # 5. BONUS pour position bien dimensionnée
        if self.shares_held > 0:
            position_size = (self.shares_held * current_price) / new_net_worth

            if position_size >= self.min_position_size:
                reward += 0.05  # Bonus pour position significative
            else:
                reward -= 0.02  # Pénalité pour position trop petite

        # 6. BONUS pour timing optimal (acheter bas, vendre haut)
        if self.shares_held > 0:
            unrealized_profit_pct = (current_price - self.avg_buy_price) / self.avg_buy_price

            if action == 2 and unrealized_profit_pct > 0.03:  # SELL avec profit >3%
                reward += unrealized_profit_pct * 20.0  # Bonus pour bon timing

            # Encourager SELL si profit élevé
            if unrealized_profit_pct > 0.10:  # Profit >10%
                if action == 2:  # SELL
                    reward += 0.5
                elif action == 0:  # HOLD au lieu de SELL
                    reward -= 0.2  # Pénalité pour ne pas prendre profit

        # 7. BONUS pour Sortino ratio élevé
        if len(self.returns_history) > 10:
            returns = np.array(self.returns_history[-10:])
            downside_returns = returns[returns < 0]

            if len(downside_returns) > 0:
                sortino = np.mean(returns) / (np.std(downside_returns) + 1e-8)
                reward += sortino * 0.1

        # 8. PÉNALITÉ pour drawdown excessif
        if new_net_worth < self.initial_balance * 0.7:  # -30% drawdown
            reward -= 1.0

        # Limiter les rewards extrêmes
        reward = np.clip(reward, -10.0, 10.0)

        return reward

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute action dans l'environnement."""
        current_price = self.df.iloc[self.current_step]['close']
        prev_net_worth = self.balance + self.shares_held * current_price

        # Execute action
        if action == 1:  # BUY
            if self.balance > 0 and self.shares_held == 0:
                # Acheter avec tout le capital disponible
                shares_to_buy = self.balance / (current_price * (1 + self.commission))
                cost = shares_to_buy * current_price * (1 + self.commission)

                self.shares_held = shares_to_buy
                self.balance -= cost
                self.avg_buy_price = current_price
                self.position_duration = 0

                self.trades.append({
                    'step': self.current_step,
                    'type': 'BUY',
                    'price': current_price,
                    'shares': shares_to_buy,
                    'cost': cost
                })

        elif action == 2:  # SELL
            if self.shares_held > 0:
                revenue = self.shares_held * current_price * (1 - self.commission)
                profit = revenue - (self.shares_held * self.avg_buy_price)

                self.balance += revenue
                self.shares_held = 0
                self.position_duration = 0

                self.trades.append({
                    'step': self.current_step,
                    'type': 'SELL',
                    'price': current_price,
                    'revenue': revenue,
                    'profit': profit
                })

        if self.shares_held > 0:
            self.position_duration += 1

        # Calculate new net worth
        new_net_worth = self.balance + self.shares_held * current_price
        self.net_worth_history.append(new_net_worth)

        # Track returns for Sortino
        step_return = (new_net_worth - prev_net_worth) / prev_net_worth
        self.returns_history.append(step_return)

        # Calculate reward
        reward = self._calculate_reward(prev_net_worth, new_net_worth, action, current_price)
        self.total_reward += reward

        # Store action
        self.action_history.append(action)
        self.last_action = action

        # Move to next step
        self.current_step += 1

        # Check if done
        done = self.current_step >= len(self.df) - 1
        truncated = False

        # Info dict
        info = {
            'net_worth': new_net_worth,
            'balance': self.balance,
            'shares_held': self.shares_held,
            'total_reward': self.total_reward,
            'action': action
        }

        return self._get_observation(), reward, done, truncated, info

    def get_metrics(self) -> Dict:
        """Calculate métriques de performance."""
        final_net_worth = self.net_worth_history[-1]
        total_return = (final_net_worth - self.initial_balance) / self.initial_balance

        returns = np.diff(self.net_worth_history) / self.net_worth_history[:-1]
        sharpe_ratio = np.mean(returns) / (np.std(returns) + 1e-8) if len(returns) > 0 else 0

        # Sortino
        downside_returns = returns[returns < 0]
        sortino_ratio = np.mean(returns) / (np.std(downside_returns) + 1e-8) if len(downside_returns) > 0 else 0

        # Max drawdown
        peaks = np.maximum.accumulate(self.net_worth_history)
        drawdowns = (self.net_worth_history - peaks) / peaks
        max_drawdown = np.min(drawdowns) if len(drawdowns) > 0 else 0

        # Trades
        total_trades = len(self.trades)
        profitable_trades = sum(1 for t in self.trades if t.get('profit', 0) > 0)
        win_rate = profitable_trades / total_trades if total_trades > 0 else 0

        return {
            'final_net_worth': final_net_worth,
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'total_trades': total_trades,
            'profitable_trades': profitable_trades,
            'win_rate': win_rate
        }
