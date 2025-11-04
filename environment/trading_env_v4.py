"""
Environnement de trading V4 - SHORT SELLING + Progressive Sortino Rewards

INNOVATIONS V4:
1. SHORT SELLING: Actions 0=HOLD, 1=BUY/LONG, 2=SELL/SHORT
2. Récompenses progressives basées sur Sortino >1.0
3. Bonus croissant: Sortino 1.0→1.5→2.0→3.0+
4. Protection contre Bear markets via short positions
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from typing import Dict, Tuple


class TradingEnvV4(gym.Env):
    """
    Environnement de trading avec SHORT SELLING et récompenses progressives Sortino.

    ACTIONS:
    - 0: HOLD (ne rien faire)
    - 1: BUY/LONG (position longue - parie sur hausse)
    - 2: SELL/SHORT (position courte - parie sur baisse)

    RÉCOMPENSES PROGRESSIVES SORTINO:
    - Sortino < 1.0: Récompense normale
    - Sortino 1.0-1.5: +10% bonus
    - Sortino 1.5-2.0: +25% bonus
    - Sortino 2.0-3.0: +50% bonus
    - Sortino > 3.0: +100% bonus
    """

    metadata = {'render_modes': ['human']}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance: float = 10000,
        commission: float = 0.001,
        window_size: int = 10,
        max_position_duration: int = 50,
        enable_shorting: bool = True,  # NOUVEAU: activer short selling
    ):
        super().__init__()

        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.commission = commission
        self.window_size = window_size
        self.max_position_duration = max_position_duration
        self.enable_shorting = enable_shorting

        # Spaces
        n_features = len(df.columns)
        obs_size = window_size * n_features + 6  # +6 pour position info (ajout short info)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(3)  # 0: HOLD, 1: LONG, 2: SHORT

        # State
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.shares_held = 0  # Positif = LONG, Négatif = SHORT
        self.avg_entry_price = 0
        self.position_duration = 0
        self.last_action = 0

        self.net_worth_history = [self.initial_balance]
        self.trades = []
        self.action_history = []
        self.total_reward = 0

        # Pour calcul Sortino en temps réel
        self.returns_history = []
        self.downside_returns = []

        # Statistiques
        self.consecutive_holds = 0
        self.long_count = 0
        self.short_count = 0
        self.profitable_trades = 0
        self.total_trades = 0

        return self._get_observation(), {}

    def _get_observation(self) -> np.ndarray:
        """Retourne l'observation actuelle avec info short/long."""
        start = self.current_step - self.window_size
        end = self.current_step

        # Frame de données
        frame = self.df.iloc[start:end].values

        # Normaliser la frame
        frame = (frame - np.mean(frame, axis=0)) / (np.std(frame, axis=0) + 1e-8)

        # Flatten
        obs = frame.flatten()

        # Position info étendue avec SHORT
        current_price = self.df.iloc[self.current_step]['close']
        net_worth = self._calculate_net_worth(current_price)

        # Position type: 1 = LONG, -1 = SHORT, 0 = FLAT
        position_type = np.sign(self.shares_held)

        position_info = np.array([
            self.balance / self.initial_balance,
            abs(self.shares_held) * current_price / self.initial_balance,
            position_type,  # NOUVEAU: -1 (SHORT), 0 (FLAT), +1 (LONG)
            self.avg_entry_price / current_price if current_price > 0 else 0,
            (net_worth - self.initial_balance) / self.initial_balance,
            self.position_duration / self.max_position_duration
        ])

        obs = np.concatenate([obs, position_info])
        return obs.astype(np.float32)

    def _calculate_net_worth(self, current_price: float) -> float:
        """
        Calcule la valeur nette incluant positions SHORT.

        LONG: net_worth = balance + shares * price
        SHORT: net_worth = balance + (entry_price - current_price) * |shares|
        """
        if self.shares_held == 0:
            return self.balance

        if self.shares_held > 0:  # LONG position
            return self.balance + self.shares_held * current_price
        else:  # SHORT position
            # Profit SHORT = (prix d'entrée - prix actuel) * nombre de shares
            short_pnl = (self.avg_entry_price - current_price) * abs(self.shares_held)
            return self.balance + short_pnl

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute une action de trading avec support SHORT."""
        current_price = self.df.iloc[self.current_step]['close']
        prev_net_worth = self._calculate_net_worth(current_price)

        # Execute action
        self._execute_action(action, current_price)

        # Move to next step
        self.current_step += 1
        done = self.current_step >= len(self.df) - 1

        # Calculate new net worth
        if not done:
            new_price = self.df.iloc[self.current_step]['close']
            new_net_worth = self._calculate_net_worth(new_price)
        else:
            new_net_worth = self._calculate_net_worth(current_price)

        self.net_worth_history.append(new_net_worth)
        self.action_history.append(action)

        # Calculate reward with progressive Sortino bonus
        reward = self._calculate_reward_v4(
            prev_net_worth,
            new_net_worth,
            action,
            current_price
        )

        self.total_reward += reward

        # Update position duration
        if self.shares_held != 0:
            self.position_duration += 1
        else:
            self.position_duration = 0

        # Update consecutive holds
        if action == 0:
            self.consecutive_holds += 1
        else:
            self.consecutive_holds = 0

        self.last_action = action

        obs = self._get_observation()
        info = {
            'net_worth': new_net_worth,
            'balance': self.balance,
            'shares_held': self.shares_held,
            'position_type': 'LONG' if self.shares_held > 0 else 'SHORT' if self.shares_held < 0 else 'FLAT',
            'total_reward': self.total_reward,
            'sortino_ratio': self._calculate_sortino_ratio()
        }

        return obs, reward, done, False, info

    def _execute_action(self, action: int, current_price: float):
        """
        Execute l'action de trading avec support SHORT.

        Actions:
        - 0: HOLD
        - 1: BUY/LONG (ferme SHORT si existant, ouvre LONG)
        - 2: SELL/SHORT (ferme LONG si existant, ouvre SHORT)
        """
        if action == 0:  # HOLD
            return

        commission_cost = 0

        if action == 1:  # BUY/LONG
            if self.shares_held < 0:  # Fermer position SHORT
                # Profit/Loss SHORT = (entry_price - current_price) * |shares|
                pnl = (self.avg_entry_price - current_price) * abs(self.shares_held)
                commission_cost = current_price * abs(self.shares_held) * self.commission

                self.balance += pnl - commission_cost

                if pnl > 0:
                    self.profitable_trades += 1

                self.trades.append({
                    'type': 'CLOSE_SHORT',
                    'shares': abs(self.shares_held),
                    'entry_price': self.avg_entry_price,
                    'exit_price': current_price,
                    'pnl': pnl,
                    'commission': commission_cost,
                    'step': self.current_step
                })

                self.total_trades += 1
                self.shares_held = 0
                self.avg_entry_price = 0

            # Ouvrir position LONG si balance disponible
            if self.balance > 0:  # Juste vérifier qu'on a de l'argent
                # Calculer max shares SANS arrondir (permet fractions)
                max_shares = self.balance / (current_price * (1 + self.commission))
                shares_to_buy = max_shares * 0.99  # 99% pour safety margin

                if shares_to_buy > 0.0001:  # Minimum 0.0001 shares
                    commission_cost = current_price * shares_to_buy * self.commission
                    total_cost = current_price * shares_to_buy + commission_cost

                    self.balance -= total_cost
                    self.shares_held = shares_to_buy
                    self.avg_entry_price = current_price
                    self.long_count += 1

                    self.trades.append({
                        'type': 'OPEN_LONG',
                        'shares': shares_to_buy,
                        'entry_price': current_price,
                        'commission': commission_cost,
                        'step': self.current_step
                    })

        elif action == 2:  # SELL/SHORT
            if self.shares_held > 0:  # Fermer position LONG
                # Profit/Loss LONG = (current_price - entry_price) * shares
                pnl = (current_price - self.avg_entry_price) * self.shares_held
                commission_cost = current_price * self.shares_held * self.commission

                self.balance += current_price * self.shares_held - commission_cost

                if pnl > 0:
                    self.profitable_trades += 1

                self.trades.append({
                    'type': 'CLOSE_LONG',
                    'shares': self.shares_held,
                    'entry_price': self.avg_entry_price,
                    'exit_price': current_price,
                    'pnl': pnl,
                    'commission': commission_cost,
                    'step': self.current_step
                })

                self.total_trades += 1
                self.shares_held = 0
                self.avg_entry_price = 0

            # Ouvrir position SHORT si shorting activé et balance disponible
            if self.enable_shorting and self.balance > 0:  # Juste vérifier qu'on a de l'argent
                # Pour short: on utilise le balance comme marge (collateral)
                # On peut shorter jusqu'à 50% de notre balance (leverage 2x)
                max_short_value = self.balance * 0.5
                max_shares = max_short_value / current_price
                shares_to_short = max_shares * 0.99  # 99% pour safety margin

                if shares_to_short > 0.0001:  # Minimum 0.0001 shares
                    commission_cost = current_price * shares_to_short * self.commission

                    # SHORT: on ne touche PAS au balance (c'est la marge)
                    # Le P&L sera calculé lors du CLOSE: (entry_price - exit_price) * shares
                    self.balance -= commission_cost  # Seulement la commission
                    self.shares_held = -shares_to_short  # NÉGATIF = SHORT
                    self.avg_entry_price = current_price
                    self.short_count += 1

                    self.trades.append({
                        'type': 'OPEN_SHORT',
                        'shares': shares_to_short,
                        'entry_price': current_price,
                        'commission': commission_cost,
                        'step': self.current_step
                    })

    def _calculate_sortino_ratio(self) -> float:
        """Calcule le ratio de Sortino en temps réel."""
        if len(self.net_worth_history) < 2:
            return 0.0

        # Calcul des returns
        returns = np.diff(self.net_worth_history) / self.net_worth_history[:-1]

        if len(returns) == 0:
            return 0.0

        # Mean return
        mean_return = np.mean(returns)

        # Downside deviation (seulement les returns négatifs)
        downside_returns = returns[returns < 0]

        if len(downside_returns) == 0:
            return 10.0  # Pas de downside = excellent

        downside_std = np.std(downside_returns)

        if downside_std == 0:
            return 10.0

        sortino = mean_return / downside_std

        # Annualisé (supposant 252 jours de trading)
        sortino_annualized = sortino * np.sqrt(252)

        return sortino_annualized

    def _calculate_progressive_sortino_bonus(self, base_reward: float) -> float:
        """
        Applique un bonus progressif basé sur le Sortino ratio.

        Sortino < 1.0: bonus 0%
        Sortino 1.0-1.5: bonus +10%
        Sortino 1.5-2.0: bonus +25%
        Sortino 2.0-3.0: bonus +50%
        Sortino > 3.0: bonus +100%
        """
        sortino = self._calculate_sortino_ratio()

        if sortino < 1.0:
            multiplier = 1.0
        elif sortino < 1.5:
            multiplier = 1.10
        elif sortino < 2.0:
            multiplier = 1.25
        elif sortino < 3.0:
            multiplier = 1.50
        else:
            multiplier = 2.0

        return base_reward * multiplier

    def _calculate_reward_v4(
        self,
        prev_net_worth: float,
        new_net_worth: float,
        action: int,
        current_price: float
    ) -> float:
        """
        Fonction de récompense V4 avec SHORT selling et bonus Sortino progressif.

        APPROCHE:
        1. Récompenses FORTES de base (comme V2 qui fonctionne)
        2. Bonus Sortino progressif ADDITIONNEL (pas multiplicateur)
        """
        reward = 0.0

        # 1. Récompense principale: changement de net worth (normalisé)
        net_worth_change = new_net_worth - prev_net_worth
        reward += net_worth_change / self.initial_balance

        # 2. BONUS FORT pour trades profitables (LONG ou SHORT)
        if len(self.trades) > 0:
            last_trade = self.trades[-1]
            if last_trade['step'] == self.current_step:
                if last_trade['type'] in ['CLOSE_LONG', 'CLOSE_SHORT']:
                    if last_trade['pnl'] > 0:
                        # GROS bonus pour profit réalisé (comme V2)
                        reward += 0.1 * (last_trade['pnl'] / self.initial_balance)
                    else:
                        # Petite pénalité pour trade à perte
                        reward -= 0.01

        # 3. PÉNALITÉ pour position trop longue
        if self.shares_held != 0:  # LONG ou SHORT
            if self.position_duration > self.max_position_duration:
                penalty = 0.001 * (self.position_duration - self.max_position_duration)
                reward -= min(penalty, 0.05)

        # 4. Pénalité pour trop de HOLD consécutifs
        if self.consecutive_holds > 10:
            reward -= 0.001 * (self.consecutive_holds - 10)

        # 5. Bonus unrealized profit (encourage holding winners)
        if self.shares_held != 0:
            if self.shares_held > 0:  # LONG
                unrealized_pnl = (current_price - self.avg_entry_price) * self.shares_held
            else:  # SHORT
                unrealized_pnl = (self.avg_entry_price - current_price) * abs(self.shares_held)

            unrealized_pct = unrealized_pnl / self.initial_balance

            # Petit bonus pour profit non réalisé positif
            if unrealized_pct > 0.02:  # >2% profit
                reward += 0.005

        # 6. NOUVEAU: Bonus Sortino progressif ADDITIONNEL
        sortino = self._calculate_sortino_ratio()

        # Bonus ADDITIONNEL basé sur Sortino (pas multiplicateur!)
        if sortino >= 3.0:
            reward += 0.05  # +0.05 bonus si Sortino excellent
        elif sortino >= 2.0:
            reward += 0.03  # +0.03 bonus si Sortino très bon
        elif sortino >= 1.5:
            reward += 0.02  # +0.02 bonus si Sortino bon
        elif sortino >= 1.0:
            reward += 0.01  # +0.01 bonus si Sortino acceptable

        return reward

    def render(self, mode='human'):
        """Affiche l'état actuel."""
        current_price = self.df.iloc[self.current_step]['close']
        net_worth = self._calculate_net_worth(current_price)
        profit = net_worth - self.initial_balance
        profit_pct = (profit / self.initial_balance) * 100

        position = 'FLAT'
        if self.shares_held > 0:
            position = f'LONG {self.shares_held}'
        elif self.shares_held < 0:
            position = f'SHORT {abs(self.shares_held)}'

        sortino = self._calculate_sortino_ratio()

        print(f"Step: {self.current_step}")
        print(f"Net Worth: ${net_worth:.2f} ({profit_pct:+.2f}%)")
        print(f"Balance: ${self.balance:.2f}")
        print(f"Position: {position}")
        print(f"Price: ${current_price:.2f}")
        print(f"Sortino: {sortino:.3f}")
        print(f"Trades: {self.total_trades} (LONG: {self.long_count}, SHORT: {self.short_count})")
        print(f"Win Rate: {(self.profitable_trades / max(self.total_trades, 1)) * 100:.1f}%")
        print("-" * 50)
