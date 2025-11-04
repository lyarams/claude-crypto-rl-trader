"""
Système de backtesting pour évaluer les agents de trading
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List
from datetime import datetime
import os


class Backtester:
    """Classe pour backtester les stratégies de trading."""

    def __init__(
        self,
        agent,
        env,
        initial_balance: float = 10000
    ):
        """
        Initialise le backtester.

        Args:
            agent: Agent RL entraîné
            env: Environnement de trading
            initial_balance: Balance initiale
        """
        self.agent = agent
        self.env = env
        self.initial_balance = initial_balance

        # Résultats
        self.results = None
        self.trades = []
        self.equity_curve = []
        self.actions_history = []

    def run(self, deterministic: bool = True) -> Dict:
        """
        Exécute le backtest.

        Args:
            deterministic: Mode déterministe pour les actions

        Returns:
            Dict avec les résultats du backtest
        """
        print("Running backtest...")

        obs, _ = self.env.reset()
        done = False
        step = 0

        self.equity_curve = [self.initial_balance]
        self.trades = []
        self.actions_history = []

        while not done:
            # Prédire l'action
            action, _ = self.agent.predict(obs, deterministic=deterministic)

            # Exécuter l'action
            obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            # Enregistrer
            self.equity_curve.append(info['net_worth'])
            self.actions_history.append(action)

            step += 1

        # Récupérer les trades de l'environnement
        self.trades = self.env.trades

        # Calculer les métriques
        self.results = self._calculate_metrics()

        print("Backtest completed!")

        return self.results

    def _calculate_metrics(self) -> Dict:
        """Calcule les métriques de performance."""
        equity_curve = np.array(self.equity_curve)

        # Return total
        total_return = (equity_curve[-1] - self.initial_balance) / self.initial_balance

        # Returns quotidiens
        returns = np.diff(equity_curve) / equity_curve[:-1]

        # Sharpe Ratio (annualisé)
        if len(returns) > 0 and np.std(returns) > 0:
            sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252)
        else:
            sharpe_ratio = 0

        # Sortino Ratio
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 0 and np.std(downside_returns) > 0:
            sortino_ratio = np.mean(returns) / np.std(downside_returns) * np.sqrt(252)
        else:
            sortino_ratio = 0

        # Maximum Drawdown
        peak = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - peak) / peak
        max_drawdown = np.min(drawdown)

        # Calmar Ratio
        if max_drawdown != 0:
            calmar_ratio = total_return / abs(max_drawdown)
        else:
            calmar_ratio = 0

        # Win rate
        profitable_trades = [t for t in self.trades if t['type'] == 'SELL' and t.get('profit', 0) > 0]
        total_sell_trades = [t for t in self.trades if t['type'] == 'SELL']

        if len(total_sell_trades) > 0:
            win_rate = len(profitable_trades) / len(total_sell_trades)
        else:
            win_rate = 0

        # Profit moyen par trade
        if len(total_sell_trades) > 0:
            avg_profit = np.mean([t.get('profit', 0) for t in total_sell_trades])
        else:
            avg_profit = 0

        # Nombre de trades
        total_trades = len(self.trades)
        buy_trades = len([t for t in self.trades if t['type'] == 'BUY'])
        sell_trades = len([t for t in self.trades if t['type'] == 'SELL'])

        # Distribution des actions
        actions = np.array(self.actions_history)
        action_distribution = {
            'HOLD': np.sum(actions == 0) / len(actions) if len(actions) > 0 else 0,
            'BUY': np.sum(actions == 1) / len(actions) if len(actions) > 0 else 0,
            'SELL': np.sum(actions == 2) / len(actions) if len(actions) > 0 else 0,
        }

        return {
            'total_return': total_return,
            'total_return_pct': total_return * 100,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown * 100,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'win_rate_pct': win_rate * 100,
            'avg_profit_per_trade': avg_profit,
            'total_trades': total_trades,
            'buy_trades': buy_trades,
            'sell_trades': sell_trades,
            'final_equity': equity_curve[-1],
            'action_distribution': action_distribution,
        }

    def print_results(self):
        """Affiche les résultats du backtest."""
        if self.results is None:
            print("No results to display. Run backtest first.")
            return

        print("\n" + "=" * 60)
        print("BACKTEST RESULTS")
        print("=" * 60)

        print("\nPERFORMANCE METRICS")
        print("-" * 60)
        print(f"Initial Balance:        ${self.initial_balance:,.2f}")
        print(f"Final Equity:           ${self.results['final_equity']:,.2f}")
        print(f"Total Return:           {self.results['total_return_pct']:.2f}%")
        print(f"Sharpe Ratio:           {self.results['sharpe_ratio']:.2f}")
        print(f"Sortino Ratio:          {self.results['sortino_ratio']:.2f}")
        print(f"Calmar Ratio:           {self.results['calmar_ratio']:.2f}")
        print(f"Max Drawdown:           {self.results['max_drawdown_pct']:.2f}%")

        print("\nTRADING STATISTICS")
        print("-" * 60)
        print(f"Total Trades:           {self.results['total_trades']}")
        print(f"Buy Trades:             {self.results['buy_trades']}")
        print(f"Sell Trades:            {self.results['sell_trades']}")
        print(f"Win Rate:               {self.results['win_rate_pct']:.2f}%")
        print(f"Avg Profit per Trade:   ${self.results['avg_profit_per_trade']:.2f}")

        print("\nACTION DISTRIBUTION")
        print("-" * 60)
        for action, pct in self.results['action_distribution'].items():
            print(f"{action:8s}:             {pct * 100:.2f}%")

        print("=" * 60 + "\n")

    def plot_results(self, save_path: str = None):
        """
        Visualise les résultats du backtest.

        Args:
            save_path: Chemin pour sauvegarder le graphique
        """
        if self.results is None:
            print("No results to plot. Run backtest first.")
            return

        fig, axes = plt.subplots(3, 1, figsize=(14, 10))
        fig.suptitle('Backtest Results', fontsize=16, fontweight='bold')

        # 1. Equity curve
        ax1 = axes[0]
        ax1.plot(self.equity_curve, linewidth=2, label='Portfolio Value')
        ax1.axhline(y=self.initial_balance, color='gray', linestyle='--', alpha=0.5, label='Initial Balance')
        ax1.set_title('Equity Curve')
        ax1.set_xlabel('Steps')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Annotations pour trades
        for trade in self.trades:
            if trade['type'] == 'BUY':
                ax1.scatter(trade['step'], self.equity_curve[trade['step']],
                           color='green', marker='^', s=100, alpha=0.6)
            elif trade['type'] == 'SELL':
                ax1.scatter(trade['step'], self.equity_curve[trade['step']],
                           color='red', marker='v', s=100, alpha=0.6)

        # 2. Drawdown
        ax2 = axes[1]
        equity = np.array(self.equity_curve)
        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / peak * 100
        ax2.fill_between(range(len(drawdown)), drawdown, 0, color='red', alpha=0.3)
        ax2.plot(drawdown, color='red', linewidth=2)
        ax2.set_title('Drawdown')
        ax2.set_xlabel('Steps')
        ax2.set_ylabel('Drawdown (%)')
        ax2.grid(True, alpha=0.3)

        # 3. Actions distribution
        ax3 = axes[2]
        actions_count = {
            'HOLD': np.sum(np.array(self.actions_history) == 0),
            'BUY': np.sum(np.array(self.actions_history) == 1),
            'SELL': np.sum(np.array(self.actions_history) == 2),
        }
        colors = ['gray', 'green', 'red']
        ax3.bar(actions_count.keys(), actions_count.values(), color=colors, alpha=0.7)
        ax3.set_title('Action Distribution')
        ax3.set_xlabel('Action')
        ax3.set_ylabel('Count')
        ax3.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")

        plt.show()

    def export_trades(self, path: str):
        """
        Exporte les trades dans un fichier CSV.

        Args:
            path: Chemin du fichier CSV
        """
        if not self.trades:
            print("No trades to export.")
            return

        df = pd.DataFrame(self.trades)
        df.to_csv(path, index=False)
        print(f"Trades exported to: {path}")

    def compare_with_buy_hold(self, df: pd.DataFrame) -> Dict:
        """
        Compare avec la stratégie Buy & Hold.

        Args:
            df: DataFrame avec les prix

        Returns:
            Dict avec la comparaison
        """
        # Stratégie Buy & Hold
        first_price = df.iloc[0]['close']
        last_price = df.iloc[-1]['close']
        buy_hold_return = (last_price - first_price) / first_price

        # Notre stratégie
        our_return = self.results['total_return']

        # Calcul de l'alpha
        alpha = our_return - buy_hold_return

        return {
            'buy_hold_return': buy_hold_return,
            'buy_hold_return_pct': buy_hold_return * 100,
            'our_return': our_return,
            'our_return_pct': our_return * 100,
            'alpha': alpha,
            'alpha_pct': alpha * 100,
            'outperformance': our_return > buy_hold_return
        }
