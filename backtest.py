"""
Script pour backtester un modèle entraîné
"""

import argparse
from datetime import datetime, timedelta

from environment import TradingEnv
from agents import RLAgent
from utils import DataLoader
from backtesting import Backtester


def backtest_model(
    model_path: str,
    symbol: str = 'BTC/USDT',
    algorithm: str = 'PPO',
    timeframe: str = '1h',
    initial_balance: float = 10000,
    save_plot: bool = True
):
    """
    Backtest un modèle entraîné.

    Args:
        model_path: Chemin du modèle
        symbol: Paire de trading
        algorithm: Algorithme RL
        timeframe: Période
        initial_balance: Balance initiale
        save_plot: Sauvegarder les graphiques
    """
    print("=" * 60)
    print(f"Backtesting {algorithm} model on {symbol}")
    print("=" * 60)

    # Charger les données de test
    print("\n1. Loading test data...")
    data_loader = DataLoader(exchange_name='binance')

    since = datetime.now() - timedelta(days=90)
    train_df, test_df = data_loader.prepare_data(
        symbol=symbol,
        timeframe=timeframe,
        since=since,
        limit=5000,
        train_split=0.8
    )

    print(f"   Test data: {len(test_df)} samples")

    # Créer l'environnement de test
    print("\n2. Creating test environment...")
    test_env = TradingEnv(
        df=test_df,
        initial_balance=initial_balance,
        commission=0.001,
        window_size=10
    )

    # Charger l'agent
    print(f"\n3. Loading agent from {model_path}...")
    agent = RLAgent(
        env=test_env,
        algorithm=algorithm,
        verbose=0
    )
    agent.load(model_path)

    # Créer le backtester
    print("\n4. Running backtest...")
    backtester = Backtester(agent, test_env, initial_balance)

    # Exécuter le backtest
    results = backtester.run(deterministic=True)

    # Afficher les résultats
    backtester.print_results()

    # Comparer avec Buy & Hold
    print("\n" + "=" * 60)
    print("COMPARISON WITH BUY & HOLD")
    print("=" * 60)
    comparison = backtester.compare_with_buy_hold(test_df)
    print(f"Buy & Hold Return:      {comparison['buy_hold_return_pct']:.2f}%")
    print(f"Our Strategy Return:    {comparison['our_return_pct']:.2f}%")
    print(f"Alpha:                  {comparison['alpha_pct']:.2f}%")
    print(f"Outperformance:         {'YES' if comparison['outperformance'] else 'NO'}")
    print("=" * 60)

    # Sauvegarder les graphiques
    if save_plot:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        plot_path = f"results/backtest_{symbol.replace('/', '_')}_{timestamp}.png"
        backtester.plot_results(save_path=plot_path)

    # Exporter les trades
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    trades_path = f"results/trades_{symbol.replace('/', '_')}_{timestamp}.csv"
    backtester.export_trades(trades_path)

    return results


def main():
    parser = argparse.ArgumentParser(description='Backtest a trained RL trading agent')

    parser.add_argument('--model', type=str, required=True,
                        help='Path to the trained model')
    parser.add_argument('--symbol', type=str, default='BTC/USDT',
                        help='Trading pair')
    parser.add_argument('--algorithm', type=str, default='PPO',
                        choices=['PPO', 'A2C', 'DQN', 'SAC'],
                        help='RL algorithm')
    parser.add_argument('--timeframe', type=str, default='1h',
                        help='Timeframe')
    parser.add_argument('--balance', type=float, default=10000,
                        help='Initial balance')
    parser.add_argument('--no-plot', action='store_true',
                        help='Do not save plots')

    args = parser.parse_args()

    # Créer le dossier results
    import os
    os.makedirs('results', exist_ok=True)

    backtest_model(
        model_path=args.model,
        symbol=args.symbol,
        algorithm=args.algorithm,
        timeframe=args.timeframe,
        initial_balance=args.balance,
        save_plot=not args.no_plot
    )


if __name__ == '__main__':
    main()
