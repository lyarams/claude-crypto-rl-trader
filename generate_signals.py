"""
Script principal pour générer des signaux de trading en temps réel
"""

import argparse
from datetime import datetime

from environment import TradingEnv
from agents import RLAgent, EnsembleAgent
from utils import DataLoader
from signals import SignalGenerator


def generate_signals(
    model_paths: list,
    symbol: str = 'BTC/USDT',
    algorithm: str = 'PPO',
    timeframe: str = '1h',
    live: bool = False,
    interval: int = 60,
    use_ensemble: bool = False
):
    """
    Génère des signaux de trading.

    Args:
        model_paths: Liste des chemins vers les modèles
        symbol: Paire de trading
        algorithm: Algorithme RL
        timeframe: Période
        live: Mode streaming en continu
        interval: Intervalle entre les signaux (secondes)
        use_ensemble: Utiliser un ensemble de modèles
    """
    print("=" * 60)
    print("CRYPTO RL TRADER - SIGNAL GENERATOR")
    print("=" * 60)
    print(f"Symbol:     {symbol}")
    print(f"Timeframe:  {timeframe}")
    print(f"Mode:       {'LIVE STREAMING' if live else 'ONE-TIME'}")
    if use_ensemble:
        print(f"Ensemble:   {len(model_paths)} models")
    print("=" * 60 + "\n")

    # Initialiser le data loader
    data_loader = DataLoader(exchange_name='binance')

    # Charger le(s) modèle(s)
    print("Loading model(s)...")

    if use_ensemble and len(model_paths) > 1:
        # Charger plusieurs modèles pour l'ensemble
        agents = []
        for i, model_path in enumerate(model_paths):
            print(f"  Loading model {i+1}/{len(model_paths)}: {model_path}")

            # Créer un environnement temporaire
            temp_df = data_loader.get_live_data(symbol, timeframe, lookback_periods=100)
            temp_env = TradingEnv(
                df=temp_df,
                initial_balance=10000,
                commission=0.001,
                window_size=10
            )

            agent = RLAgent(env=temp_env, algorithm=algorithm, verbose=0)
            agent.load(model_path)
            agents.append(agent)

        # Créer l'agent ensemble
        ensemble_agent = EnsembleAgent(agents, voting='majority')
        agent = ensemble_agent
        print(f"Ensemble of {len(agents)} agents created!")

    else:
        # Charger un seul modèle
        model_path = model_paths[0]
        print(f"  Loading model: {model_path}")

        temp_df = data_loader.get_live_data(symbol, timeframe, lookback_periods=100)
        temp_env = TradingEnv(
            df=temp_df,
            initial_balance=10000,
            commission=0.001,
            window_size=10
        )

        agent = RLAgent(env=temp_env, algorithm=algorithm, verbose=0)
        agent.load(model_path)
        print("Model loaded!")

    # Créer le générateur de signaux
    signal_generator = SignalGenerator(
        agent=agent,
        data_loader=data_loader,
        symbol=symbol,
        timeframe=timeframe,
        confidence_threshold=0.7,
        use_ensemble=use_ensemble
    )

    if live:
        # Mode streaming
        signal_generator.stream_signals(interval_seconds=interval)
    else:
        # Générer un seul signal
        signal_data = signal_generator.generate_signal()
        signal_generator._print_signal(signal_data)

        # Afficher les indicateurs supplémentaires
        print("\nKEY INDICATORS")
        print("-" * 60)
        for key, value in signal_data['indicators'].items():
            if key != 'price':
                print(f"{key:20s}: {value:.4f}")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Generate trading signals using trained RL agents'
    )

    parser.add_argument('--model', type=str, nargs='+', required=True,
                        help='Path(s) to trained model(s)')
    parser.add_argument('--symbol', type=str, default='BTC/USDT',
                        help='Trading pair')
    parser.add_argument('--algorithm', type=str, default='PPO',
                        choices=['PPO', 'A2C', 'DQN', 'SAC'],
                        help='RL algorithm')
    parser.add_argument('--timeframe', type=str, default='1h',
                        help='Timeframe (1m, 5m, 15m, 1h, 4h, 1d)')
    parser.add_argument('--live', action='store_true',
                        help='Enable live streaming mode')
    parser.add_argument('--interval', type=int, default=60,
                        help='Interval between signals in seconds (for live mode)')
    parser.add_argument('--ensemble', action='store_true',
                        help='Use ensemble of models')

    args = parser.parse_args()

    generate_signals(
        model_paths=args.model,
        symbol=args.symbol,
        algorithm=args.algorithm,
        timeframe=args.timeframe,
        live=args.live,
        interval=args.interval,
        use_ensemble=args.ensemble
    )


if __name__ == '__main__':
    main()
