"""
Script pour comparer plusieurs modèles entraînés
Utile pour sélectionner les meilleurs agents pour l'ensemble
"""

import argparse
from datetime import datetime, timedelta
import pandas as pd
from tabulate import tabulate

from environment import TradingEnv
from agents import RLAgent
from utils import DataLoader
from backtesting import Backtester


def compare_models(
    model_paths: list,
    algorithms: list,
    symbol: str = 'BTC/USDT',
    timeframe: str = '1h',
    initial_balance: float = 10000
):
    """
    Compare plusieurs modèles sur les mêmes données de test.

    Args:
        model_paths: Liste des chemins vers les modèles
        algorithms: Liste des algorithmes correspondants
        symbol: Paire de trading
        timeframe: Période
        initial_balance: Balance initiale
    """
    print("=" * 80)
    print("COMPARAISON DE MODÈLES")
    print("=" * 80)
    print(f"Symbol: {symbol}")
    print(f"Timeframe: {timeframe}")
    print(f"Nombre de modèles: {len(model_paths)}")
    print("=" * 80 + "\n")

    # Charger les données de test
    print("Chargement des données de test...")
    data_loader = DataLoader(exchange_name='binance')

    since = datetime.now() - timedelta(days=90)
    train_df, test_df = data_loader.prepare_data(
        symbol=symbol,
        timeframe=timeframe,
        since=since,
        limit=5000,
        train_split=0.8
    )

    print(f"Données de test: {len(test_df)} échantillons\n")

    # Résultats
    results = []

    # Tester chaque modèle
    for i, (model_path, algorithm) in enumerate(zip(model_paths, algorithms)):
        print(f"\n{'='*80}")
        print(f"MODÈLE {i+1}/{len(model_paths)}: {model_path}")
        print(f"Algorithme: {algorithm}")
        print('='*80)

        try:
            # Créer l'environnement de test
            test_env = TradingEnv(
                df=test_df,
                initial_balance=initial_balance,
                commission=0.001,
                window_size=10
            )

            # Charger l'agent
            agent = RLAgent(env=test_env, algorithm=algorithm, verbose=0)
            agent.load(model_path)

            # Backtester
            backtester = Backtester(agent, test_env, initial_balance)
            backtest_results = backtester.run(deterministic=True)

            # Comparaison avec Buy & Hold
            comparison = backtester.compare_with_buy_hold(test_df)

            # Stocker les résultats
            results.append({
                'Model': f"Model_{i+1}",
                'Path': model_path,
                'Algorithm': algorithm,
                'Return (%)': backtest_results['total_return_pct'],
                'Sharpe': backtest_results['sharpe_ratio'],
                'Sortino': backtest_results['sortino_ratio'],
                'Max DD (%)': backtest_results['max_drawdown_pct'],
                'Calmar': backtest_results['calmar_ratio'],
                'Win Rate (%)': backtest_results['win_rate_pct'],
                'Trades': backtest_results['total_trades'],
                'Alpha (%)': comparison['alpha_pct'],
                'vs B&H': '✓' if comparison['outperformance'] else '✗'
            })

            print(f"\n✓ Modèle testé avec succès")
            print(f"  Return: {backtest_results['total_return_pct']:.2f}%")
            print(f"  Sharpe: {backtest_results['sharpe_ratio']:.2f}")
            print(f"  Alpha: {comparison['alpha_pct']:.2f}%")

        except Exception as e:
            print(f"\n✗ Erreur lors du test: {e}")
            results.append({
                'Model': f"Model_{i+1}",
                'Path': model_path,
                'Algorithm': algorithm,
                'Return (%)': 0,
                'Sharpe': 0,
                'Sortino': 0,
                'Max DD (%)': 0,
                'Calmar': 0,
                'Win Rate (%)': 0,
                'Trades': 0,
                'Alpha (%)': 0,
                'vs B&H': '✗'
            })

    # Afficher la comparaison
    print("\n\n" + "=" * 80)
    print("TABLEAU COMPARATIF")
    print("=" * 80 + "\n")

    # Créer un DataFrame pour faciliter l'affichage
    df_results = pd.DataFrame(results)

    # Trier par Sharpe Ratio (ou autre métrique de votre choix)
    df_results = df_results.sort_values('Sharpe', ascending=False)

    # Afficher le tableau
    print(tabulate(
        df_results[['Model', 'Algorithm', 'Return (%)', 'Sharpe', 'Max DD (%)', 'Win Rate (%)', 'Alpha (%)', 'vs B&H']],
        headers='keys',
        tablefmt='grid',
        floatfmt='.2f',
        showindex=False
    ))

    # Statistiques détaillées
    print("\n" + "=" * 80)
    print("STATISTIQUES DÉTAILLÉES")
    print("=" * 80 + "\n")

    print(tabulate(
        df_results[['Model', 'Sortino', 'Calmar', 'Trades']],
        headers='keys',
        tablefmt='grid',
        floatfmt='.2f',
        showindex=False
    ))

    # Recommandations
    print("\n" + "=" * 80)
    print("RECOMMANDATIONS")
    print("=" * 80 + "\n")

    # Meilleur par Sharpe
    best_sharpe = df_results.loc[df_results['Sharpe'].idxmax()]
    print(f"🏆 Meilleur Sharpe Ratio:")
    print(f"   {best_sharpe['Model']} ({best_sharpe['Algorithm']}) - Sharpe: {best_sharpe['Sharpe']:.2f}")

    # Meilleur return
    best_return = df_results.loc[df_results['Return (%)'].idxmax()]
    print(f"\n💰 Meilleur Return:")
    print(f"   {best_return['Model']} ({best_return['Algorithm']}) - Return: {best_return['Return (%)']:.2f}%")

    # Meilleur Alpha
    best_alpha = df_results.loc[df_results['Alpha (%)'].idxmax()]
    print(f"\n⚡ Meilleur Alpha:")
    print(f"   {best_alpha['Model']} ({best_alpha['Algorithm']}) - Alpha: {best_alpha['Alpha (%)']:.2f}%")

    # Plus faible drawdown
    best_dd = df_results.loc[df_results['Max DD (%)'].idxmin()]
    print(f"\n🛡️  Plus faible Drawdown:")
    print(f"   {best_dd['Model']} ({best_dd['Algorithm']}) - Max DD: {best_dd['Max DD (%)']:.2f}%")

    # Recommandation pour ensemble
    print(f"\n\n{'='*80}")
    print("RECOMMANDATION POUR ENSEMBLE")
    print('='*80)

    # Sélectionner les top 3 par Sharpe
    top_models = df_results.nlargest(min(3, len(df_results)), 'Sharpe')

    print("\nPour créer un ensemble robuste, utilisez ces modèles:")
    for idx, row in top_models.iterrows():
        print(f"  • {row['Model']} ({row['Algorithm']}) - Sharpe: {row['Sharpe']:.2f}")

    print("\nCommande pour générer des signaux avec ensemble:")
    model_paths_str = ' '.join([row['Path'] for _, row in top_models.iterrows()])
    print(f"\npython generate_signals.py \\")
    print(f"  --model {model_paths_str} \\")
    print(f"  --symbol {symbol} \\")
    print(f"  --ensemble \\")
    print(f"  --live \\")
    print(f"  --interval 3600")

    # Sauvegarder les résultats
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_path = f"results/model_comparison_{timestamp}.csv"
    df_results.to_csv(results_path, index=False)
    print(f"\n✓ Résultats sauvegardés dans: {results_path}")

    print("\n" + "=" * 80 + "\n")

    return df_results


def main():
    parser = argparse.ArgumentParser(
        description='Compare multiple trained models'
    )

    parser.add_argument('--models', type=str, nargs='+', required=True,
                        help='Paths to trained models')
    parser.add_argument('--algorithms', type=str, nargs='+', required=True,
                        help='Algorithms for each model (PPO, A2C, etc.)')
    parser.add_argument('--symbol', type=str, default='BTC/USDT',
                        help='Trading pair')
    parser.add_argument('--timeframe', type=str, default='1h',
                        help='Timeframe')
    parser.add_argument('--balance', type=float, default=10000,
                        help='Initial balance')

    args = parser.parse_args()

    if len(args.models) != len(args.algorithms):
        print("Error: Number of models must match number of algorithms")
        return

    # Créer le dossier results
    import os
    os.makedirs('results', exist_ok=True)

    compare_models(
        model_paths=args.models,
        algorithms=args.algorithms,
        symbol=args.symbol,
        timeframe=args.timeframe,
        initial_balance=args.balance
    )


if __name__ == '__main__':
    main()
