"""
Script d'exemple montrant le workflow complet du système de trading RL

Ce script démontre:
1. Chargement des données
2. Entraînement d'un agent
3. Backtesting
4. Génération de signaux
"""

from datetime import datetime, timedelta
import os

from environment import TradingEnv
from agents import create_agent
from utils import DataLoader
from backtesting import Backtester
from signals import SignalGenerator


def run_complete_workflow():
    """Exécute le workflow complet du système."""

    print("\n" + "=" * 70)
    print("CRYPTO RL TRADER - WORKFLOW COMPLET")
    print("=" * 70)

    # Configuration
    SYMBOL = 'BTC/USDT'
    ALGORITHM = 'PPO'
    TIMEFRAME = '1h'
    TIMESTEPS = 50000  # Réduit pour l'exemple (utilisez 100000+ en production)
    INITIAL_BALANCE = 10000

    # Créer les dossiers nécessaires
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    # ========================================================================
    # ÉTAPE 1: CHARGEMENT DES DONNÉES
    # ========================================================================
    print("\n" + "-" * 70)
    print("ÉTAPE 1/5: CHARGEMENT DES DONNÉES")
    print("-" * 70)

    data_loader = DataLoader(exchange_name='binance')

    try:
        since = datetime.now() - timedelta(days=90)
        train_df, test_df = data_loader.prepare_data(
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
            since=since,
            limit=5000,
            train_split=0.8
        )

        print(f"✓ Données chargées avec succès")
        print(f"  - Training: {len(train_df)} échantillons")
        print(f"  - Testing: {len(test_df)} échantillons")

    except Exception as e:
        print(f"✗ Erreur lors du chargement des données: {e}")
        print("\nAssurez-vous d'avoir une connexion internet.")
        return

    # ========================================================================
    # ÉTAPE 2: CRÉATION DE L'ENVIRONNEMENT
    # ========================================================================
    print("\n" + "-" * 70)
    print("ÉTAPE 2/5: CRÉATION DE L'ENVIRONNEMENT DE TRADING")
    print("-" * 70)

    train_env = TradingEnv(
        df=train_df,
        initial_balance=INITIAL_BALANCE,
        commission=0.001,  # 0.1%
        window_size=10
    )

    print(f"✓ Environnement créé")
    print(f"  - Balance initiale: ${INITIAL_BALANCE}")
    print(f"  - Commission: 0.1%")
    print(f"  - Fenêtre: 10 périodes")

    # ========================================================================
    # ÉTAPE 3: ENTRAÎNEMENT DE L'AGENT
    # ========================================================================
    print("\n" + "-" * 70)
    print("ÉTAPE 3/5: ENTRAÎNEMENT DE L'AGENT")
    print("-" * 70)

    print(f"Algorithme: {ALGORITHM}")
    print(f"Timesteps: {TIMESTEPS}")
    print("Entraînement en cours...")

    agent = create_agent(train_env, algorithm=ALGORITHM)

    try:
        agent.train(total_timesteps=TIMESTEPS)
        print("✓ Entraînement terminé avec succès")

        # Sauvegarder le modèle
        model_path = f"models/example_{ALGORITHM}_{SYMBOL.replace('/', '_')}.zip"
        agent.save(model_path)
        print(f"✓ Modèle sauvegardé: {model_path}")

    except Exception as e:
        print(f"✗ Erreur lors de l'entraînement: {e}")
        return

    # ========================================================================
    # ÉTAPE 4: BACKTESTING
    # ========================================================================
    print("\n" + "-" * 70)
    print("ÉTAPE 4/5: BACKTESTING")
    print("-" * 70)

    test_env = TradingEnv(
        df=test_df,
        initial_balance=INITIAL_BALANCE,
        commission=0.001,
        window_size=10
    )

    backtester = Backtester(agent, test_env, INITIAL_BALANCE)

    try:
        results = backtester.run(deterministic=True)

        print("✓ Backtesting terminé")
        print("\nRÉSULTATS:")
        print(f"  - Return: {results['total_return_pct']:.2f}%")
        print(f"  - Sharpe Ratio: {results['sharpe_ratio']:.2f}")
        print(f"  - Max Drawdown: {results['max_drawdown_pct']:.2f}%")
        print(f"  - Win Rate: {results['win_rate_pct']:.2f}%")
        print(f"  - Nombre de trades: {results['total_trades']}")

        # Comparaison avec Buy & Hold
        comparison = backtester.compare_with_buy_hold(test_df)
        print(f"\nCOMPARAISON AVEC BUY & HOLD:")
        print(f"  - Buy & Hold: {comparison['buy_hold_return_pct']:.2f}%")
        print(f"  - Notre stratégie: {comparison['our_return_pct']:.2f}%")
        print(f"  - Alpha: {comparison['alpha_pct']:.2f}%")
        print(f"  - Surperformance: {'OUI ✓' if comparison['outperformance'] else 'NON ✗'}")

        # Sauvegarder les graphiques
        plot_path = f"results/example_backtest.png"
        backtester.plot_results(save_path=plot_path)

    except Exception as e:
        print(f"✗ Erreur lors du backtesting: {e}")
        return

    # ========================================================================
    # ÉTAPE 5: GÉNÉRATION DE SIGNAUX
    # ========================================================================
    print("\n" + "-" * 70)
    print("ÉTAPE 5/5: GÉNÉRATION DE SIGNAUX")
    print("-" * 70)

    signal_generator = SignalGenerator(
        agent=agent,
        data_loader=data_loader,
        symbol=SYMBOL,
        timeframe=TIMEFRAME,
        confidence_threshold=0.7
    )

    try:
        # Générer un signal
        signal_data = signal_generator.generate_signal()

        print("✓ Signal généré")
        signal_generator._print_signal(signal_data)

        # Afficher les indicateurs
        print("INDICATEURS TECHNIQUES:")
        for key, value in signal_data['indicators'].items():
            if key != 'price':
                print(f"  - {key}: {value:.4f}")

    except Exception as e:
        print(f"✗ Erreur lors de la génération de signal: {e}")
        return

    # ========================================================================
    # RÉSUMÉ FINAL
    # ========================================================================
    print("\n" + "=" * 70)
    print("WORKFLOW TERMINÉ AVEC SUCCÈS!")
    print("=" * 70)
    print("\nFICHIERS GÉNÉRÉS:")
    print(f"  - Modèle: {model_path}")
    print(f"  - Graphiques: {plot_path}")
    print("\nPROCHAINES ÉTAPES:")
    print("  1. Analysez les résultats du backtest")
    print("  2. Si satisfaisant, utilisez generate_signals.py pour du live trading")
    print("  3. Entraînez plus longtemps (100k-200k timesteps) pour de meilleurs résultats")
    print("  4. Optimisez les hyperparamètres avec optimize.py")
    print("  5. Entraînez plusieurs agents et utilisez un ensemble")
    print("\nCOMMANDES UTILES:")
    print(f"  - Backtest: python backtest.py --model {model_path} --symbol {SYMBOL}")
    print(f"  - Signaux: python generate_signals.py --model {model_path} --symbol {SYMBOL}")
    print(f"  - Signaux live: python generate_signals.py --model {model_path} --symbol {SYMBOL} --live")
    print("\n⚠️  ATTENTION: Ceci est un exemple. Pour du trading réel:")
    print("     - Entraînez avec plus de timesteps (>100k)")
    print("     - Optimisez les hyperparamètres")
    print("     - Testez longuement en backtest")
    print("     - Commencez avec de petits montants")
    print("=" * 70 + "\n")


def run_simple_demo():
    """Démo rapide sans entraînement (juste pour tester la structure)."""

    print("\n" + "=" * 70)
    print("CRYPTO RL TRADER - DÉMO RAPIDE")
    print("=" * 70)

    print("\nCette démo montre la structure du système sans entraînement complet.")
    print("Pour le workflow complet, utilisez run_complete_workflow()")

    # Test de chargement de données
    print("\n1. Test du DataLoader...")
    try:
        data_loader = DataLoader(exchange_name='binance')
        df = data_loader.fetch_ohlcv('BTC/USDT', timeframe='1h', limit=100)
        print(f"   ✓ {len(df)} bougies récupérées")

        df_with_indicators = data_loader.add_technical_indicators(df)
        print(f"   ✓ {len(df_with_indicators.columns)} indicateurs ajoutés")

    except Exception as e:
        print(f"   ✗ Erreur: {e}")

    # Test de l'environnement
    print("\n2. Test de l'environnement de trading...")
    try:
        if 'df_with_indicators' in locals():
            env = TradingEnv(
                df=df_with_indicators,
                initial_balance=10000,
                commission=0.001,
                window_size=10
            )
            obs, _ = env.reset()
            print(f"   ✓ Environnement créé (observation shape: {obs.shape})")

            # Test d'une action
            action = 0  # HOLD
            obs, reward, done, truncated, info = env.step(action)
            print(f"   ✓ Step executé (reward: {reward:.4f})")
    except Exception as e:
        print(f"   ✗ Erreur: {e}")

    print("\n" + "=" * 70)
    print("DÉMO TERMINÉE")
    print("=" * 70)
    print("\nPour le workflow complet avec entraînement:")
    print("  python example_workflow.py --full")
    print("=" * 70 + "\n")


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == '--full':
        run_complete_workflow()
    else:
        print("\nChoisissez un mode:")
        print("  1. Démo rapide (sans entraînement)")
        print("  2. Workflow complet (avec entraînement - prend du temps)")
        print("\nOu utilisez:")
        print("  python example_workflow.py          # Démo rapide")
        print("  python example_workflow.py --full   # Workflow complet")

        choice = input("\nVotre choix (1/2): ").strip()

        if choice == '1':
            run_simple_demo()
        elif choice == '2':
            run_complete_workflow()
        else:
            print("Choix invalide. Exécution de la démo rapide par défaut.")
            run_simple_demo()
