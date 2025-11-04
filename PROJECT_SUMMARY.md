# Crypto RL Trader - Résumé du Projet

## Vue d'ensemble

Système complet de trading basé sur l'apprentissage par renforcement (Reinforcement Learning), inspiré du travail de @notadamking (RLTrader).

**Objectif**: Générer des signaux de trading optimisés pour les cryptomonnaies en utilisant des agents RL entraînés.

## Architecture Complète

### 1. Environnement de Trading ([environment/trading_env.py](environment/trading_env.py))

Environnement Gymnasium (OpenAI Gym) qui simule le trading:

**Actions:**
- 0: HOLD (ne rien faire)
- 1: BUY (acheter)
- 2: SELL (vendre)

**Observations:**
- Prix OHLCV
- Indicateurs techniques (RSI, MACD, Bollinger Bands, etc.)
- Position actuelle (balance, shares, PnL)

**Récompenses:**
- Basées sur le changement de net worth
- Pénalités pour actions invalides
- Bonus pour trades profitables

### 2. Chargement de Données ([utils/data_loader.py](utils/data_loader.py))

**DataLoader:**
- Récupération de données depuis Binance (via CCXT)
- Ajout automatique d'indicateurs techniques (20+ indicateurs)
- Support multi-timeframes (1m à 1d)
- Normalisation des données

**Indicateurs inclus:**
- RSI, MACD, Bollinger Bands
- SMA, EMA
- ATR, Stochastic
- OBV, ADX, CCI, Williams %R
- Volume ratio

### 3. Agents RL ([agents/rl_agent.py](agents/rl_agent.py))

**Algorithmes supportés:**
- **PPO** (Proximal Policy Optimization) - Recommandé
- **A2C** (Advantage Actor-Critic) - Rapide
- **DQN** (Deep Q-Network)
- **SAC** (Soft Actor-Critic) - Avancé

**Fonctionnalités:**
- Entraînement avec Stable-Baselines3
- Callbacks personnalisés
- Évaluation
- Sauvegarde/chargement de modèles
- **EnsembleAgent**: Combine plusieurs agents pour plus de robustesse

### 4. Optimisation des Hyperparamètres ([optimize.py](optimize.py))

Utilise **Optuna** pour optimiser automatiquement:
- Learning rate
- Batch size
- Network architecture parameters
- Exploration parameters

**Résultats sauvegardés dans:**
- Base SQLite: `data/params.db`
- Fichiers texte: `config/best_params_*.txt`

### 5. Backtesting ([backtesting/backtest.py](backtesting/backtest.py))

**Métriques calculées:**
- Total Return
- Sharpe Ratio
- Sortino Ratio
- Maximum Drawdown
- Calmar Ratio
- Win Rate
- Nombre de trades
- Comparaison avec Buy & Hold (Alpha)

**Visualisations:**
- Equity curve
- Drawdown chart
- Action distribution

### 6. Génération de Signaux ([signals/signal_generator.py](signals/signal_generator.py))

**Types de signaux:**
- STRONG_BUY 🟢
- BUY 🟩
- HOLD ⚪
- SELL 🟥
- STRONG_SELL 🔴

**Informations fournies:**
- Type de signal
- Niveau de confiance (0-100%)
- Prix actuel
- Timestamp
- Indicateurs techniques clés

**Calcul de confiance:**
Basé sur la cohérence entre:
- Prédiction de l'agent
- RSI (overbought/oversold)
- MACD (momentum)
- Bollinger Bands (volatilité)
- Volume

## Scripts Principaux

### 1. [train.py](train.py) - Entraînement d'agents

```bash
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 100000
```

**Fonctionnalités:**
- Entraîne un agent RL
- Évalue sur données de test
- Sauvegarde le modèle
- Affiche les métriques

### 2. [optimize.py](optimize.py) - Optimisation

```bash
python optimize.py --symbol BTC/USDT --algorithm PPO --n-trials 50
```

**Fonctionnalités:**
- Optimisation bayésienne des hyperparamètres
- Sauvegarde dans base de données
- Affiche les meilleurs paramètres

### 3. [backtest.py](backtest.py) - Backtesting

```bash
python backtest.py --model models/best_model.zip --symbol BTC/USDT
```

**Fonctionnalités:**
- Teste le modèle sur données historiques
- Génère des graphiques
- Exporte les trades en CSV
- Compare avec Buy & Hold

### 4. [generate_signals.py](generate_signals.py) - Signaux ⭐

```bash
# Signal unique
python generate_signals.py --model models/best_model.zip --symbol BTC/USDT

# Streaming en continu
python generate_signals.py --model models/best_model.zip --symbol BTC/USDT --live --interval 60

# Ensemble de modèles
python generate_signals.py --model model1.zip model2.zip model3.zip --ensemble --live
```

**Fonctionnalités:**
- Génération de signaux en temps réel
- Support d'ensembles de modèles
- Streaming continu
- Affichage formaté avec confiance

### 5. [compare_models.py](compare_models.py) - Comparaison

```bash
python compare_models.py --models model1.zip model2.zip --algorithms PPO A2C --symbol BTC/USDT
```

**Fonctionnalités:**
- Compare plusieurs modèles
- Tableau comparatif
- Recommandation pour ensemble
- Export CSV

### 6. [example_workflow.py](example_workflow.py) - Exemple complet

```bash
python example_workflow.py
```

**Fonctionnalités:**
- Démo interactive
- Workflow complet guidé
- Tests de validation

## Structure des Dossiers

```
crypto-rl-trader/
├── agents/              # Agents RL
│   ├── __init__.py
│   └── rl_agent.py     # PPO, A2C, DQN, SAC, EnsembleAgent
│
├── environment/         # Environnement Gym
│   ├── __init__.py
│   └── trading_env.py  # TradingEnv
│
├── utils/              # Utilitaires
│   ├── __init__.py
│   └── data_loader.py  # DataLoader, MarketDataStream
│
├── backtesting/        # Backtesting
│   ├── __init__.py
│   └── backtest.py     # Backtester
│
├── signals/            # Génération de signaux
│   ├── __init__.py
│   └── signal_generator.py  # SignalGenerator
│
├── config/             # Configuration
│   └── default_config.yaml
│
├── models/             # Modèles entraînés (généré)
├── data/               # Données et DB (généré)
├── results/            # Résultats backtests (généré)
│
├── train.py            # Script d'entraînement
├── optimize.py         # Script d'optimisation
├── backtest.py         # Script de backtesting
├── generate_signals.py # Script de génération de signaux ⭐
├── compare_models.py   # Script de comparaison
├── example_workflow.py # Workflow d'exemple
│
├── requirements.txt    # Dépendances
├── .gitignore
│
├── README.md           # Vue d'ensemble
├── QUICKSTART.md       # Démarrage rapide
├── GUIDE.md            # Guide complet
└── PROJECT_SUMMARY.md  # Ce fichier
```

## Workflow Recommandé

### Débutant (rapide)

```bash
# 1. Entraîner
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 50000

# 2. Backtester
python backtest.py --model models/PPO_BTC_USDT_*.zip --symbol BTC/USDT

# 3. Générer signaux
python generate_signals.py --model models/PPO_BTC_USDT_*.zip --symbol BTC/USDT
```

### Production (recommandé)

```bash
# 1. Optimiser
python optimize.py --symbol BTC/USDT --algorithm PPO --n-trials 100

# 2. Entraîner plusieurs agents
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 200000 --save-path models/btc_ppo_1
python train.py --symbol BTC/USDT --algorithm A2C --timesteps 200000 --save-path models/btc_a2c_1
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 300000 --save-path models/btc_ppo_2

# 3. Comparer
python compare_models.py \
  --models models/btc_ppo_1.zip models/btc_a2c_1.zip models/btc_ppo_2.zip \
  --algorithms PPO A2C PPO \
  --symbol BTC/USDT

# 4. Backtester les meilleurs
python backtest.py --model models/btc_ppo_1.zip --symbol BTC/USDT

# 5. Ensemble pour signaux
python generate_signals.py \
  --model models/btc_ppo_1.zip models/btc_a2c_1.zip models/btc_ppo_2.zip \
  --ensemble \
  --symbol BTC/USDT \
  --live \
  --interval 3600
```

## Dépendances Principales

```
numpy, pandas                # Data manipulation
gymnasium                    # RL environment
stable-baselines3           # RL algorithms
torch                       # Deep learning
ccxt                        # Exchange data
ta, pandas-ta              # Technical indicators
optuna                      # Hyperparameter optimization
matplotlib, plotly          # Visualization
sqlalchemy                  # Database
```

## Métriques de Performance

### Objectifs de Backtesting

| Métrique | Objectif | Excellent |
|----------|----------|-----------|
| Return | > 0% | > 20% |
| Sharpe Ratio | > 1.0 | > 2.0 |
| Max Drawdown | < -20% | < -10% |
| Win Rate | > 50% | > 60% |
| Alpha vs B&H | > 0% | > 10% |

## Points Techniques Importants

### 1. Fonction de récompense

La récompense est calculée comme:
```python
reward = (new_net_worth - prev_net_worth) / initial_balance
+ penalties/bonuses
```

### 2. Observation space

Shape: `(window_size * n_features + 4,)`
- `window_size * n_features`: Historique des prix et indicateurs
- `+4`: Balance, position value, avg price, PnL (normalisés)

### 3. Commission

0.1% par défaut (0.001), appliquée sur:
- Achat: `cost = shares * price * (1 + commission)`
- Vente: `revenue = shares * price * (1 - commission)`

### 4. Confiance du signal

Calculée en analysant:
- RSI pour overbought/oversold
- MACD pour momentum
- Bollinger Bands pour volatilité
- Volume pour confirmation

## Améliorations Possibles

### Court terme
1. Ajouter plus d'indicateurs techniques
2. Implémenter stop-loss/take-profit
3. Support de plus d'exchanges
4. Notifications (email, Telegram)

### Moyen terme
1. Interface web (Dashboard)
2. Trading automatique réel
3. Multi-asset portfolio
4. Risk management avancé

### Long terme
1. Modèles LSTM/Transformer
2. Sentiment analysis (Twitter, news)
3. Order book analysis
4. Market making strategies

## Crédits

- Inspiré du travail de **@notadamking** (RLTrader)
- Utilise **Stable-Baselines3** pour les algorithmes RL
- Données de marché via **CCXT**
- Optimisation avec **Optuna**

## Avertissement

⚠️ **IMPORTANT**: Ce système est fourni à des fins éducatives uniquement.

- Le trading comporte des risques importants
- Les performances passées ne garantissent pas les performances futures
- Ne tradez qu'avec de l'argent que vous pouvez vous permettre de perdre
- Testez longuement en backtest avant tout trading réel
- Commencez toujours avec de très petits montants

## Support et Documentation

- [README.md](README.md) - Vue d'ensemble générale
- [QUICKSTART.md](QUICKSTART.md) - Démarrage rapide (5 min)
- [GUIDE.md](GUIDE.md) - Guide complet et détaillé
- [example_workflow.py](example_workflow.py) - Exemple interactif

---

**Version**: 1.0
**Date**: 2024
**Auteur**: Inspiré de @notadamking
**License**: Educational Use

Bon trading! 🚀
