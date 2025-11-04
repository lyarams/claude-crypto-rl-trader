# Crypto RL Trader

Système de trading basé sur l'apprentissage par renforcement (Reinforcement Learning) pour générer des signaux de trading optimisés sur les cryptomonnaies.

Inspiré du travail de @notadamking (RLTrader).

## Fonctionnalités

- Entraînement d'agents RL (PPO, A2C) sur données historiques
- Optimisation automatique des hyperparamètres (Optuna)
- Backtesting avec métriques de performance
- Génération de signaux de trading en temps réel
- Support multi-exchanges via CCXT
- Visualisation des performances

## Installation

```bash
pip install -r requirements.txt
```

## Structure du Projet

```
crypto-rl-trader/
├── agents/           # Implémentation des agents RL
├── environment/      # Environnement Gym pour le trading
├── data/            # Données et base de données
├── config/          # Fichiers de configuration
├── models/          # Modèles entraînés
├── backtesting/     # Système de backtesting
├── signals/         # Génération de signaux
└── utils/           # Utilitaires
```

## Documentation

- **[QUICKSTART.md](QUICKSTART.md)** - Démarrage rapide en 5 minutes ⚡
- **[GUIDE.md](GUIDE.md)** - Guide complet et détaillé 📚
- **[example_workflow.py](example_workflow.py)** - Exemple de workflow complet 💡

## Usage Rapide

### Démo rapide (recommandé pour débuter)

```bash
python example_workflow.py
```

### Workflow complet en 3 étapes

#### 1. Entraîner un agent

```bash
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 100000
```

#### 2. Backtest

```bash
python backtest.py --model models/PPO_BTC_USDT_*.zip --symbol BTC/USDT
```

#### 3. Générer des signaux

**Signal unique:**
```bash
python generate_signals.py --model models/PPO_BTC_USDT_*.zip --symbol BTC/USDT
```

**Signaux en continu:**
```bash
python generate_signals.py --model models/PPO_BTC_USDT_*.zip --symbol BTC/USDT --live --interval 60
```

## Fonctionnalités Avancées

### Optimisation des hyperparamètres

```bash
python optimize.py --symbol BTC/USDT --algorithm PPO --n-trials 50
```

### Comparaison de modèles

```bash
python compare_models.py \
  --models models/model1.zip models/model2.zip models/model3.zip \
  --algorithms PPO A2C PPO \
  --symbol BTC/USDT
```

### Ensemble de modèles

```bash
python generate_signals.py \
  --model models/model1.zip models/model2.zip models/model3.zip \
  --symbol BTC/USDT \
  --ensemble \
  --live
```

## Scripts Disponibles

| Script | Description |
|--------|-------------|
| `train.py` | Entraîner un agent RL |
| `optimize.py` | Optimiser les hyperparamètres |
| `backtest.py` | Backtester un modèle |
| `generate_signals.py` | **Générer des signaux de trading** ⭐ |
| `compare_models.py` | Comparer plusieurs modèles |
| `example_workflow.py` | Exemple de workflow complet |

## Types de Signaux

- 🔴 **STRONG_SELL** - Signal de vente fort (confiance > 80%)
- 🟥 **SELL** - Signal de vente
- ⚪ **HOLD** - Ne rien faire
- 🟩 **BUY** - Signal d'achat
- 🟢 **STRONG_BUY** - Signal d'achat fort (confiance > 80%)

## Configuration

Créez un fichier `.env` avec vos clés API (optionnel):

```
EXCHANGE_API_KEY=your_api_key
EXCHANGE_SECRET=your_secret_key
```

Configuration par défaut disponible dans: [config/default_config.yaml](config/default_config.yaml)
