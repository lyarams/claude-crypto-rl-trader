# Quick Start - Crypto RL Trader

Guide rapide pour commencer à utiliser le système de trading RL en 5 minutes.

## Installation rapide

```bash
cd crypto-rl-trader
pip install -r requirements.txt
```

## Option 1: Démo rapide (recommandé pour débuter)

Exécutez le script d'exemple pour comprendre le système:

```bash
python example_workflow.py
```

Choisissez l'option 1 pour une démo rapide (sans entraînement).

## Option 2: Workflow complet en 3 commandes

### 1. Entraîner un agent (15-30 minutes)

```bash
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 100000
```

### 2. Backtester l'agent

```bash
# Remplacez le nom du fichier par celui généré à l'étape 1
python backtest.py --model models/PPO_BTC_USDT_*.zip --symbol BTC/USDT
```

### 3. Générer des signaux

**Signal unique:**
```bash
python generate_signals.py --model models/PPO_BTC_USDT_*.zip --symbol BTC/USDT
```

**Signaux en continu (live):**
```bash
python generate_signals.py --model models/PPO_BTC_USDT_*.zip --symbol BTC/USDT --live --interval 60
```

## Comprendre les signaux

Le système génère 5 types de signaux:

- 🔴 **STRONG_SELL**: Vendre immédiatement (haute confiance)
- 🟥 **SELL**: Signal de vente
- ⚪ **HOLD**: Ne rien faire
- 🟩 **BUY**: Signal d'achat
- 🟢 **STRONG_BUY**: Acheter immédiatement (haute confiance)

Chaque signal inclut:
- **Confidence**: Niveau de confiance (0-100%)
- **Price**: Prix actuel
- **Indicators**: Indicateurs techniques (RSI, MACD, etc.)

## Workflow recommandé pour production

### 1. Optimiser les hyperparamètres (1-3 heures)

```bash
python optimize.py --symbol BTC/USDT --algorithm PPO --n-trials 50
```

### 2. Entraîner plusieurs agents avec les meilleurs paramètres

```bash
# Agent 1
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 200000 --save-path models/btc_ppo_1

# Agent 2
python train.py --symbol BTC/USDT --algorithm A2C --timesteps 200000 --save-path models/btc_a2c_1

# Agent 3
python train.py --symbol BTC/USDT --algorithm PPO --timesteps 300000 --save-path models/btc_ppo_2
```

### 3. Backtester tous les agents

```bash
python backtest.py --model models/btc_ppo_1.zip --symbol BTC/USDT
python backtest.py --model models/btc_a2c_1.zip --symbol BTC/USDT
python backtest.py --model models/btc_ppo_2.zip --symbol BTC/USDT
```

### 4. Utiliser un ensemble des meilleurs agents

```bash
python generate_signals.py \
  --model models/btc_ppo_1.zip models/btc_a2c_1.zip models/btc_ppo_2.zip \
  --symbol BTC/USDT \
  --ensemble \
  --live \
  --interval 3600
```

## Paramètres importants

### Symboles populaires
- `BTC/USDT` - Bitcoin
- `ETH/USDT` - Ethereum
- `BNB/USDT` - Binance Coin
- `SOL/USDT` - Solana

### Timeframes
- `1h` - 1 heure (recommandé pour débuter)
- `4h` - 4 heures (moins de bruit)
- `1d` - 1 jour (long terme)
- `15m` - 15 minutes (court terme, plus de signaux)

### Algorithmes
- `PPO` - **Recommandé** (meilleur compromis stabilité/performance)
- `A2C` - Plus rapide, peut être moins stable
- `DQN` - Requiert plus de données
- `SAC` - Très performant mais complexe

## Que regarder dans les résultats de backtest?

### Métriques clés:

1. **Total Return**: Rendement total
   - ✅ Objectif: > 0% (positif)
   - ⭐ Excellent: > 20%

2. **Sharpe Ratio**: Rendement ajusté au risque
   - ✅ Objectif: > 1.0
   - ⭐ Excellent: > 2.0

3. **Max Drawdown**: Perte maximale
   - ✅ Objectif: < -20%
   - ⭐ Excellent: < -10%

4. **Win Rate**: Taux de trades gagnants
   - ✅ Objectif: > 50%
   - ⭐ Excellent: > 60%

### Comparaison avec Buy & Hold

Si votre stratégie bat le Buy & Hold (Alpha > 0%), c'est un bon signe!

## Conseils rapides

### DO ✅
- Entraîner avec au moins 100k timesteps
- Optimiser les hyperparamètres avant production
- Utiliser plusieurs agents en ensemble
- Backtester longuement avant trading réel
- Commencer avec de petits montants
- Re-entraîner les modèles régulièrement (mensuel)

### DON'T ❌
- Ne pas trader avec plus que ce que vous pouvez perdre
- Ne pas utiliser un seul agent sans backtesting
- Ne pas ignorer le Max Drawdown
- Ne pas trader 24/7 sans surveillance
- Ne pas over-optimiser (overfitting)

## Dépannage rapide

### "Fetching data failed"
- Vérifiez votre connexion internet
- L'exchange Binance peut avoir des limites de rate

### "Model training is slow"
- Normal pour les premiers runs
- Utilisez un GPU si possible (modifiez requirements.txt pour torch-gpu)
- Réduisez les timesteps pour tester (50k au lieu de 100k)

### "Bad performance in backtest"
- Entraînez plus longtemps (augmentez timesteps)
- Optimisez les hyperparamètres
- Essayez un autre timeframe (4h au lieu de 1h)
- Vérifiez que vous avez assez de données (90+ jours)

## Structure du projet

```
crypto-rl-trader/
├── train.py              # Entraîner un agent
├── optimize.py           # Optimiser hyperparamètres
├── backtest.py           # Backtester un modèle
├── generate_signals.py   # Générer signaux (PRINCIPAL)
├── example_workflow.py   # Exemple complet
│
├── environment/          # Environnement Gym
│   └── trading_env.py
│
├── agents/              # Agents RL
│   └── rl_agent.py
│
├── utils/               # Utilitaires
│   └── data_loader.py   # Chargement données
│
├── backtesting/         # Backtesting
│   └── backtest.py
│
├── signals/             # Génération signaux
│   └── signal_generator.py
│
├── models/              # Modèles entraînés (créé automatiquement)
├── results/             # Résultats backtests (créé automatiquement)
└── data/                # Données et DB (créé automatiquement)
```

## Documentation complète

Pour plus de détails, consultez:
- [GUIDE.md](GUIDE.md) - Guide complet d'utilisation
- [README.md](README.md) - Vue d'ensemble du projet

## Support

Le système est inspiré du travail de @notadamking (RLTrader).

Pour des questions ou améliorations:
1. Consultez d'abord [GUIDE.md](GUIDE.md)
2. Vérifiez les messages d'erreur
3. Testez d'abord avec `example_workflow.py`

---

**Bon trading! 🚀**

⚠️ **Disclaimer**: Système éducatif. Le trading comporte des risques. N'investissez que ce que vous pouvez perdre.
